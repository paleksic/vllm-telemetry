"""Make one run from a TOML file: start the samplers and the server, send the load, summarize.

Every program (sampler, server.py, load.py, summarize.py, validate.py) is its own process,
started with this interpreter, with stdout and stderr in <run>/logs/<name>.log. Steps:
  1. copy the config into config/
  2. start the system samplers and wait until each has begun its file in system/ (dcgm probes
     its fields for about 30 s first, and may wait up to 600 s for the host engine), then the
     server (which writes config/env.json), then the metrics sampler, and wait for its first
     sample: validate.py wants a /metrics sample from before the first phase
  3. send the load (its first phase starts with load.py), then stop the metrics sampler, the
     server and the system samplers
  4. write summary/summary.csv and summary/VALIDATION.txt
Whatever fails, everything started is stopped (the client and the samplers first, then the
server) and the exit status is not 0, as for an INVALID run. SIGTERM, SIGINT and SIGHUP stop
the run the same way. Every step is also a line in <pod-dir>/logs/runs.log: UTC time, run
name, step, outcome.

With profile = true the server starts with --profiler, but the profile is taken outside the
measured sweep, on the same server: after the sweep all samplers stop and the summary is
written, then one short load (`load.py --profile`, level 64, into <run>/profile) runs, the run
waits up to 180 s for the profiler files of every worker (tensor x pipeline x data-parallel
size) in <run>/profile/traces, and only then stops the server. The profile load numbers its
requests after the sweep's, so that the prefix cache does not answer prompts the sweep already
sent.

Config keys, all required: name; [server] port, env, flags; [load] levels, per_client, warmup,
idle_s, max_tokens, target_prompt_tokens; [measure] sources, interval_s, nccl_log, profile.
`sources` lists any of host, nvsmi, dcgm, nvlink; metrics is always sampled. nccl_log is passed
to `server.py start --nccl-log`. The copy of the config is the record of what was measured.

Usage: .venv/bin/python bench/run/run.py --config FILE --pod-dir results/<date>-<pod>
"""

import argparse
import csv
import gzip
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import tomllib
import zlib
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clock import Clock  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FOLDERS = ("config", "metrics", "system", "logs", "summary")
STOP_TIMEOUT_S = 60
SECRET_WORDS = ("TOKEN", "KEY", "SECRET", "PASSWORD")
NAME_WORDS = re.compile(r"[_-]")
URL_CREDENTIALS = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://)[^/?#\s]*@")
STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
SYSTEM_SOURCES = ("host", "nvsmi", "dcgm", "nvlink")
SAMPLER_START_TIMEOUT_S = 700  # dcgm: the probe, and up to 600 s for the host engine
FIRST_SAMPLE_TIMEOUT_S = 60
PROFILE_TIMEOUT_S = 180


class RunError(Exception):
    """The run cannot go on; the message says why."""


class StopRequested(Exception):
    """The driver got SIGTERM, SIGINT or SIGHUP; what it started is stopped before it exits."""


def stop_on_signal(signum: int, _frame: object) -> None:
    """Turn a stop signal into StopRequested so the driver can clean up."""
    for name in STOP_SIGNALS:
        signal.signal(name, signal.SIG_IGN)  # a second signal must not cut the cleanup short
    raise StopRequested(f"stopped by {signal.Signals(signum).name}")


def secret_name(name: str) -> bool:
    """Whether a variable or flag name is a secret: one of its words, split at _ and -, is
    TOKEN, KEY, SECRET or PASSWORD. --max-num-batched-tokens and TOKENIZERS_PARALLELISM are not."""
    return any(word in SECRET_WORDS for word in NAME_WORDS.split(name.upper()))


def refuse_secrets(server: dict[str, Any]) -> None:
    """The config is copied into the run, so a secret has to come from the environment."""
    pairs = [pair.partition("=") for pair in server["env"]]
    flags: list[str] = server.get("flags", [])
    names = [name for name, _, _ in pairs]
    names += [flag.partition("=")[0] for flag in flags if flag.startswith("-")]
    secrets = [name for name in names if secret_name(name)]
    if secrets:
        raise RunError(f"[server] env or flags set {secrets}; a secret must come from the shell")
    values = [value for _, _, value in pairs] + flags
    with_password = [URL_CREDENTIALS.sub(r"\1<redacted>@", value) for value in values
                     if URL_CREDENTIALS.search(value)]
    if with_password:
        raise RunError(f"[server] env or flags hold a URL with a password: {with_password}; "
                       "it must come from the shell")


class Programs:
    """The processes of one run, started with this interpreter and logging into <run>/logs."""

    def __init__(self, run_dir: Path, runs_log: Path) -> None:
        self.clock = Clock.take()  # the one anchor of every sampler and load of the run
        self.run_dir = run_dir
        self.runs_log = runs_log
        self.running: dict[str, subprocess.Popen[bytes]] = {}
        self.server_stopped = False

    def note(self, text: str) -> None:
        """One line in the pod's runs.log: UTC time, run name, what happened."""
        self.runs_log.parent.mkdir(parents=True, exist_ok=True)
        with self.runs_log.open("a") as log:
            log.write(f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ} {self.run_dir.name} {text}\n")

    def launch(self, name: str, script: str, *args: str) -> subprocess.Popen[bytes]:
        """Start a program in its own process group, logging into logs/<name>.log."""
        with (self.run_dir / f"logs/{name}.log").open("wb") as log:
            process = subprocess.Popen([sys.executable, str(ROOT / script), *args], stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        self.running[name] = process
        return process

    def call(self, name: str, script: str, *args: str) -> int:
        """Run a program to its end and return its exit status."""
        process = self.launch(name, script, *args)
        status = process.wait()
        del self.running[name]
        return status

    def check_samplers(self) -> None:
        """End the run if any sampler has exited."""
        for name, process in self.running.items():
            if name.startswith("sample_") and process.poll() is not None:
                raise RunError(f"{name} ended early with exit code {process.returncode}; "
                               f"see logs/{name}.log")

    def stop(self, name: str) -> None:
        """Stop one program with SIGTERM; fail if it hangs or exits non-zero."""
        process = self.running.pop(name)
        if process.poll() is None:
            process.terminate()
        try:
            status = process.wait(STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            raise RunError(f"{name} did not stop {STOP_TIMEOUT_S} s after SIGTERM") from None
        if status != 0:
            raise RunError(f"{name} exited with {status}; see logs/{name}.log")

    def kill_all(self) -> None:
        """Kill every program still running, for the cleanup after an error."""
        for process in self.running.values():
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
        self.running.clear()


def served_model() -> str:
    """The model name set in serving/runtime.env."""
    found = re.search(r'^model="(.*)"', (ROOT / "serving/runtime.env").read_text(), re.M)
    if not found:
        raise RunError("no model in serving/runtime.env")
    return found[1]


def start_sampler(programs: Programs, source: str, interval_s: float, port: int) -> None:
    """Start the sampler of one source with the arguments that source needs."""
    args = ["--source", source, "--run-dir", str(programs.run_dir),
            "--interval-s", str(interval_s), *programs.clock.arguments()]
    if source == "metrics":
        args += ["--base-url", f"http://127.0.0.1:{port}"]
    if source == "host":
        for label, pid_file in (("server", "server.pid"), ("client", "load.pid")):
            args += ["--pid-file", f"{label}={programs.run_dir / 'logs' / pid_file}"]
    programs.launch(f"sample_{source}", "bench/sample/sample.py", *args)


def start_server(programs: Programs, server: dict[str, Any], measure: dict[str, Any]) -> None:
    """Start the server with server.py and fail if that exits non-zero."""
    env = [arg for pair in server.get("env", []) for arg in ("--env", pair)]
    options = [option for option, wanted in (("--nccl-log", measure["nccl_log"]),
                                             ("--profiler", measure["profile"])) if wanted]
    status = programs.call("server_start", "serving/server.py", "start", "--run-dir",
                           str(programs.run_dir), "--port", str(server["port"]), *env, *options,
                           "--", *server.get("flags", []))
    if status != 0:
        raise RunError(f"server start exited with {status}; see logs/server_start.log")


def kill_group(pgid: int) -> None:
    """SIGKILL to a process group, which may be gone already."""
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def stop_server(programs: Programs) -> None:
    """Stop the server with server.py and fail if that exits non-zero."""
    status = programs.call("server_stop", "serving/server.py", "stop", "--run-dir",
                           str(programs.run_dir))
    if status != 0:
        raise RunError(f"server stop exited with {status}; see logs/server_stop.log")
    programs.server_stopped = True


def run_load(programs: Programs, name: str, config: dict[str, Any], run_dir: Path,
             *load_args: str) -> None:
    """Run load.py into `run_dir` with the given options and wait for it."""
    process = programs.launch(
        name, "bench/run/load.py", "--base-url", f"http://127.0.0.1:{config['server']['port']}",
        "--model", served_model(), "--run-dir", str(run_dir),
        "--target-prompt-tokens", str(config["load"]["target_prompt_tokens"]),
        *programs.clock.arguments(), *load_args)
    while process.poll() is None:
        programs.check_samplers()
        time.sleep(2)
    status = programs.running.pop(name).returncode
    if status != 0:
        kill_group(process.pid)  # the client processes it started must not stay
        raise RunError(f"{name} exited with {status}; see logs/{name}.log")


def send_load(programs: Programs, config: dict[str, Any]) -> None:
    """Send the measured sweep, with the levels and sizes from [load]."""
    load = config["load"]
    run_load(programs, "load", config, programs.run_dir,
             "--levels", ",".join(str(level) for level in load["levels"]),
             "--per-client", str(load["per_client"]), "--warmup", str(load["warmup"]),
             "--idle-s", str(load["idle_s"]), "--max-tokens", str(load["max_tokens"]))


def send_profile_load(programs: Programs, config: dict[str, Any]) -> None:
    """A short load with the profiler on, into <run>/profile, outside the measured sweep.

    Its requests are numbered after the sweep's: the same number is the same prompt, which the
    prefix cache would answer instead of prefilling it, and the profile would show that.
    """
    load = config["load"]
    first_number = 1 + sum(load["warmup"] + level * load["per_client"] for level in load["levels"])
    run_load(programs, "profile_load", config, programs.run_dir / "profile",
             "--first-number", str(first_number), "--levels", "64", "--per-client", "2",
             "--warmup", "2", "--max-tokens", "64", "--idle-s", "0", "--profile")


def flag_value(flags: list[str], *names: str) -> int:
    """The number of the last of `names` in the server flags, as `-x N` or `-x=N`; 1 without."""
    value = 1
    for position, flag in enumerate(flags):
        name, equals, number = flag.partition("=")
        if name in names and (equals or position + 1 < len(flags)):
            value = int(number if equals else flags[position + 1])
    return value


def gzip_complete(path: Path) -> bool:
    """Whether a gzip file reads to its end; one still being written does not."""
    try:
        with gzip.open(path) as handle:
            while handle.read(1 << 20):
                pass
    except (OSError, EOFError, zlib.error):
        return False
    return True


def workers_profiled(profile_dir: Path, workers: int) -> bool:
    """Whether there are `workers` non-empty profiler summaries and as many complete traces.

    Files are counted, not looked up by rank: ranks repeat in every data-parallel engine.
    """
    summaries = [path for path in profile_dir.glob("*profiler_out*.txt") if path.stat().st_size]
    if len(summaries) < workers:  # the traces are large: read them only after the summaries
        return False
    return sum(map(gzip_complete, profile_dir.glob("*.pt.trace.json.gz"))) >= workers


def wait_for_profile(programs: Programs, flags: list[str]) -> None:
    """Wait until every worker (tensor x pipeline x data-parallel size) has its profiler files."""
    workers = (flag_value(flags, "--tensor-parallel-size", "-tp")
               * flag_value(flags, "--pipeline-parallel-size", "-pp")
               * flag_value(flags, "--data-parallel-size", "-dp"))
    profile_dir = programs.run_dir / "profile/traces"
    wait_until(programs, lambda: workers_profiled(profile_dir, workers),
               f"the profiler files of {workers} worker(s)", PROFILE_TIMEOUT_S)


def make_run(config: dict[str, Any], config_file: Path, pod_dir: Path) -> Programs:
    """Create the run's folders, copy the config into config/ and log the start."""
    run_dir = pod_dir / "runs" / config["name"]
    if run_dir.exists():
        raise RunError(f"{run_dir} already exists")
    for folder in FOLDERS:
        (run_dir / folder).mkdir(parents=True)
    shutil.copy(config_file, run_dir / "config" / config_file.name)
    programs = Programs(run_dir, pod_dir / "logs/runs.log")
    programs.note(f"start: config {config_file.name}")
    return programs


def wait_until(programs: Programs, ready: Callable[[], bool], what: str, timeout_s: float) -> None:
    """Wait for `ready`; a sampler that ends meanwhile ends the run."""
    deadline = time.monotonic() + timeout_s
    while not ready():
        programs.check_samplers()
        if time.monotonic() > deadline:
            raise RunError(f"{what} did not appear in {timeout_s:.0f} s")
        time.sleep(0.5)


def has_first_sample(sampler_csv: Path) -> bool:
    """Whether a sampler has written a real row; one whose ticks fail first ends the run.

    Its own rows (sampler.*) are there even when every read fails, so they do not count.
    """
    if not sampler_csv.exists():
        return False
    with sampler_csv.open(newline="") as handle:
        for row in csv.DictReader(line for line in handle if not line.startswith("#")):
            if not row["value"]:  # a row still being written, or a read NVML refused
                continue
            if row["metric"] == "sampler.tick_failed":
                raise RunError(f"{sampler_csv.name} cannot sample: {row['value']}")
            if not row["metric"].startswith("sampler."):
                return True
    return False


def measure_settings(config: dict[str, Any]) -> tuple[list[str], float]:
    """Check [measure] and return its system sources and sampling interval."""
    measure = config["measure"]
    sources: list[str] = measure["sources"]
    unknown = [source for source in sources if source not in SYSTEM_SOURCES]
    if unknown:
        raise RunError(f"unknown sources {unknown}; use any of {list(SYSTEM_SOURCES)} "
                       "(metrics is always sampled)")
    if len(set(sources)) != len(sources):
        raise RunError(f"sources {sources} name a source twice")
    interval_s: float = measure["interval_s"]
    if not interval_s > 0:
        raise RunError(f"interval_s is {interval_s}; it must be above 0")
    return sources, interval_s


def start_and_note(programs: Programs, config: dict[str, Any]) -> None:
    """Start the server and log its start time, pid and GPU block count."""
    began = time.monotonic()
    start_server(programs, config["server"], config["measure"])
    run_dir = programs.run_dir
    programs.note(f"server healthy after {time.monotonic() - began:.0f} s, "
                  f"pid {(run_dir / 'logs/server.pid').read_text().strip()}, "
                  f"num_gpu_blocks {(run_dir / 'config/num_gpu_blocks.txt').read_text().strip()}")


def stop_system_samplers(programs: Programs, sources: list[str]) -> None:
    """Stop the system samplers that are still running."""
    for source in sources:
        if f"sample_{source}" in programs.running:
            programs.stop(f"sample_{source}")


def execute(programs: Programs, config: dict[str, Any], sources: list[str],
            interval_s: float) -> int:
    """The run's steps; returns validate.py's exit status."""
    run_dir, port = programs.run_dir, config["server"]["port"]
    for source in sources:
        start_sampler(programs, source, interval_s, port)
    wait_until(programs, lambda: all(has_first_sample(run_dir / f"system/{source}.csv")
                                     for source in sources),
               "the first sample of every system sampler", SAMPLER_START_TIMEOUT_S)
    start_and_note(programs, config)
    start_sampler(programs, "metrics", interval_s, port)
    wait_until(programs, lambda: has_first_sample(run_dir / "metrics/metrics.csv"),
               "the first /metrics sample", FIRST_SAMPLE_TIMEOUT_S)
    send_load(programs, config)
    programs.note("load done")
    programs.check_samplers()
    time.sleep(interval_s)  # one more sample, so the last one is after the last phase
    programs.stop("sample_metrics")
    status = None
    if config["measure"]["profile"]:
        stop_system_samplers(programs, sources)
        status = summarize(run_dir, programs)  # first, so a failed profile keeps summary/
        send_profile_load(programs, config)
        wait_for_profile(programs, config["server"].get("flags", []))
        programs.note("profile captured")
    stop_server(programs)
    programs.note("server stopped")
    stop_system_samplers(programs, sources)
    return summarize(run_dir, programs) if status is None else status


def summarize(run_dir: Path, programs: Programs) -> int:
    """Write summary.csv, then VALIDATION.txt, and return validate.py's exit status."""
    summary = run_dir / "summary"
    if programs.call("summarize", "bench/analyze/summarize.py", "--run-dir", str(run_dir),
                     "--out", str(summary / "summary.csv")) != 0:
        programs.note("error: summarize failed")
        raise RunError("summarize failed; see logs/summarize.log")
    return programs.call("validate", "bench/analyze/validate.py", "--run-dir", str(run_dir),
                         "--summary", str(summary / "summary.csv"),
                         "--out", str(summary / "VALIDATION.txt"))


def stop_server_after_error(programs: Programs) -> None:
    """Stop the server of a failed run, if it was started and not stopped already.

    If server.py cannot even be started (its log cannot be opened, say), the server's process
    group, from logs/server.pid, gets SIGKILL.
    """
    pid_file = programs.run_dir / "logs/server.pid"
    if programs.server_stopped or not pid_file.exists():
        return
    try:
        programs.call("server_stop", "serving/server.py", "stop", "--run-dir",
                      str(programs.run_dir))
    except OSError:
        kill_group(int(pid_file.read_text()))


def run(config: dict[str, Any], config_file: Path, pod_dir: Path) -> int:
    """Make one run; on any error stop everything that was started and re-raise."""
    sources, interval_s = measure_settings(config)
    refuse_secrets(config["server"])
    programs = make_run(config, config_file, pod_dir)
    try:
        status = execute(programs, config, sources, interval_s)
    except BaseException as error:
        try:
            programs.note(f"error: {type(error).__name__}: {error}")
        finally:  # a full disk must not leave the server running
            programs.kill_all()  # the client and the samplers before the server
            stop_server_after_error(programs)
        raise
    programs.note("VALID" if status == 0 else "INVALID")
    return status


def main() -> None:
    """Read the arguments and the config, make the run and exit with its status."""
    parser = argparse.ArgumentParser(description="Make one run from a TOML config.",
                                     allow_abbrev=False)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--pod-dir", required=True, type=Path)
    args = parser.parse_args()
    with args.config.open("rb") as handle:
        config = tomllib.load(handle)
    for name in STOP_SIGNALS:
        signal.signal(name, stop_on_signal)
    try:
        status = run(config, args.config, args.pod_dir)
    except KeyError as error:
        sys.exit(f"error: missing config key {error}")
    except (RunError, StopRequested) as error:
        sys.exit(f"error: {error}")
    print("VALID" if status == 0 else f"INVALID; see {args.pod_dir}/runs/{config['name']}/summary")
    sys.exit(status)


if __name__ == "__main__":
    main()
