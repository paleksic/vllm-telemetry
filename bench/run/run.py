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
Whatever fails, everything started is stopped and the exit status is not 0, as for an INVALID run.

A run with profile = true is for the profiler: it slows the server down, so its numbers are
not compared with a run without it (the old harness profiled outside the measured phases).
Make a short run with one level for a profile. The server then starts with --profiler, the load
with --profile, and after the load the run waits for the profiler files of every rank.

Config keys, all required: name; [server] port, env, flags; [load] levels, per_client, warmup,
idle_s, max_tokens, target_prompt_tokens; [measure] sources, interval_s, nccl_log, profile.
`sources` lists any of host, nvsmi, dcgm, nvlink; metrics is always sampled. nccl_log is passed
to `server.py start --nccl-log`, profile to `load.py --profile`. The copy of the config is the
record of what was measured.

Usage: .venv/bin/python bench/run/run.py --config FILE --pod-dir results/<date>-<pod>
"""

import argparse
import csv
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
FOLDERS = ("config", "metrics", "system", "logs", "summary")
STOP_TIMEOUT_S = 60
SYSTEM_SOURCES = ("host", "nvsmi", "dcgm", "nvlink")
SAMPLER_START_TIMEOUT_S = 700  # dcgm: the probe, and up to 600 s for the host engine
FIRST_SAMPLE_TIMEOUT_S = 60
PROFILE_TIMEOUT_S = 180


class RunError(Exception):
    """The run cannot go on; the message says why."""


class Programs:
    """The processes of one run, started with this interpreter and logging into <run>/logs."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.running: dict[str, subprocess.Popen[bytes]] = {}

    def launch(self, name: str, script: str, *args: str) -> subprocess.Popen[bytes]:
        with (self.run_dir / f"logs/{name}.log").open("wb") as log:
            process = subprocess.Popen([sys.executable, str(ROOT / script), *args], stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        self.running[name] = process
        return process

    def call(self, name: str, script: str, *args: str) -> int:
        process = self.launch(name, script, *args)
        status = process.wait()
        del self.running[name]
        return status

    def check_samplers(self) -> None:
        for name, process in self.running.items():
            if name.startswith("sample_") and process.poll() is not None:
                raise RunError(f"{name} ended early with exit code {process.returncode}; "
                               f"see logs/{name}.log")

    def stop(self, name: str) -> None:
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
        for process in self.running.values():
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
        self.running.clear()


def served_model() -> str:
    found = re.search(r'^model="(.*)"', (ROOT / "serving/runtime.env").read_text(), re.M)
    if not found:
        raise RunError("no model in serving/runtime.env")
    return found[1]


def start_sampler(programs: Programs, source: str, interval_s: float, port: int) -> None:
    args = ["--source", source, "--run-dir", str(programs.run_dir),
            "--interval-s", str(interval_s)]
    if source == "metrics":
        args += ["--base-url", f"http://127.0.0.1:{port}"]
    if source == "host":
        for label, pid_file in (("server", "server.pid"), ("client", "load.pid")):
            args += ["--pid-file", f"{label}={programs.run_dir / 'logs' / pid_file}"]
    programs.launch(f"sample_{source}", "bench/sample/sample.py", *args)


def start_server(programs: Programs, server: dict[str, Any], measure: dict[str, Any]) -> None:
    env = [arg for pair in server.get("env", []) for arg in ("--env", pair)]
    options = [option for option, wanted in (("--nccl-log", measure["nccl_log"]),
                                             ("--profiler", measure["profile"])) if wanted]
    status = programs.call("server_start", "serving/server.py", "start", "--run-dir",
                           str(programs.run_dir), "--port", str(server["port"]), *env, *options,
                           "--", *server.get("flags", []))
    if status != 0:
        raise RunError(f"server start exited with {status}; see logs/server_start.log")


def stop_server(programs: Programs) -> None:
    status = programs.call("server_stop", "serving/server.py", "stop", "--run-dir",
                           str(programs.run_dir))
    if status != 0:
        raise RunError(f"server stop exited with {status}; see logs/server_stop.log")


def send_load(programs: Programs, config: dict[str, Any]) -> None:
    load, run_dir = config["load"], programs.run_dir
    profile = ["--profile"] if config["measure"]["profile"] else []
    process = programs.launch(
        "load", "bench/run/load.py", "--base-url", f"http://127.0.0.1:{config['server']['port']}",
        "--model", served_model(), "--run-dir", str(run_dir),
        "--levels", ",".join(str(level) for level in load["levels"]),
        "--per-client", str(load["per_client"]), "--warmup", str(load["warmup"]),
        "--idle-s", str(load["idle_s"]), "--max-tokens", str(load["max_tokens"]),
        "--target-prompt-tokens", str(load["target_prompt_tokens"]), *profile)
    while process.poll() is None:
        programs.check_samplers()
        time.sleep(2)
    status = programs.running.pop("load").returncode
    if status != 0:
        raise RunError(f"load exited with {status}; see logs/load.log")


def flag_value(flags: list[str], name: str) -> int:
    """The number after `name` in the server flags, as `--x N` or `--x=N`; 1 without the flag."""
    for position, flag in enumerate(flags):
        if flag == name and position + 1 < len(flags):
            return int(flags[position + 1])
        if flag.startswith(f"{name}="):
            return int(flag.removeprefix(f"{name}="))
    return 1


def profile_files_exist(profile_dir: Path, ranks: int) -> bool:
    return all((profile_dir / f"profiler_out_{rank}.txt").exists()
               and any(profile_dir.glob(f"rank{rank}.*.pt.trace.json.gz"))
               for rank in range(ranks))


def wait_for_profile(programs: Programs, flags: list[str]) -> None:
    ranks = flag_value(flags, "--tensor-parallel-size") * flag_value(
        flags, "--pipeline-parallel-size")
    profile_dir = programs.run_dir / "system/profile"
    wait_until(programs, lambda: profile_files_exist(profile_dir, ranks),
               f"the profiler files of {ranks} rank(s)", PROFILE_TIMEOUT_S)


def make_run(config: dict[str, Any], config_file: Path, pod_dir: Path) -> Programs:
    run_dir = pod_dir / "runs" / config["name"]
    if run_dir.exists():
        raise RunError(f"{run_dir} already exists")
    for folder in FOLDERS:
        (run_dir / folder).mkdir(parents=True)
    shutil.copy(config_file, run_dir / "config" / config_file.name)
    return Programs(run_dir)


def wait_until(programs: Programs, ready: Callable[[], bool], what: str, timeout_s: float) -> None:
    """Wait for `ready`; a sampler that ends meanwhile ends the run."""
    deadline = time.monotonic() + timeout_s
    while not ready():
        programs.check_samplers()
        if time.monotonic() > deadline:
            raise RunError(f"{what} did not appear in {timeout_s:.0f} s")
        time.sleep(0.5)


def has_first_sample(metrics_csv: Path) -> bool:
    """A whole /metrics row; the sampler's own rows (sampler.*) are there even when it fails."""
    if not metrics_csv.exists():
        return False
    with metrics_csv.open(newline="") as handle:
        return any(row["value"] is not None and not row["metric"].startswith("sampler.")
                   for row in csv.DictReader(handle))


def measure_settings(config: dict[str, Any]) -> tuple[list[str], float]:
    measure = config["measure"]
    sources: list[str] = measure["sources"]
    unknown = [source for source in sources if source not in SYSTEM_SOURCES]
    if unknown:
        raise RunError(f"unknown sources {unknown}; use any of {list(SYSTEM_SOURCES)} "
                       "(metrics is always sampled)")
    return sources, measure["interval_s"]


def execute(programs: Programs, config: dict[str, Any], sources: list[str],
            interval_s: float) -> None:
    run_dir, port = programs.run_dir, config["server"]["port"]
    for source in sources:
        start_sampler(programs, source, interval_s, port)
    wait_until(programs, lambda: all((run_dir / f"system/{source}.csv").exists()
                                     for source in sources),
               "the system samplers' files", SAMPLER_START_TIMEOUT_S)
    start_server(programs, config["server"], config["measure"])
    start_sampler(programs, "metrics", interval_s, port)
    wait_until(programs, lambda: has_first_sample(run_dir / "metrics/metrics.csv"),
               "the first /metrics sample", FIRST_SAMPLE_TIMEOUT_S)
    send_load(programs, config)
    if config["measure"]["profile"]:
        wait_for_profile(programs, config["server"].get("flags", []))
    programs.check_samplers()
    time.sleep(interval_s)  # one more sample, so the last one is after the last phase
    programs.stop("sample_metrics")
    stop_server(programs)
    for source in sources:
        programs.stop(f"sample_{source}")


def summarize(run_dir: Path, programs: Programs) -> int:
    metrics, summary = run_dir / "metrics", run_dir / "summary"
    shared = ["--requests", str(metrics / "requests.csv"), "--phases", str(metrics / "phases.csv"),
              "--metrics", str(metrics / "metrics.csv")]
    if programs.call("summarize", "bench/analyze/summarize.py", *shared,
                     "--out", str(summary / "summary.csv")) != 0:
        raise RunError("summarize failed; see logs/summarize.log")
    return programs.call("validate", "bench/analyze/validate.py", *shared, "--calibration",
                         str(run_dir / "config/calibration.csv"),
                         "--out", str(summary / "VALIDATION.txt"))


def run(config: dict[str, Any], config_file: Path, pod_dir: Path) -> int:
    sources, interval_s = measure_settings(config)
    programs = make_run(config, config_file, pod_dir)
    try:
        execute(programs, config, sources, interval_s)
    except BaseException:
        if (programs.run_dir / "logs/server.pid").exists():
            programs.call("server_stop", "serving/server.py", "stop", "--run-dir",
                          str(programs.run_dir))
        raise
    finally:
        programs.kill_all()
    return summarize(programs.run_dir, programs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Make one run from a TOML config.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--pod-dir", required=True, type=Path)
    args = parser.parse_args()
    with args.config.open("rb") as handle:
        config = tomllib.load(handle)
    try:
        status = run(config, args.config, args.pod_dir)
    except KeyError as error:
        sys.exit(f"error: missing config key {error}")
    except RunError as error:
        sys.exit(f"error: {error}")
    print("VALID" if status == 0 else f"INVALID; see {args.pod_dir}/runs/{config['name']}/summary")
    sys.exit(status)


if __name__ == "__main__":
    main()
