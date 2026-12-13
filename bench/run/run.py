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
  4. write summary/summary.csv and summary/VALIDATION.txt; with mode = "routing" instead
     check metrics/routing.csv against the plan (per level warmup + level x per_client rows
     with distinct request ids, at least one measured row, every row without error and with
     shape_ok 1), note in runs.log what is missing or bad per level, and exit 1 if anything
     is: summarize.py and validate.py read requests.csv, which a routing run does not write
Whatever fails, everything started is stopped (the client and the samplers first, then the
server) and the exit status is not 0, as for an INVALID run. SIGTERM, SIGINT and SIGHUP stop
the run the same way. Every step is also a line in <pod-dir>/logs/runs.log: UTC time, run
name, step, outcome.

With profile = true the server starts with --profiler, but the profile is taken outside the
measured sweep, on the same server: after the sweep all samplers stop and the summary is
written, then one short load (`load.py --profile`, at [measure] profile_level clients, 64
without it, into <run>/profile, with the sweep's prompt set, always streaming) runs, the run
waits up to 180 s for the profiler files of every worker (tensor x pipeline x data-parallel
size) in <run>/profile/traces, and only then stops the server. The profile load numbers its
requests after the sweep's, so that the prefix cache does not answer prompts the sweep already
sent.

Config keys, all required: name; [server] port, env, flags; [load] levels, per_client, warmup,
idle_s, max_tokens, target_prompt_tokens; [measure] sources, interval_s, nccl_log, profile.
Optional: [server] health_timeout_s (a finite number above 0: how many seconds server.py waits
for /health; without it server.py's own default), model with revision (the model to serve and
send the load to; without them serving/runtime.env's model and revision, as before),
vllm_version (the server starts only if the installed vllm is this version), [load] prompt_set
(filler, ultrachat, magicoder, wildchat or editpack; default filler), mode (stream or routing;
default stream), stop_at_eos (true: an answer of the sweep ends at the model's end of sequence
or at max_tokens; default false, every answer runs to max_tokens), answer_hash (true:
requests.csv of the sweep gets the column answer_sha256; default false), both for mode stream
only and never for the profile load, and prompt_part (conversation or question; default
conversation) with
prompt_tokens_max: question needs a dataset prompt_set and prompt_tokens_max >=
target_prompt_tokens, and takes each row's question whole when its prompt has from
target_prompt_tokens to prompt_tokens_max tokens. Without these two keys a prompt has exactly
target_prompt_tokens tokens, as before. A dataset's files are the ones serving/install.sh
downloaded, found through serving/runtime.env (<set>_file may name several, separated by
spaces). mode routing needs profile = false, and --enable-return-routed-experts and
--enable-prefix-caching in [server] flags. interval_s is a finite number above 0 too.
[measure] profile_level (a positive integer) needs profile = true.
Before anything starts the whole config is checked: every required key and its type, no
unknown key in [server], [load] or [measure], the routing flags, a positive integer after -tp,
-pp, -dp or their long forms, no secret, the dataset file. Every problem is listed, and no run
directory is made.
`sources` lists any of host, nvsmi, dcgm, nvlink; metrics is always sampled. nccl_log is passed
to `server.py start --nccl-log`. The copy of the config is the record of what was measured.

Usage: .venv/bin/python bench/run/run.py --config FILE --pod-dir results/<date>-<pod>
"""

import argparse
import csv
import functools
import gzip
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import tomllib
import zlib
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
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
PROMPT_SETS = ("filler", "ultrachat", "magicoder", "wildchat", "editpack")
PROMPT_PARTS = ("conversation", "question")
MODES = ("stream", "routing")
STREAM_ONLY = {"stop_at_eos": "--stop-at-eos", "answer_hash": "--answer-hash"}  # [load] keys
ROUTING_FLAGS = ("--enable-return-routed-experts", "--enable-prefix-caching")
PARALLEL_FLAGS = ("--tensor-parallel-size", "-tp", "--pipeline-parallel-size", "-pp",
                  "--data-parallel-size", "-dp")
SAMPLER_START_TIMEOUT_S = 700  # dcgm: the probe, and up to 600 s for the host engine
FIRST_SAMPLE_TIMEOUT_S = 60
PROFILE_TIMEOUT_S = 180
ANALYSES = ("starved_steps", "gpu_symmetry", "nvlink_bytes_per_token", "energy_per_token",
            "server_phases", "client_turnaround", "cpu", "eplb", "routing", "server_config",
            "profiler_summary")  # bench/analyze


class RunError(Exception):
    """The run cannot go on; the message says why."""


@dataclass(frozen=True)
class LoadChoice:
    """What [load] prompt_set, mode, stop_at_eos and answer_hash add to load.py's arguments;
    nothing for an absent key."""
    routing: bool
    mode_args: tuple[str, ...]  # only the sweep's
    prompt_args: tuple[str, ...]  # also the profile load's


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


@functools.cache
def read_runtime() -> dict[str, str]:
    """serving/runtime.env, read once; $name in a value is an earlier setting, as in server.py."""
    values: dict[str, str] = {}
    for line in (ROOT / "serving/runtime.env").read_text().splitlines():
        key, equals, value = line.partition("=")
        if equals and not line.startswith("#"):
            values[key] = re.sub(r"\$(\w+)", lambda m: values[m[1]], value.strip('"'))
    return values


def setting(runtime: Mapping[str, str], name: str) -> str:
    if name not in runtime:
        raise RunError(f"no {name} in serving/runtime.env")
    return runtime[name]


def served_model(server: Mapping[str, Any]) -> str:
    """[server] model, or without it the model set in serving/runtime.env."""
    model = server.get("model")
    return model if isinstance(model, str) else setting(read_runtime(), "model")


def dataset_files(runtime: Mapping[str, str], prompt_set: str) -> list[Path]:
    """The dataset's files in the Hugging Face cache that install.sh downloads into."""
    repo = setting(runtime, f"{prompt_set}_repo").replace("/", "--")
    snapshot = (Path(setting(runtime, "hf_home")) / "hub" / f"datasets--{repo}" / "snapshots"
                / setting(runtime, f"{prompt_set}_revision"))
    paths = [snapshot / name for name in setting(runtime, f"{prompt_set}_file").split()]
    for path in paths:
        if not path.is_file():
            raise RunError(f"no {prompt_set} dataset file at {path}; run serving/install.sh")
    return paths


def positive_int(value: Any) -> bool:
    return type(value) is int and value > 0  # type(), because a bool is an int


def finite_positive(value: Any) -> bool:
    return type(value) in (int, float) and 0 < value < math.inf


def is_text(value: Any) -> bool:
    return isinstance(value, str)


def list_of(value: Any, fits: Callable[[Any], bool]) -> bool:
    items: Any = value  # isinstance would make `value` a list of unknowns; items stays Any
    return isinstance(value, list) and all(map(fits, items))


type Kind = tuple[Callable[[Any], bool], str]  # whether a value fits, and what it must be
STRINGS: Kind = (lambda value: list_of(value, is_text), "a list of strings")
POSITIVE_INT: Kind = (positive_int, "a positive integer")
FINITE_POSITIVE: Kind = (finite_positive, "a finite number above 0")
TRUE_OR_FALSE: Kind = (lambda value: type(value) is bool, "true or false")
TEXT: Kind = (lambda value: isinstance(value, str) and value.strip() != "", "a non-empty string")
REQUIRED: dict[str, dict[str, Kind]] = {
    "server": {"port": POSITIVE_INT, "env": STRINGS, "flags": STRINGS},
    "load": {
        "levels": (lambda value: list_of(value, positive_int) and value != [],
                   "a non-empty list of positive integers"),
        "per_client": POSITIVE_INT,
        "warmup": (lambda value: type(value) is int and value >= 0, "an integer >= 0"),
        "idle_s": (lambda value: type(value) in (int, float) and 0 <= value < math.inf,
                   "a finite number >= 0"),
        "max_tokens": POSITIVE_INT,
        "target_prompt_tokens": POSITIVE_INT},
    "measure": {
        "sources": (lambda value: (list_of(value, SYSTEM_SOURCES.__contains__)
                                   and len(set(value)) == len(value)),
                    f"a list of {', '.join(SYSTEM_SOURCES)}, each at most once "
                    "(metrics is always sampled)"),
        "interval_s": FINITE_POSITIVE,
        "nccl_log": TRUE_OR_FALSE,
        "profile": TRUE_OR_FALSE}}
OPTIONAL: dict[str, dict[str, Kind]] = {
    "server": {"health_timeout_s": FINITE_POSITIVE, "model": TEXT, "revision": TEXT,
               "vllm_version": TEXT},
    "load": {
        "prompt_set": (lambda value: value in PROMPT_SETS, f"one of {', '.join(PROMPT_SETS)}"),
        "mode": (lambda value: value in MODES, f"one of {', '.join(MODES)}"),
        "prompt_part": (lambda value: value in PROMPT_PARTS, f"one of {', '.join(PROMPT_PARTS)}"),
        "prompt_tokens_max": POSITIVE_INT,
        "stop_at_eos": TRUE_OR_FALSE,
        "answer_hash": TRUE_OR_FALSE},
    "measure": {"profile_level": POSITIVE_INT}}


def table_of(config: Mapping[str, Any], name: str) -> dict[str, Any]:
    """The table `name` of the config; empty when it is missing or no table."""
    if not isinstance(config.get(name), dict):
        return {}
    table: dict[str, Any] = config[name]
    return table


def table_problems(config: Mapping[str, Any], name: str) -> list[str]:
    """What is wrong with the keys and values of one table."""
    if not isinstance(config.get(name), dict):
        return [f"[{name}] must be a table" if name in config else f"[{name}] is missing"]
    table, kinds = table_of(config, name), REQUIRED[name] | OPTIONAL[name]
    problems = [f"[{name}] {key} is missing" for key in REQUIRED[name] if key not in table]
    problems += [f"[{name}] has an unknown key {key!r}" for key in table if key not in kinds]
    for key, (fits, wanted) in kinds.items():
        if key in table and not fits(table[key]):
            # env and flags are never quoted: they may hold a secret
            got = "" if key in ("env", "flags") else f", not {table[key]!r}"
            problems.append(f"[{name}] {key} must be {wanted}{got}")
    return problems


def positive_text(text: str) -> bool:
    try:
        return int(text) > 0
    except ValueError:
        return False


def flag_problems(flags: Sequence[str], routing: bool) -> list[str]:
    """The flags routing needs, and the values of the parallel sizes."""
    problems = [f"mode routing needs {flag} in [server] flags"
                for flag in ROUTING_FLAGS if routing and flag not in flags]
    for position, flag in enumerate(flags):
        name, equals, value = flag.partition("=")
        if name not in PARALLEL_FLAGS:
            continue
        if not equals:
            value = flags[position + 1] if position + 1 < len(flags) else ""
        if not positive_text(value):
            problems.append(f"[server] flags: {name} needs a positive integer, not {value!r}")
    return problems


def cross_problems(config: Mapping[str, Any], runtime: Mapping[str, str]) -> list[str]:
    """What no single value shows: the flags, mode and profile, secrets, the dataset file."""
    server, load, measure = (table_of(config, name) for name in REQUIRED)
    routing = load.get("mode") == "routing"
    problems: list[str] = []
    if routing and measure.get("profile") is True:
        problems.append("mode routing measures no timing; set profile = false")
    problems += [f"mode routing cannot take {key} = true"
                 for key in STREAM_ONLY if routing and load.get(key) is True]
    flags: list[str] = []
    if list_of(server.get("flags", []), is_text):
        flags = server.get("flags", [])
        problems += flag_problems(flags, routing)
    env: list[str] = server["env"] if list_of(server.get("env"), is_text) else []
    try:
        refuse_secrets({"env": env, "flags": flags})
    except RunError as error:
        problems.append(str(error))
    prompt_set = load.get("prompt_set", "filler")
    if prompt_set in PROMPT_SETS and prompt_set != "filler":
        try:
            dataset_files(runtime, prompt_set)
        except RunError as error:
            problems.append(str(error))
    if "profile_level" in measure and measure.get("profile") is not True:
        problems.append("[measure] profile_level needs profile = true")
    if ("model" in server) != ("revision" in server):
        problems.append("[server] model and revision go together")
    return problems + band_problems(load)


def band_problems(load: Mapping[str, Any]) -> list[str]:
    """prompt_part question and prompt_tokens_max: together, on a dataset, above the target."""
    question = load.get("prompt_part") == "question"
    most, least = load.get("prompt_tokens_max"), load.get("target_prompt_tokens")
    problems: list[str] = []
    if question and load.get("prompt_set", "filler") == "filler":
        problems.append("prompt_part question needs a dataset prompt_set")
    if question != ("prompt_tokens_max" in load):
        problems.append("prompt_part = \"question\" and prompt_tokens_max go together")
    if isinstance(most, int) and isinstance(least, int) and most < least:
        problems.append(f"prompt_tokens_max {most} is below target_prompt_tokens {least}")
    return problems


def config_problems(config: Mapping[str, Any], runtime: Mapping[str, str]) -> list[str]:
    """Everything wrong with a config, one message each; empty when the run can start."""
    problems: list[str] = []
    if "name" not in config:
        problems.append("name is missing")
    elif not (isinstance(config["name"], str) and config["name"]):
        problems.append(f"name must be a non-empty string, not {config['name']!r}")
    for table in REQUIRED:
        problems += table_problems(config, table)
    return problems + cross_problems(config, runtime)


def load_choice(config: dict[str, Any], runtime: Mapping[str, str]) -> LoadChoice:
    """What [load] prompt_set and mode of a checked config add to load.py's arguments."""
    load = config["load"]
    prompt_set, mode = load.get("prompt_set", "filler"), load.get("mode", "stream")
    mode_args = ("--mode", mode) if "mode" in load else ()
    mode_args += tuple(flag for key, flag in STREAM_ONLY.items() if load.get(key) is True)
    prompt_args = ("--prompt-set", prompt_set) if "prompt_set" in load else ()
    if prompt_set != "filler":
        prompt_args += ("--dataset-file", *map(str, dataset_files(runtime, prompt_set)))
    if "prompt_part" in load:
        prompt_args += ("--prompt-part", load["prompt_part"])
    if "prompt_tokens_max" in load:
        prompt_args += ("--prompt-tokens-max", str(load["prompt_tokens_max"]))
    return LoadChoice(mode == "routing", mode_args, prompt_args)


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


def health_timeout_args(server: dict[str, Any]) -> tuple[str, ...]:
    """server.py's --health-timeout-s from [server] health_timeout_s; nothing without the key."""
    if "health_timeout_s" not in server:
        return ()
    return ("--health-timeout-s", str(server["health_timeout_s"]))


def model_args(server: dict[str, Any]) -> tuple[str, ...]:
    """server.py's --model, --revision and --vllm-version from [server]; nothing without them."""
    args: tuple[str, ...] = ()
    if "model" in server:
        args += ("--model", server["model"], "--revision", server["revision"])
    if "vllm_version" in server:
        args += ("--vllm-version", server["vllm_version"])
    return args


def start_server(programs: Programs, server: dict[str, Any], measure: dict[str, Any]) -> None:
    """Start the server with server.py and fail if that exits non-zero."""
    env = [arg for pair in server.get("env", []) for arg in ("--env", pair)]
    options = [option for option, wanted in (("--nccl-log", measure["nccl_log"]),
                                             ("--profiler", measure["profile"])) if wanted]
    status = programs.call("server_start", "serving/server.py", "start", "--run-dir",
                           str(programs.run_dir), "--port", str(server["port"]), *env, *options,
                           *health_timeout_args(server), *model_args(server), "--",
                           *server.get("flags", []))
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
        "--model", served_model(config["server"]), "--run-dir", str(run_dir),
        "--target-prompt-tokens", str(config["load"]["target_prompt_tokens"]),
        *programs.clock.arguments(), *load_args)
    while process.poll() is None:
        programs.check_samplers()
        time.sleep(2)
    status = programs.running.pop(name).returncode
    if status != 0:
        kill_group(process.pid)  # the client processes it started must not stay
        raise RunError(f"{name} exited with {status}; see logs/{name}.log")


def send_load(programs: Programs, config: dict[str, Any], choice: LoadChoice) -> None:
    """Send the measured sweep, with the levels and sizes from [load]."""
    load = config["load"]
    run_load(programs, "load", config, programs.run_dir,
             "--levels", ",".join(str(level) for level in load["levels"]),
             "--per-client", str(load["per_client"]), "--warmup", str(load["warmup"]),
             "--idle-s", str(load["idle_s"]), "--max-tokens", str(load["max_tokens"]),
             *choice.mode_args, *choice.prompt_args)


def send_profile_load(programs: Programs, config: dict[str, Any], choice: LoadChoice) -> None:
    """A short load with the profiler on, into <run>/profile, outside the measured sweep.

    Its requests are numbered after the sweep's: the same number is the same prompt, which the
    prefix cache would answer instead of prefilling it, and the profile would show that.
    Its text is of the sweep's prompt set.
    """
    load = config["load"]
    first_number = 1 + sum(load["warmup"] + level * load["per_client"] for level in load["levels"])
    run_load(programs, "profile_load", config, programs.run_dir / "profile",
             "--first-number", str(first_number),
             "--levels", str(config["measure"].get("profile_level", 64)), "--per-client", "2",
             "--warmup", "2", "--max-tokens", "64", "--idle-s", "0", "--profile",
             *choice.prompt_args)


def flag_value(flags: list[str], *names: str) -> int:
    """The number of the last of `names` in the server flags, as `-x N` or `-x=N`; 1 without."""
    value = 1
    for position, flag in enumerate(flags):
        name, equals, number = flag.partition("=")
        if name in names and (equals or position + 1 < len(flags)):
            value = int(number if equals else flags[position + 1])
    return value


def gzip_complete(path: Path) -> bool:
    """Whether a gzip file holds data and reads to its end; one still being written does not."""
    try:
        with gzip.open(path) as handle:
            if not handle.read(1):  # an empty file reads to its end without an error
                return False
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
    """The system sources and the sampling interval of a checked [measure]."""
    measure = config["measure"]
    return measure["sources"], measure["interval_s"]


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


def execute(programs: Programs, config: dict[str, Any], choice: LoadChoice,
            sources: list[str], interval_s: float) -> int:
    """The run's steps; returns validate.py's exit status, or for routing that of its rows."""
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
    send_load(programs, config, choice)
    programs.note("load done")
    programs.check_samplers()
    time.sleep(interval_s)  # one more sample, so the last one is after the last phase
    programs.stop("sample_metrics")
    status = None
    if config["measure"]["profile"]:
        stop_system_samplers(programs, sources)
        status = summarize(run_dir, programs)  # first, so a failed profile keeps summary/
        send_profile_load(programs, config, choice)
        wait_for_profile(programs, config["server"].get("flags", []))
        programs.note("profile captured")
    stop_server(programs)
    programs.note("server stopped")
    stop_system_samplers(programs, sources)
    if choice.routing:
        status = check_routing(programs, config["load"])
    elif status is None:
        status = summarize(run_dir, programs)
    analyze(programs)
    return status


def good_row(row: Mapping[str, str]) -> bool:
    return not row["error"] and row["shape_ok"] == "1"


def level_faults(rows: Sequence[Mapping[str, str]], planned: int) -> list[str]:
    """What the routing rows of one level lack or get wrong."""
    faults: list[str] = []
    if len(rows) != planned:
        faults.append(f"rows: {len(rows)}, planned {planned}")
    repeated = len(rows) - len({row["request_id"] for row in rows})
    if repeated:
        faults.append(f"repeated request_id: {repeated}")
    bad = [row for row in rows if not good_row(row)]
    if bad:
        faults.append(f"rows with an error or shape_ok not 1: {len(bad)}, "
                      f"first {bad[0]['request_id']}")
    return faults


def routing_faults(rows: Sequence[Mapping[str, str]], load: Mapping[str, Any]) -> list[str]:
    """What keeps routing.csv from being the whole plan of [load]; empty when nothing does."""
    planned: Counter[str] = Counter()
    for level in load["levels"]:
        planned[str(level)] += load["warmup"] + level * load["per_client"]
    faults: list[str] = []
    for level in dict.fromkeys([*planned, *(row["level"] for row in rows)]):  # in plan order
        found = level_faults([row for row in rows if row["level"] == level], planned[level])
        if found:
            faults.append(f"level {level}: {', '.join(found)}")
    if not any(row["warmup"] == "0" for row in rows):
        faults.append("no measured row")
    return faults


def check_routing(programs: Programs, load: Mapping[str, Any]) -> int:
    """Check routing.csv against the plan and note the outcome; 1 when anything is wrong."""
    with (programs.run_dir / "metrics/routing.csv").open(newline="") as handle:
        rows = list(csv.DictReader(line for line in handle if not line.startswith("#")))
    faults = routing_faults(rows, load)
    programs.note(f"routing.csv: {len(rows)} rows, {sum(map(good_row, rows))} with no error and "
                  f"shape_ok 1; {'; '.join(faults) or 'every level complete'}")
    return 1 if faults else 0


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


def analyze(programs: Programs) -> None:
    """Run every analysis on the stopped run, each logging into logs/<name>.log. A failed one
    is noted in runs.log and changes neither the run's VALID nor its routing check."""
    for name in ANALYSES:
        status = programs.call(name, f"bench/analyze/{name}.py", "--run-dir",
                               str(programs.run_dir))
        if status != 0:
            programs.note(f"error: {name} exited with {status}; see logs/{name}.log")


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


def verdict(config: dict[str, Any], status: int) -> tuple[str, str]:
    """The run's last word and where to look when it is bad; a routing run is not validated."""
    if config["load"].get("mode") == "routing":
        return "ROUTING OK" if status == 0 else "ROUTING BAD", "metrics/routing.csv"
    return "VALID" if status == 0 else "INVALID", "summary"


def run(config: dict[str, Any], config_file: Path, pod_dir: Path) -> int:
    """Check the config, then make one run; on any error stop everything started and re-raise."""
    problems = config_problems(config, read_runtime())
    if problems:
        raise RunError("\n  ".join([f"the config has {len(problems)} problem(s):", *problems]))
    sources, interval_s = measure_settings(config)
    choice = load_choice(config, read_runtime())
    programs = make_run(config, config_file, pod_dir)
    try:
        status = execute(programs, config, choice, sources, interval_s)
    except BaseException as error:
        try:
            programs.note(f"error: {type(error).__name__}: {error}")
        finally:  # a full disk must not leave the server running
            programs.kill_all()  # the client and the samplers before the server
            stop_server_after_error(programs)
        raise
    programs.note(verdict(config, status)[0])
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
    word, where = verdict(config, status)
    print(word if status == 0 else f"{word}; see {args.pod_dir}/runs/{config['name']}/{where}")
    sys.exit(status)


if __name__ == "__main__":
    main()
