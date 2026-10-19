"""Make one run from a TOML file: start the samplers and the server, send the load, summarize.

Every program (sampler, server.py, load.py, summarize.py, validate.py) is its own process,
started with this interpreter, with stdout and stderr in <run>/logs/<name>.log. Steps:
  1. copy the config and write config/env.json (harness commit, Python, host, GPUs)
  2. start the system samplers, then the server, then the metrics sampler
  3. send the load, then stop the metrics sampler, the server and the system samplers
  4. write summary/summary.csv and summary/VALIDATION.txt
Whatever fails, everything started is stopped and the exit status is not 0, as for an INVALID run.

Config keys: name; [server] port, env, flags; [load] levels, per_client, warmup, idle_s,
max_tokens, target_prompt_tokens; [samplers] sources, interval_s. Source `metrics` is always
sampled, `sources` lists the others (host, dcgm, nvlink).

Usage: .venv/bin/python bench/run/run.py --config FILE --pod-dir results/<date>-<pod>
"""

import argparse
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
FOLDERS = ("config", "metrics", "system", "logs", "summary")
STOP_TIMEOUT_S = 60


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


def command_output(*command: str) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True,
                              cwd=ROOT).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise RunError(f"{' '.join(command)} failed: {error}") from error


def gpus() -> list[dict[str, str]]:
    fields = ["index", "name", "driver_version"]
    lines = command_output("nvidia-smi", f"--query-gpu={','.join(fields)}",
                           "--format=csv,noheader").splitlines()
    return [dict(zip(fields, (value.strip() for value in line.split(",")))) for line in lines]


def environment() -> dict[str, Any]:
    return {"harness_commit": command_output("git", "rev-parse", "HEAD"),
            "harness_tree_clean": not command_output("git", "status", "--porcelain",
                                                     "--untracked-files=no"),
            "python": sys.version, "hostname": socket.gethostname(), "gpus": gpus()}


def start_sampler(programs: Programs, source: str, interval_s: float) -> None:
    args = ["--source", source, "--run-dir", str(programs.run_dir),
            "--interval-s", str(interval_s)]
    if source == "host":
        for label, pid_file in (("server", "server.pid"), ("client", "load.pid")):
            args += ["--pid-file", f"{label}={programs.run_dir / 'logs' / pid_file}"]
    programs.launch(f"sample_{source}", "bench/sample/sample.py", *args)


def start_server(programs: Programs, server: dict[str, Any]) -> None:
    env = [arg for pair in server.get("env", []) for arg in ("--env", pair)]
    status = programs.call("server_start", "serving/server.py", "start", "--run-dir",
                           str(programs.run_dir), "--port", str(server["port"]), *env, "--",
                           *server.get("flags", []))
    if status != 0:
        raise RunError(f"server start exited with {status}; see logs/server_start.log")


def stop_server(programs: Programs) -> None:
    status = programs.call("server_stop", "serving/server.py", "stop", "--run-dir",
                           str(programs.run_dir))
    if status != 0:
        raise RunError(f"server stop exited with {status}; see logs/server_stop.log")


def send_load(programs: Programs, config: dict[str, Any]) -> None:
    load, run_dir = config["load"], programs.run_dir
    process = programs.launch(
        "load", "bench/run/load.py", "--base-url", f"http://127.0.0.1:{config['server']['port']}",
        "--model", served_model(), "--run-dir", str(run_dir),
        "--levels", ",".join(str(level) for level in load["levels"]),
        "--per-client", str(load["per_client"]), "--warmup", str(load["warmup"]),
        "--idle-s", str(load["idle_s"]), "--max-tokens", str(load["max_tokens"]),
        "--target-prompt-tokens", str(load["target_prompt_tokens"]))
    (run_dir / "logs/load.pid").write_text(f"{process.pid}\n")
    while process.poll() is None:
        programs.check_samplers()
        time.sleep(2)
    status = programs.running.pop("load").returncode
    if status != 0:
        raise RunError(f"load exited with {status}; see logs/load.log")


def make_run(config: dict[str, Any], config_file: Path, pod_dir: Path) -> Programs:
    run_dir = pod_dir / "runs" / config["name"]
    if run_dir.exists():
        raise RunError(f"{run_dir} already exists")
    env = environment()
    for folder in FOLDERS:
        (run_dir / folder).mkdir(parents=True)
    shutil.copy(config_file, run_dir / "config" / config_file.name)
    (run_dir / "config/env.json").write_text(json.dumps(env, indent=2) + "\n")
    return Programs(run_dir)


def execute(programs: Programs, config: dict[str, Any]) -> None:
    sources: list[str] = config["samplers"]["sources"]
    interval_s: float = config["samplers"]["interval_s"]
    for source in sources:
        start_sampler(programs, source, interval_s)
    start_server(programs, config["server"])
    start_sampler(programs, "metrics", interval_s)
    send_load(programs, config)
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
    programs = make_run(config, config_file, pod_dir)
    try:
        execute(programs, config)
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
