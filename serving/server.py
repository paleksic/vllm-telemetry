"""Start and stop the vLLM server of a run; the command line only calls start() and stop().

start() launches `vllm serve` from the venv of runtime.env with everything after `--`
passed through as it is, waits for /health and records the server in the run directory:
logs/server.log, logs/server.pid, config/server_argv.txt, config/server_env.txt,
config/num_gpu_blocks.txt, metrics/metrics_at_start.txt. stop() sends SIGTERM to that pid.

Usage: python3 serving/server.py start --run-dir DIR [--port 8000] [--env KEY=VALUE ...]
           -- <vllm flags>
       python3 serving/server.py stop --run-dir DIR
"""

import argparse
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path

HOST = "127.0.0.1"
HEALTH_TIMEOUT_S = 600
STOP_TIMEOUT_S = 60


class ServerError(Exception):
    """The server did not start or stop as asked; the message says why."""


def read_runtime() -> dict[str, str]:
    """runtime.env as a dict; $name inside a value is replaced by an earlier setting."""
    values: dict[str, str] = {}
    for line in Path(__file__).with_name("runtime.env").read_text().splitlines():
        key, equals, value = line.partition("=")
        if equals and not line.startswith("#"):
            values[key] = re.sub(r"\$(\w+)", lambda m: values[m[1]], value.strip('"'))
    return values


def has_exited(pid: int) -> bool:
    try:
        reaped, _ = os.waitpid(pid, os.WNOHANG)  # reaps a child, so it never lingers as a zombie
        return reaped == pid
    except ChildProcessError:
        pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def is_healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://{HOST}:{port}/health", timeout=2):
            return True
    except (urllib.error.URLError, OSError):
        return False


def wait_healthy(proc: subprocess.Popen[bytes], port: int, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while not is_healthy(port):
        if proc.poll() is not None:
            raise ServerError(f"vllm serve exited with {proc.returncode} before /health; "
                              "see logs/server.log")
        if time.monotonic() > deadline:
            raise ServerError(f"/health not OK after {timeout_s:.0f} s; the server (pid "
                              f"{proc.pid}) is still running, stop it with the stop command")
        time.sleep(2)


def start(run_dir: Path, port: int = 8000, env: Sequence[str] = (),
          flags: Sequence[str] = (), health_timeout_s: float = HEALTH_TIMEOUT_S) -> None:
    runtime = read_runtime()
    argv = [f"{runtime['venv']}/bin/vllm", "serve", runtime["model"],
            "--revision", runtime["revision"], "--served-model-name", runtime["model"],
            "--gpu-memory-utilization", runtime["gpu_memory_utilization"],
            "--host", HOST, "--port", str(port), *flags]
    server_env = {"VLLM_NO_USAGE_STATS": "1", "VLLM_DO_NOT_TRACK": "1", "DO_NOT_TRACK": "1",
                  "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_OFFLINE": "1",
                  "HF_HOME": runtime["hf_home"]}
    for pair in env:
        key, _, value = pair.partition("=")
        server_env[key] = value

    for folder in ("logs", "config", "metrics"):
        (run_dir / folder).mkdir(parents=True, exist_ok=True)
    (run_dir / "config/server_argv.txt").write_text("\n".join(argv) + "\n")
    (run_dir / "config/server_env.txt").write_text(
        "".join(f"{key}={value}\n" for key, value in server_env.items()))

    with (run_dir / "logs/server.log").open("ab") as log:
        try:
            proc = subprocess.Popen(argv, env={**os.environ, **server_env}, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as error:
            raise ServerError(f"cannot run {argv[0]}: {error}; run serving/install.sh") from error
    (run_dir / "logs/server.pid").write_text(f"{proc.pid}\n")
    wait_healthy(proc, port, health_timeout_s)

    with urllib.request.urlopen(f"http://{HOST}:{port}/metrics", timeout=10) as response:
        metrics = response.read().decode()
    (run_dir / "metrics/metrics_at_start.txt").write_text(metrics)
    blocks = re.search(r'^vllm:cache_config_info\{.*?\bnum_gpu_blocks="(\d+)"', metrics, re.M)
    if not blocks:
        raise ServerError("no num_gpu_blocks label in vllm:cache_config_info of "
                          "metrics/metrics_at_start.txt")
    (run_dir / "config/num_gpu_blocks.txt").write_text(blocks[1] + "\n")


def stop(run_dir: Path, timeout_s: float = STOP_TIMEOUT_S) -> None:
    pid_file = run_dir / "logs/server.pid"
    if not pid_file.exists():
        raise ServerError(f"no {pid_file}; was the server started with this --run-dir?")
    pid = int(pid_file.read_text())
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + timeout_s
    while not has_exited(pid):
        if time.monotonic() > deadline:
            raise ServerError(f"pid {pid} still running {timeout_s:.0f} s after SIGTERM")
        time.sleep(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Start or stop the vLLM server of a run.")
    commands = parser.add_subparsers(dest="command", required=True)
    start_parser = commands.add_parser(
        "start", help="start vllm serve and wait for /health; flags after -- go to vllm serve")
    start_parser.add_argument("--run-dir", required=True, type=Path)
    start_parser.add_argument("--port", type=int, default=8000)
    start_parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                              help="environment variable for the server (repeatable)")
    start_parser.add_argument("flags", nargs="*", help="vllm serve flags, after --")
    stop_parser = commands.add_parser("stop", help="SIGTERM the server and wait for it to exit")
    stop_parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()

    try:
        if args.command == "start":
            flags: list[str] = args.flags
            start(args.run_dir, args.port, args.env, flags[1:] if flags[:1] == ["--"] else flags)
            print(f"server healthy; pid in {args.run_dir}/logs/server.pid")
        else:
            stop(args.run_dir)
            print("server stopped")
    except ServerError as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
