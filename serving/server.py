"""Start and stop the vLLM server of a run; the command line only calls start() and stop().

start() launches `vllm serve` from vllm_bin_dir of runtime.env with everything after `--`
passed through as it is, waits for /health (--health-timeout-s seconds at most, default 600)
and records the server in the run directory:
logs/server.log, logs/server.pid, config/server_argv.txt, config/server_env.txt,
config/num_gpu_blocks.txt, metrics/metrics_at_start.txt, and once it is healthy
config/env.json (harness, server processes, versions, machine, GPUs; a command that fails is
recorded with its exit code and error), config/model_config.json, config/vllm_version.py.
A start that fails after the server is launched stops it again before it reports the error.
stop() sends SIGTERM to the server's process group, SIGKILL after 60 s, then writes
system/after_stop_<s>s.txt: what the GPUs, /dev/shm and vLLM's processes (their command
lines redacted as argv is) look like <s> seconds after the server is gone, and at the last of
those moments also
system/after_stop_<s>s.xml, the full `nvidia-smi -q -x`.

--model M --revision R serve that model instead of runtime.env's. --vllm-version V refuses to
launch unless vllm_python's installed vllm is version V.

Usage: python3 serving/server.py start --run-dir DIR [--port 8000] [--env KEY=VALUE ...]
           [--nccl-log] [--profiler] [--health-timeout-s SECONDS]
           [--model M --revision R] [--vllm-version V] -- <vllm flags>
       python3 serving/server.py stop --run-dir DIR [--after-stop 5,30]
"""

import argparse
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"
HEALTH_TIMEOUT_S = 600
STOP_TIMEOUT_S = 60
KILL_TIMEOUT_S = 30
COMMAND_TIMEOUT_S = 60
VLLM_SETTINGS = ("vllm_source", "vllm_bin_dir", "vllm_python")  # recorded in env.json
ENV_PREFIXES = ("NCCL_", "VLLM_", "CUDA_", "HF_", "TORCH_", "PYTORCH_")
SECRET_WORDS = ("TOKEN", "KEY", "SECRET", "PASSWORD")
NAME_WORDS = re.compile(r"[_-]")
URL_CREDENTIALS = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://)[^/?#\s]*@")
# the variables that change how the all-reduce and NCCL behave: recorded even when unset
WATCHED_ENV = (
    "VLLM_ALLREDUCE_USE_FLASHINFER", "VLLM_ALLREDUCE_USE_SYMM_MEM",
    "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC", "VLLM_FLASHINFER_ALLREDUCE_BACKEND",
    "VLLM_USE_NCCL_SYMM_MEM", "VLLM_DISABLE_PYNCCL", "VLLM_SKIP_P2P_CHECK", "VLLM_NCCL_SO_PATH",
    "VLLM_BATCH_INVARIANT", "VLLM_WORKER_MULTIPROC_METHOD", "NCCL_DEBUG", "NCCL_DEBUG_SUBSYS",
    "NCCL_DEBUG_FILE", "NCCL_P2P_DISABLE", "NCCL_P2P_LEVEL", "NCCL_SHM_DISABLE",
    "NCCL_CUMEM_ENABLE", "NCCL_ALGO", "NCCL_PROTO", "VLLM_PP_LAYER_PARTITION",
    "VLLM_USE_V2_MODEL_RUNNER", "VLLM_DISTRIBUTED_USE_SPLIT_GROUP", "VLLM_LOGGING_LEVEL",
    "NCCL_NVLS_ENABLE")
NVIDIA_SMI_QUERIES = (
    "--query-gpu=index,uuid,name,driver_version,pci.bus_id,memory.total,memory.used",
    "--query-compute-apps=pid,gpu_uuid,used_memory")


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


def reap(pid: int) -> None:
    """Collect the exit status of our own child, so that it does not stay a zombie."""
    try:
        os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        pass


def group_alive(pgid: int) -> bool:
    """Whether any process of the group is alive; a zombie is finished, the leader's too."""
    reap(pgid)
    for entry in Path("/proc").iterdir():
        text = read_proc(int(entry.name), "stat") if entry.name.isdigit() else ""
        after = text[text.rindex(")") + 2:].split() if ")" in text else []
        if len(after) > 2 and int(after[2]) == pgid and after[0] != "Z":
            return True
    return False


def port_taken(port: int) -> bool:
    try:
        with socket.create_connection((HOST, port), timeout=2):
            return True
    except OSError:
        return False


def is_healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://{HOST}:{port}/health", timeout=2):
            return True
    except (urllib.error.URLError, OSError):
        return False


def wait_healthy(proc: subprocess.Popen[bytes], port: int, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        healthy = is_healthy(port)
        if proc.poll() is not None:
            reason = (f"/health answers on port {port}, so another server is there" if healthy
                      else "before /health; see logs/server.log")
            raise ServerError(f"vllm serve exited with {proc.returncode}; {reason}")
        if healthy:
            return
        if time.monotonic() > deadline:
            raise ServerError(f"/health not OK after {timeout_s:.0f} s")
        time.sleep(2)


def capture(command: Sequence[str | Path]) -> dict[str, Any]:
    """Run a command and keep what it said; one that cannot run or fails is data, not an error."""
    words = [str(word) for word in command]
    try:
        done = subprocess.run(words, capture_output=True, text=True, timeout=COMMAND_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"command": " ".join(words), "exit_code": None, "output": "",
                "error": f"{type(error).__name__}: {error}"}
    return {"command": " ".join(words), "exit_code": done.returncode,
            "output": done.stdout, "error": done.stderr}


def server_argv(runtime: Mapping[str, str], port: int, flags: Sequence[str]) -> list[str]:
    return [f"{runtime['vllm_bin_dir']}/vllm", "serve", runtime["model"],
            "--revision", runtime["revision"], "--served-model-name", runtime["model"],
            "--gpu-memory-utilization", runtime["gpu_memory_utilization"],
            "--host", HOST, "--port", str(port), *flags]


def profiler_flags(run_dir: Path) -> list[str]:
    """vLLM's torch profiler into profile/traces; the server then has /start_profile."""
    return ["--profiler-config.profiler=torch",
            f"--profiler-config.torch_profiler_dir={run_dir.resolve()}/profile/traces",
            "--profiler-config.ignore_frontend=true",
            "--profiler-config.torch_profiler_with_stack=false",
            "--profiler-config.max_iterations=200"]


def server_settings(runtime: Mapping[str, str], run_dir: Path, env: Sequence[str],
                    nccl_log: bool) -> dict[str, str]:
    """The variables this script sets for the server; --env comes last and wins."""
    settings = {"VLLM_NO_USAGE_STATS": "1", "VLLM_DO_NOT_TRACK": "1", "DO_NOT_TRACK": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_OFFLINE": "1",
                "HF_HOME": runtime["hf_home"]}
    if nccl_log:
        settings.update({"NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT",
                         "NCCL_DEBUG_FILE": f"{run_dir.resolve()}/logs/nccl/nccl.%h.%p.log"})
    for pair in env:
        key, _, value = pair.partition("=")
        settings[key] = value
    return settings


def secret_name(name: str) -> bool:
    """Whether a variable or flag name is a secret: one of its words, split at _ and -, is
    TOKEN, KEY, SECRET or PASSWORD. --max-num-batched-tokens and TOKENIZERS_PARALLELISM are not."""
    return any(word in SECRET_WORDS for word in NAME_WORDS.split(name.upper()))


def shown(name: str, value: str) -> str:
    """The value to record; a secret such as HF_TOKEN, or the user and password of a URL in
    any value, is never written."""
    if secret_name(name):
        return "<redacted>"
    return URL_CREDENTIALS.sub(r"\1<redacted>@", value)


def shown_pair(pair: str) -> str:
    key, _, value = pair.partition("=")
    return f"{key}={shown(key, value)}"


def shown_argv(argv: Sequence[str]) -> list[str]:
    """argv with the value of a secret flag or of a secret --env KEY=VALUE redacted, and the
    user and password of a URL in any word."""
    words = list(argv)
    for i, word in enumerate(words):
        flag, equals, value = word.partition("=")
        if word.startswith("--env="):
            words[i] = "--env=" + shown_pair(value)
        elif i > 0 and words[i - 1] == "--env":
            words[i] = shown_pair(word)
        elif word.startswith("-") and secret_name(flag):
            words[i] = f"{flag}=<redacted>" if equals else word
            if not equals and i + 1 < len(words):
                words[i + 1] = "<redacted>"
    return [URL_CREDENTIALS.sub(r"\1<redacted>@", word) for word in words]


def server_env_text(settings: Mapping[str, str], seen: Mapping[str, str]) -> str:
    """What this script sets, every variable of the usual prefixes the server sees, and the
    watched ones with their value or <unset>."""
    lines = [f"{key}={shown(key, value)}" for key, value in settings.items()]
    lines += [f"server sees: {key}={shown(key, value)}" for key, value in sorted(seen.items())
              if key.startswith(ENV_PREFIXES)]
    lines += [f"server gets: {name}={shown(name, seen.get(name, '<unset>'))}"
              for name in WATCHED_ENV]
    return "\n".join(lines) + "\n"


def read_proc(pid: int, name: str) -> str:
    try:
        return (Path("/proc") / str(pid) / name).read_text(errors="replace")
    except OSError:  # the process ended meanwhile
        return ""


def watched_env(pid: int) -> dict[str, str]:
    """The watched variables as the process has them; <unreadable> when /proc says no."""
    try:
        raw = (Path("/proc") / str(pid) / "environ").read_bytes()
    except OSError:
        return {name: "<unreadable>" for name in WATCHED_ENV}
    entries: dict[str, str] = {}
    for item in raw.decode(errors="replace").split("\0"):
        name, equals, value = item.partition("=")
        if equals:
            entries[name] = value
    return {name: shown(name, entries.get(name, "<unset>")) for name in WATCHED_ENV}


def process_info(pid: int) -> dict[str, Any]:
    rss = re.search(r"^VmRSS:\s+(\d+) kB", read_proc(pid, "status"), re.M)
    command = shown_argv(read_proc(pid, "cmdline").rstrip("\0").split("\0"))
    return {"pid": pid, "command": " ".join(command),
            "rss_kib": int(rss[1]) if rss else None, "watched_env": watched_env(pid)}


def parent_pids() -> dict[int, int]:
    parents: dict[int, int] = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            parent = re.search(r"^PPid:\s+(\d+)", read_proc(int(entry.name), "status"), re.M)
            if parent:
                parents[int(entry.name)] = int(parent[1])
    return parents


def descendants(root: int) -> list[int]:
    parents = parent_pids()
    found: list[int] = []
    todo = [root]
    while todo:
        current = todo.pop()
        children = [pid for pid, parent in parents.items() if parent == current]
        found += children
        todo += children
    return found


def package_version(python: str, package: str) -> dict[str, Any]:
    return capture([python, "-I", "-c",
                    f"import importlib.metadata as m; print(m.version('{package}'))"])


def package_file(python: str, package: str) -> Path | None:
    """The file `python` would import as `package`, found without importing the package."""
    found = capture([python, "-I", "-c",
                     f"import importlib.util as u; print(u.find_spec('{package}').origin)"])
    origin = found["output"].strip()
    return Path(origin) if found["exit_code"] == 0 and origin else None


def own_cgroup() -> Path:
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            return Path("/sys/fs/cgroup") / line[3:].lstrip("/")
    return Path("/sys/fs/cgroup")


def machine_info(volume: str) -> dict[str, Any]:
    cgroup = own_cgroup()
    return {"os_release": capture(["cat", "/etc/os-release"]), "uname": capture(["uname", "-a"]),
            "cgroup_path": str(cgroup),
            "memory_max": capture(["cat", cgroup / "memory.max"]),
            "memory_current": capture(["cat", cgroup / "memory.current"]),
            "mem_total": capture(["grep", "^MemTotal", "/proc/meminfo"]),
            "boot_time": capture(["grep", "^btime", "/proc/stat"]),
            "uptime": capture(["uptime"]), "volume_df": capture(["df", "-h", volume])}


def flag_number(flags: Sequence[str], *names: str) -> int | None:
    """The number of the last of `names` in the flags, as `-x N` or `-x=N`; None without them."""
    value = None
    for position, flag in enumerate(flags):
        name, equals, number = flag.partition("=")
        if name in names and (equals or position + 1 < len(flags)):
            value = int(number if equals else flags[position + 1])
    return value


def environment(runtime: Mapping[str, str], pid: int, kv_cache: Mapping[str, Any]
                ) -> dict[str, Any]:
    git = ["git", "-C", ROOT]
    tracked = capture([*git, "status", "--porcelain", "--untracked-files=no"])
    return {
        "harness": {
            "git_commit": capture([*git, "rev-parse", "HEAD"]),
            "git_status_porcelain": capture([*git, "status", "--porcelain"]),
            "tracked_files_modified": bool(tracked["output"].strip()),
            "command": shown_argv(sys.argv)},
        "server": {**process_info(pid), "children": [process_info(c) for c in descendants(pid)]},
        "kv_cache": dict(kv_cache),
        "vllm": {name: runtime[name] for name in VLLM_SETTINGS},
        "versions": {name: package_version(runtime["vllm_python"], name)
                     for name in ("vllm", "torch")},
        "machine": machine_info(runtime["volume"]),
        "gpu": {"nvidia_smi": capture(["nvidia-smi"]),
                "query_gpu": capture(["nvidia-smi", NVIDIA_SMI_QUERIES[0], "--format=csv"]),
                "query_compute_apps": capture(["nvidia-smi", NVIDIA_SMI_QUERIES[1],
                                               "--format=csv"])}}


def copy_for_the_record(source: Path | None, target: Path) -> None:
    if source is None or not source.is_file():
        print(f"warning: nothing to copy to {target}", file=sys.stderr)
        return
    shutil.copy(source, target)


def record_environment(run_dir: Path, runtime: Mapping[str, str], pid: int,
                       kv_cache: Mapping[str, Any]) -> None:
    config = run_dir / "config"
    (config / "env.json").write_text(
        json.dumps(environment(runtime, pid, kv_cache), indent=2) + "\n")
    snapshot = (Path(runtime["hf_home"]) / "hub" / f"models--{runtime['model'].replace('/', '--')}"
                / "snapshots" / runtime["revision"])
    copy_for_the_record(snapshot / "config.json", config / "model_config.json")
    vllm_init = package_file(runtime["vllm_python"], "vllm")
    copy_for_the_record(vllm_init.with_name("_version.py") if vllm_init else None,
                        config / "vllm_version.py")


def record_metrics_at_start(run_dir: Path, port: int) -> int:
    """Save /metrics and the server's num_gpu_blocks, which is returned."""
    with urllib.request.urlopen(f"http://{HOST}:{port}/metrics", timeout=10) as response:
        metrics = response.read().decode()
    (run_dir / "metrics/metrics_at_start.txt").write_text(metrics)
    blocks = re.search(r'^vllm:cache_config_info\{.*?\bnum_gpu_blocks="(\d+)"', metrics, re.M)
    if not blocks:
        raise ServerError("no num_gpu_blocks label in vllm:cache_config_info of "
                          "metrics/metrics_at_start.txt")
    (run_dir / "config/num_gpu_blocks.txt").write_text(blocks[1] + "\n")
    return int(blocks[1])


def check_vllm_version(runtime: Mapping[str, str], wanted: str) -> None:
    """Fail unless vllm_python's installed vllm is version `wanted`."""
    python = runtime["vllm_python"]
    found = package_version(python, "vllm")
    if found["exit_code"] != 0:
        said = found["error"].strip().splitlines() or ["no output"]
        raise ServerError(f"the run wants vLLM {wanted}; {python} cannot tell its vllm "
                          f"version: {said[-1]}")
    if found["output"].strip() != wanted:
        raise ServerError(f"the run wants vLLM {wanted}; {python} has {found['output'].strip()}")


def start(run_dir: Path, port: int = 8000, env: Sequence[str] = (), flags: Sequence[str] = (),
          nccl_log: bool = False, profiler: bool = False,
          health_timeout_s: float = HEALTH_TIMEOUT_S, model: tuple[str, str] | None = None,
          vllm_version: str | None = None) -> None:
    """`model` is a (name, revision) pair in place of runtime.env's model and revision."""
    if port_taken(port):
        raise ServerError(f"port {port} is taken: something already answers on {HOST}:{port}")
    runtime = read_runtime()
    if model is not None:
        runtime = {**runtime, "model": model[0], "revision": model[1]}
    if vllm_version is not None:
        check_vllm_version(runtime, vllm_version)
    argv = server_argv(runtime, port, [*profiler_flags(run_dir), *flags] if profiler else flags)
    settings = server_settings(runtime, run_dir, env, nccl_log)
    server_env = {**os.environ, **settings}

    for folder in ("logs", "config", "metrics"):
        (run_dir / folder).mkdir(parents=True, exist_ok=True)
    if nccl_log:
        (run_dir / "logs/nccl").mkdir(exist_ok=True)
    if profiler:
        (run_dir / "profile/traces").mkdir(parents=True, exist_ok=True)
    (run_dir / "config/server_argv.txt").write_text("\n".join(shown_argv(argv)) + "\n")
    (run_dir / "config/server_env.txt").write_text(server_env_text(settings, server_env))

    with (run_dir / "logs/server.log").open("ab") as log:
        try:
            proc = subprocess.Popen(argv, env=server_env, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        except OSError as error:
            raise ServerError(f"cannot run {argv[0]}: {error}; run serving/install.sh") from error
    try:
        (run_dir / "logs/server.pid").write_text(f"{proc.pid}\n")
        wait_healthy(proc, port, health_timeout_s)
        record_started(run_dir, runtime, proc.pid, port, flags)
    except BaseException:
        end_server(proc.pid, STOP_TIMEOUT_S)
        raise


def record_started(run_dir: Path, runtime: Mapping[str, str], pid: int, port: int,
                   flags: Sequence[str]) -> None:
    """Record a healthy server; a num_gpu_blocks other than expected is an error.

    /metrics reports the sum over all data-parallel engines, the override applies per engine.
    """
    blocks = record_metrics_at_start(run_dir, port)
    override = flag_number(flags, "--num-gpu-blocks-override")
    size = flag_number(flags, "--data-parallel-size", "-dp")
    data_parallel_size = 1 if size is None else size
    expected = None if override is None else override * data_parallel_size
    ok = None if expected is None else blocks == expected
    kv_cache = {"num_gpu_blocks_override": override, "data_parallel_size": data_parallel_size,
                "expected_num_gpu_blocks": expected, "num_gpu_blocks": blocks,
                "num_gpu_blocks_ok": ok}
    record_environment(run_dir, runtime, pid, kv_cache)
    if ok is False:
        raise ServerError(f"the server reports num_gpu_blocks {blocks}, "
                          f"--num-gpu-blocks-override {override} "
                          f"x data_parallel_size {data_parallel_size} = {expected}")


def process_pattern(runtime: Mapping[str, str]) -> str:
    """For pgrep -f: vllm_python, under any of its version suffixes (python, python3,
    python3.12), as the first word, the vllm command as any word, or a VLLM:: title. The command
    is not only first: its script runs as "<interpreter> <bin>/vllm serve"."""
    stem = re.sub(r"3(\.\d+)?$", "", runtime["vllm_python"])
    python = re.escape(stem) + r"(3(\.[0-9]+)?)?"  # pgrep takes a POSIX ERE, which has no \d
    command = re.escape(f"{runtime['vllm_bin_dir']}/vllm")
    return f"^{python}( |$)|(^| ){command}( |$)|^VLLM::"


def shown_listing(output: str) -> str:
    """pgrep -fa's lines, "<pid> <command line>", each command line redacted as an argv is."""
    lines: list[str] = []
    for line in output.splitlines():
        pid, space, command = line.partition(" ")
        lines.append(pid + space + " ".join(shown_argv(command.split())))
    return "".join(f"{line}\n" for line in lines)


def after_stop_text(runtime: Mapping[str, str]) -> str:
    """The state of the GPUs, /dev/shm and vLLM's processes, each command with its status."""
    commands = [
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv"],
        ["nvidia-smi", NVIDIA_SMI_QUERIES[1], "--format=csv"],
        ["ls", "-la", "/dev/shm"]]
    results = [capture(command) for command in commands]
    listing = capture(["pgrep", "-fa", process_pattern(runtime)])
    results.append({**listing, "output": shown_listing(listing["output"])})
    return "".join(f"=== {r['command']} (exit {r['exit_code']})\n{r['output']}{r['error']}"
                   for r in results)


def record_after_stop(run_dir: Path, runtime: Mapping[str, str], seconds: Sequence[int]) -> None:
    stopped = time.monotonic()
    (run_dir / "system").mkdir(parents=True, exist_ok=True)
    for after_s in sorted(seconds):
        time.sleep(max(0.0, stopped + after_s - time.monotonic()))
        (run_dir / f"system/after_stop_{after_s}s.txt").write_text(after_stop_text(runtime))
    if seconds:
        full_smi = capture(["nvidia-smi", "-q", "-x"])
        (run_dir / f"system/after_stop_{max(seconds)}s.xml").write_text(
            full_smi["output"] + full_smi["error"])


def stop(run_dir: Path, after_stop: Sequence[int] = (5, 30),
         timeout_s: float = STOP_TIMEOUT_S) -> None:
    pid_file = run_dir / "logs/server.pid"
    if not pid_file.exists():
        raise ServerError(f"no {pid_file}; was the server started with this --run-dir?")
    end_server(int(pid_file.read_text()), timeout_s)
    record_after_stop(run_dir, read_runtime(), after_stop)


def signal_group(pid: int, signum: int) -> None:
    try:
        os.killpg(pid, signum)  # the server leads its own group: start_new_session
    except ProcessLookupError:
        pass


def wait_exit(pid: int, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while group_alive(pid):
        if time.monotonic() > deadline:
            return False
        time.sleep(1)
    return True


def end_server(pid: int, timeout_s: float) -> None:
    """SIGTERM to the server's process group, and SIGKILL to it if any of it outlives timeout_s.

    The leader can be gone while a GPU worker hangs, so the wait is for the whole group.
    """
    signal_group(pid, signal.SIGTERM)
    if wait_exit(pid, timeout_s):
        return
    print(f"warning: the process group {pid} still runs {timeout_s:.0f} s after SIGTERM; "
          "SIGKILL to it", file=sys.stderr)
    signal_group(pid, signal.SIGKILL)
    if not wait_exit(pid, KILL_TIMEOUT_S):
        raise ServerError(f"the process group {pid} still runs {KILL_TIMEOUT_S} s after SIGKILL")


def positive_seconds(text: str) -> float:
    """A finite number of seconds above 0, for argparse."""
    seconds = float(text)
    if not 0 < seconds < math.inf:  # inf would wait without end; nan fails both
        raise argparse.ArgumentTypeError(f"{text} is not a finite number above 0")
    return seconds


def main() -> None:
    parser = argparse.ArgumentParser(description="Start or stop the vLLM server of a run.",
                                     allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    start_parser = commands.add_parser(
        "start", help="start vllm serve and wait for /health; flags after -- go to vllm serve",
        allow_abbrev=False)
    start_parser.add_argument("--run-dir", required=True, type=Path)
    start_parser.add_argument("--port", type=int, default=8000)
    start_parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                              help="environment variable for the server (repeatable)")
    start_parser.add_argument("--nccl-log", action="store_true",
                              help="NCCL_DEBUG=INFO into logs/nccl/")
    start_parser.add_argument("--profiler", action="store_true",
                              help="vLLM's torch profiler into profile/traces/")
    start_parser.add_argument("--health-timeout-s", type=positive_seconds,
                              default=HEALTH_TIMEOUT_S, metavar="SECONDS",
                              help=f"how long to wait for /health (default: {HEALTH_TIMEOUT_S})")
    start_parser.add_argument("--model", help="the model to serve (with --revision); "
                                              "default: runtime.env's")
    start_parser.add_argument("--revision", help="the model's revision (with --model)")
    start_parser.add_argument("--vllm-version", metavar="V",
                              help="launch only if the installed vllm is version V")
    start_parser.add_argument("flags", nargs="*", help="vllm serve flags, after --")
    stop_parser = commands.add_parser(
        "stop", help="SIGTERM the server's process group, SIGKILL after 60 s, and wait",
        allow_abbrev=False)
    stop_parser.add_argument("--run-dir", required=True, type=Path)
    stop_parser.add_argument("--after-stop", default="5,30", metavar="SECONDS",
                             help="seconds after the stop to record the GPUs (default: 5,30)")
    args = parser.parse_args()
    if args.command == "start" and (args.model is None) != (args.revision is None):
        start_parser.error("--model and --revision go together")

    try:
        if args.command == "start":
            flags: list[str] = args.flags
            model = None if args.model is None else (args.model, args.revision)
            start(args.run_dir, args.port, args.env,
                  flags[1:] if flags[:1] == ["--"] else flags, args.nccl_log, args.profiler,
                  args.health_timeout_s, model, args.vllm_version)
            print(f"server healthy; pid in {args.run_dir}/logs/server.pid")
        else:
            stop(args.run_dir, [int(s) for s in args.after_stop.split(",") if s])
            print("server stopped")
    except ServerError as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
