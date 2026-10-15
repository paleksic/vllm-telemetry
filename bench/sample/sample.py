"""Sample one source of the server or the machine into a long CSV: wall_ts, metric, labels, value.

One loop, many sources. Each source is a function that returns the rows of one tick; the
loop writes them every --interval-s until SIGTERM or SIGINT, then exits 0.
  metrics  vLLM's /metrics (--base-url), every sample except the *_created series
  host     cgroup memory and CPU, /proc meminfo and vmstat, and the CPU time of the processes
           (with their children) whose pid is in each --pid-file LABEL=PATH, and of their
           main threads
  dcgm     `dcgmi dmon` over --dcgm-fields, one row per GPU and field
  nvlink   NVLink throughput and error counters of every GPU, through NVML (pynvml)
Each source writes its own file in the run directory: metrics/metrics.csv, system/host.csv,
system/dcgm.csv, system/nvlink.csv.
Linux only; dcgm and nvlink need the GPU pod. Run nvlink with the venv's python (nvidia-ml-py).

Usage: python3 bench/sample/sample.py --source metrics --run-dir DIR
"""

import argparse
import atexit
import csv
import os
import pty
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

Row = tuple[float, str, str, str]  # wall_ts, metric, labels, value
Source = Callable[[], list[Row]]

PROC = Path("/proc")
CGROUP_ROOT = Path("/sys/fs/cgroup")
SAMPLE_LINE = re.compile(r"([^\s{]+)(?:\{(.*)\})?\s+(\S+)")
MEMINFO_KEYS = ("MemTotal", "MemFree", "MemAvailable")
VMSTAT_KEYS = ("pswpin", "pswpout")
CGROUP_STAT_KEYS = ("anon", "file", "pgmajfault")
# the fields of the old DCGM runs: clocks, clock event reasons, temperature, power, utilisation
DCGM_FIELDS = "100,101,112,150,155,203,204,252"
OUTPUT = {"metrics": "metrics/metrics.csv", "host": "system/host.csv",
          "dcgm": "system/dcgm.csv", "nvlink": "system/nvlink.csv"}
ALL_LINKS = 0xFFFFFFFF


class SourceEnded(RuntimeError):
    """A source stopped and future ticks cannot produce samples."""


def metrics_source(base_url: str) -> Source:
    def read() -> list[Row]:
        wall_ts = time.time()
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/metrics", timeout=5) as response:
            text = response.read().decode(errors="replace")
        rows: list[Row] = []
        for line in text.splitlines():
            sample = None if line.startswith("#") else SAMPLE_LINE.match(line)
            if sample and not sample[1].endswith("_created"):
                rows.append((wall_ts, sample[1], sample[2] or "", sample[3]))
        return rows

    return read


def read_pairs(path: Path) -> dict[str, str]:
    """A file of 'key value' lines, as cgroup's memory.stat and cpu.stat and /proc/vmstat."""
    return dict(line.split(None, 1) for line in path.read_text().splitlines() if " " in line)


def own_cgroup() -> Path:
    for line in (PROC / "self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            return CGROUP_ROOT / line[3:].lstrip("/")
    sys.exit("no cgroup v2 entry in /proc/self/cgroup")


def cgroup_values(cgroup: Path) -> dict[str, str]:
    """The cgroup's memory and CPU files; a controller the cgroup lacks is left out."""
    values: dict[str, str] = {}
    for name in ("memory.current", "memory.max"):
        if (cgroup / name).is_file():
            values[name] = (cgroup / name).read_text().strip()
    if (cgroup / "cpu.max").is_file():
        quota, period = (cgroup / "cpu.max").read_text().split()
        values.update({"cpu.max.quota": quota, "cpu.max.period": period})
    if (cgroup / "memory.stat").is_file():
        memory = read_pairs(cgroup / "memory.stat")
        values.update({f"memory.stat.{key}": memory[key] for key in CGROUP_STAT_KEYS})
    if (cgroup / "cpu.stat").is_file():
        cpu = read_pairs(cgroup / "cpu.stat")
        values.update({f"cpu.stat.{key}": value for key, value in cpu.items()})
    return values


def machine_values() -> dict[str, str]:
    meminfo = {line.split(":")[0]: line.split()[1]
               for line in (PROC / "meminfo").read_text().splitlines()}
    vmstat = read_pairs(PROC / "vmstat")
    values = {f"meminfo.{key}_kB": meminfo[key] for key in MEMINFO_KEYS}
    values.update({f"vmstat.{key}": vmstat[key] for key in VMSTAT_KEYS})
    values["clk_tck"] = str(os.sysconf("SC_CLK_TCK"))
    return values


def stat_fields(text: str) -> tuple[str, int, str, str]:
    """(comm, ppid, utime ticks, stime ticks) of one proc_pid_stat(5) line."""
    after = text[text.rindex(")") + 2:].split()
    return text[text.index("(") + 1:text.rindex(")")], int(after[1]), after[11], after[12]


def read_processes() -> dict[int, tuple[str, int, str, str]]:
    """pid -> stat_fields of every process."""
    table: dict[int, tuple[str, int, str, str]] = {}
    for entry in PROC.iterdir():
        try:
            table[int(entry.name)] = stat_fields((entry / "stat").read_text())
        except (OSError, ValueError):  # not a pid, or the process ended meanwhile
            continue
    return table


def main_thread_ticks(pid: int) -> tuple[str, str] | None:
    """utime and stime of the main thread (tid == pid); a process total hides one busy thread."""
    try:
        _, _, utime, stime = stat_fields((PROC / f"{pid}/task/{pid}/stat").read_text())
    except OSError:
        return None
    return utime, stime


def tree_pids(root: int, children: dict[int, list[int]]) -> list[int]:
    found: list[int] = []
    todo = [root]
    while todo:
        pid = todo.pop()
        found.append(pid)
        todo.extend(children.get(pid, []))
    return found


def process_rows(wall_ts: float, pid_files: dict[str, Path]) -> list[Row]:
    if not pid_files:
        return []

    table = read_processes()
    children: dict[int, list[int]] = {}
    for pid, (_, parent_pid, _, _) in table.items():
        children.setdefault(parent_pid, []).append(pid)

    rows: list[Row] = []
    for label, pid_file in pid_files.items():
        try:
            root = int(pid_file.read_text())
        except (OSError, ValueError):  # the process is not started yet
            continue
        if root not in table:
            continue
        for pid in tree_pids(root, children):
            comm, _, utime, stime = table[pid]
            labels = f'label="{label}",pid="{pid}",comm="{comm}"'
            rows.append((wall_ts, "process.utime_ticks", labels, utime))
            rows.append((wall_ts, "process.stime_ticks", labels, stime))
            main = main_thread_ticks(pid)
            if main:
                rows.append((wall_ts, "main_thread.utime_ticks", labels, main[0]))
                rows.append((wall_ts, "main_thread.stime_ticks", labels, main[1]))
    return rows


def host_source(pid_files: dict[str, Path]) -> Source:
    cgroup = own_cgroup()

    def read() -> list[Row]:
        wall_ts = time.time()
        values = {**cgroup_values(cgroup), **machine_values()}
        return [(wall_ts, key, "", value) for key, value in values.items()] + \
            process_rows(wall_ts, pid_files)

    return read


def dcgm_source(fields: str) -> Source:
    """dcgmi dmon runs for the whole sampling on a pty: dcgmi may block-buffer into a pipe."""
    master, slave = pty.openpty()
    try:
        dmon = subprocess.Popen(
            ["dcgmi", "dmon", "-e", fields], stdin=subprocess.DEVNULL, stdout=slave,
        )
    except OSError as error:
        os.close(master)
        sys.exit(f"cannot start dcgmi: {error}; install it with serving/install.sh --dcgm")
    finally:
        os.close(slave)

    def stop_dmon() -> None:
        dmon.terminate()
        try:
            dmon.wait(timeout=2)
        except subprocess.TimeoutExpired:
            dmon.kill()
            dmon.wait()

    atexit.register(stop_dmon)
    pending: list[Row] = []
    lock = threading.Lock()
    finished = threading.Event()

    def collect() -> None:
        field_ids: list[str] = []
        try:
            with os.fdopen(master, errors="replace") as lines:
                for line in lines:
                    tokens = line.split()
                    if tokens[:1] == ["#Entity"]:
                        field_ids = tokens[1:]
                    elif len(tokens) >= 2 and tokens[0] == "GPU":
                        rows = [(time.time(), f"dcgm_field_{field}", f'gpu="{tokens[1]}"', value)
                                for field, value in zip(field_ids, tokens[2:])
                                if re.fullmatch(r"-?[\d.]+", value)]
                        with lock:
                            pending.extend(rows)
        except OSError:  # The pty can raise EIO when dcgmi closes its output.
            pass
        finally:
            finished.set()

    threading.Thread(target=collect, daemon=True).start()

    def read() -> list[Row]:
        with lock:
            if not pending and finished.is_set():
                status = dmon.poll()
                if status is None:
                    raise SourceEnded("dcgmi dmon closed its output")
                raise SourceEnded(f"dcgmi dmon stopped with exit code {status}")
            rows = pending.copy()
            pending.clear()
        return rows

    return read


def nvlink_source() -> Source:
    import pynvml

    pynvml.nvmlInit()
    atexit.register(pynvml.nvmlShutdown)
    devices = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
    throughput = {"nvlink_throughput_data_tx": pynvml.NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_TX,
                  "nvlink_throughput_data_rx": pynvml.NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX,
                  "nvlink_throughput_raw_tx": pynvml.NVML_FI_DEV_NVLINK_THROUGHPUT_RAW_TX,
                  "nvlink_throughput_raw_rx": pynvml.NVML_FI_DEV_NVLINK_THROUGHPUT_RAW_RX}
    errors = {"nvlink_crc_flit_errors": pynvml.NVML_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_TOTAL,
              "nvlink_crc_data_errors": pynvml.NVML_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_TOTAL,
              "nvlink_replay_errors": pynvml.NVML_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_TOTAL,
              "nvlink_recovery_errors": pynvml.NVML_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_TOTAL,
              "nvlink_ecc_data_errors": pynvml.NVML_FI_DEV_NVLINK_ECC_DATA_ERROR_COUNT_TOTAL,
              "pcie_replay_count": pynvml.NVML_FI_DEV_PCIE_REPLAY_COUNTER,
              "pcie_replay_rollover_count": pynvml.NVML_FI_DEV_PCIE_REPLAY_ROLLOVER_COUNTER}
    names = [*throughput, *errors]
    requests: list[int | tuple[int, int]] = [(field, ALL_LINKS) for field in throughput.values()]
    requests += errors.values()
    value_member = ("dVal", "uiVal", "ulVal", "ullVal", "sllVal", "siVal", "usVal")

    def read() -> list[Row]:
        wall_ts = time.time()
        rows: list[Row] = []
        for gpu, device in enumerate(devices):
            for name, item in zip(names, pynvml.nvmlDeviceGetFieldValues(device, requests)):
                if item.nvmlReturn == 0:
                    value = getattr(item.value, value_member[item.valueType])
                    rows.append((wall_ts, name, f'gpu="{gpu}"', str(value)))
        return rows

    return read


def run_loop(read: Source, out: Path, interval_s: float) -> None:
    stop = threading.Event()

    def request_stop(*_: object) -> None:
        stop.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    with out.open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["wall_ts", "metric", "labels", "value"])
        next_tick = time.monotonic()
        while not stop.is_set():
            try:
                rows = read()
            except SourceEnded as error:
                if stop.is_set():
                    break
                sys.exit(str(error))
            except Exception as error:  # A failed tick leaves a gap.
                print(f"tick failed: {type(error).__name__}: {error}", file=sys.stderr)
            else:
                writer.writerows((f"{ts:.6f}", metric, labels, value)
                                 for ts, metric, labels, value in rows)
            handle.flush()
            next_tick += interval_s
            stop.wait(max(0.0, next_tick - time.monotonic()))


def parse_pid_files(items: list[str]) -> dict[str, Path]:
    label_and_path = [item.partition("=") for item in items]
    return {label: Path(path) for label, _, path in label_and_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample one source into a long CSV.")
    parser.add_argument("--source", required=True, choices=list(OUTPUT))
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--interval-s", type=float, default=1.0)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="metrics: the server")
    parser.add_argument("--pid-file", action="append", default=[], metavar="LABEL=PATH",
                        help="host: file with the pid of a process to follow, with its children")
    parser.add_argument("--dcgm-fields", default=DCGM_FIELDS, help="dcgm: field ids, comma list")
    args = parser.parse_args()

    out: Path = args.run_dir / OUTPUT[args.source]
    if out.exists():
        sys.exit(f"{out} already exists; choose another --run-dir")
    out.parent.mkdir(parents=True, exist_ok=True)
    source = {"metrics": lambda: metrics_source(args.base_url),
              "host": lambda: host_source(parse_pid_files(args.pid_file)),
              "dcgm": lambda: dcgm_source(args.dcgm_fields),
              "nvlink": nvlink_source}[args.source]()
    run_loop(source, out, args.interval_s)


if __name__ == "__main__":
    main()
