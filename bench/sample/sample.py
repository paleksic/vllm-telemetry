"""Sample one source of the server or the machine into a long CSV: wall_ts, metric, labels, value.

One loop, many sources. Each source is a function that returns the rows of one tick; the
loop writes them every --interval-s until SIGTERM or SIGINT, then exits 0.
  metrics  vLLM's /metrics (--base-url), every sample except the *_created series
  host     cgroup memory and CPU, /proc meminfo and vmstat, and for the processes (with their
           children) whose pid is in each --pid-file LABEL=PATH: CPU time, RSS, CPU time per
           thread; a CPU time row only when its value changed since the last one written
  nvsmi    `nvidia-smi --query-gpu` and `--query-compute-apps`, one row per GPU and field
  dcgm     `dcgmi dmon`, one row per GPU and field; at start it finds the fields that work
  nvlink   NVLink counters of every GPU and link, through NVML (pynvml)
Each source writes its own file in the run directory: metrics/metrics.csv, system/host.csv,
system/nvsmi.csv, system/dcgm.csv, system/nvlink.csv; what it learns at start goes to config/
and logs/. Every source also writes sampler.* rows: read_seconds and tick_failed per tick, and
an edge row, with an extra tick, whenever a new row appears in metrics/phases.csv.
Every file starts with the '# key: value' clock anchor lines of bench/clock.py.
Linux only; nvsmi, dcgm and nvlink need the GPU pod. Run nvlink with the venv's python.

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
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clock import Clock, add_anchor_arguments, clock_from  # noqa: E402

Row = tuple[float, str, str, str]  # wall_ts, metric, labels, value
Source = Callable[[], list[Row]]

PROC = Path("/proc")
CGROUP_ROOT = Path("/sys/fs/cgroup")
# name, labels (quoted values may hold } and "), value; a timestamp or exemplar after it is dropped
SAMPLE_LINE = re.compile(r'([^\s{]+)(?:\{((?:[^"}]|"(?:[^"\\]|\\.)*")*)\})?\s+(\S+)')
HELP_FIELD_LINE = re.compile(r'^"[\w.]+"(?: or "[\w.]+")*\s*$')
MEMINFO_KEYS = ("MemTotal", "MemFree", "MemAvailable")
VMSTAT_KEYS = ("pswpin", "pswpout")
CGROUP_STAT_KEYS = ("anon", "file", "pgmajfault")
OUTPUT = {"metrics": "metrics/metrics.csv", "host": "system/host.csv",
          "nvsmi": "system/nvsmi.csv", "dcgm": "system/dcgm.csv", "nvlink": "system/nvlink.csv"}
PHASE_POLL_S = 0.1
NVSMI_TIMEOUT_S = 10

NVSMI_FIELDS = (
    "uuid", "utilization.gpu", "utilization.memory", "memory.used", "memory.total", "power.draw",
    "power.limit", "enforced.power.limit", "power.default_limit", "power.min_limit",
    "power.max_limit", "temperature.gpu", "temperature.memory", "clocks.current.sm",
    "clocks.current.memory", "clocks.max.sm", "pstate", "clocks_event_reasons.active",
    "clocks_event_reasons.gpu_idle", "clocks_event_reasons.applications_clocks_setting",
    "clocks_event_reasons.sw_power_cap", "clocks_event_reasons.hw_slowdown",
    "clocks_event_reasons.hw_thermal_slowdown", "clocks_event_reasons.hw_power_brake_slowdown",
    "clocks_event_reasons.sw_thermal_slowdown", "clocks_event_reasons.sync_boost")

DCGM_GROUPS = {"basic": "100,101,112,150,155,203,204,252",
               "nvlink": "449,843,897,1648,409,419,429,439,64,202,230",
               "thermal": "140,153",
               "profiling": "1001,1002,1003,1004,1005,1009,1010"}
DCGM_LIMIT_FIELDS = "151,152,158"
DCGM_PROBE_S = 5
HOSTENGINE_WAIT_S = 600
CAP_SYS_ADMIN_BIT, CAP_PERFMON_BIT = 21, 38

ALL_LINKS = 0xFFFFFFFF
NVML_VALUE_MEMBER = ("dVal", "uiVal", "ulVal", "ullVal", "sllVal", "siVal", "usVal")


class SourceEnded(RuntimeError):
    """A source stopped and future ticks cannot produce samples."""


def labels(**pairs: object) -> str:
    return ",".join(f'{key}="{value}"' for key, value in pairs.items())


def command_output(*command: str, timeout_s: float = 30) -> tuple[int, str]:
    """(exit status, stdout and stderr) of a command; a command that cannot run is status 1."""
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout_s)
    except (OSError, subprocess.TimeoutExpired) as error:
        return 1, f"{type(error).__name__}: {error}"
    return done.returncode, done.stdout + done.stderr


def make_folder(run_dir: Path, name: str) -> Path:
    folder = run_dir / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


# ---- metrics -----------------------------------------------------------------------------

def metrics_source(base_url: str, clock: Clock) -> Source:
    def read() -> list[Row]:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/metrics", timeout=5) as response:
            text = response.read().decode(errors="replace")
        wall_ts = clock.now()  # the values are as of the answer, not of the request
        rows: list[Row] = []
        for line in text.splitlines():
            sample = None if line.startswith("#") else SAMPLE_LINE.match(line)
            if sample and not sample[1].endswith("_created"):
                rows.append((wall_ts, sample[1], sample[2] or "", sample[3]))
        return rows

    return read


# ---- host --------------------------------------------------------------------------------

def read_pairs(path: Path) -> dict[str, str]:
    """A file of 'key value' lines, as cgroup's memory.stat and cpu.stat and /proc/vmstat."""
    return dict(line.split(None, 1) for line in path.read_text().splitlines() if " " in line)


def own_cgroup() -> Path:
    """This process's cgroup v2 directory, or the root when /proc/self/cgroup names none."""
    for line in (PROC / "self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            cgroup = CGROUP_ROOT / line[3:].lstrip("/")
            if cgroup.is_dir():
                return cgroup
    return CGROUP_ROOT


def cgroup_values(cgroup: Path) -> dict[str, str]:
    """The cgroup's memory and CPU files; a controller the cgroup lacks is left out."""
    values = {"cgroup.path": str(cgroup)}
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
    values = {f"meminfo.{key}_kB": meminfo[key] for key in MEMINFO_KEYS if key in meminfo}
    values.update({f"vmstat.{key}": vmstat[key] for key in VMSTAT_KEYS if key in vmstat})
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


def tree_pids(root: int, children: dict[int, list[int]]) -> list[int]:
    found: list[int] = []
    todo = [root]
    while todo:
        pid = todo.pop()
        found.append(pid)
        todo.extend(children.get(pid, []))
    return found


def rss_kib(pid: int) -> str | None:
    try:
        status = (PROC / f"{pid}/status").read_text()
    except OSError:
        return None
    found = re.search(r"^VmRSS:\s+(\d+) kB", status, re.M)
    return found[1] if found else None


def proc_text(path: str) -> str:
    """A small /proc file in one read; a third of the time of Path.read_text."""
    handle = os.open(path, os.O_RDONLY)
    try:
        return os.read(handle, 4096).decode()
    finally:
        os.close(handle)


def thread_rows(wall_ts: float, label: str, pid: int) -> list[Row]:
    """CPU ticks of every thread of a process; the main thread is the one with tid == pid.
    A vLLM server has thousands of threads, so this is the costly part of a host tick."""
    rows: list[Row] = []
    tasks = f"{PROC}/{pid}/task"
    try:
        tids = os.listdir(tasks)
    except OSError:  # the process ended meanwhile
        return rows
    for tid in tids:
        try:
            comm, _, utime, stime = stat_fields(proc_text(f"{tasks}/{tid}/stat"))
        except OSError:  # the thread ended meanwhile
            continue
        thread = labels(label=label, pid=pid, tid=tid, comm=comm)
        rows.append((wall_ts, "thread.utime_ticks", thread, utime))
        rows.append((wall_ts, "thread.stime_ticks", thread, stime))
    return rows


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
            process = labels(label=label, pid=pid, comm=comm)
            rows.append((wall_ts, "process.utime_ticks", process, utime))
            rows.append((wall_ts, "process.stime_ticks", process, stime))
            rss = rss_kib(pid)
            if rss is not None:
                rows.append((wall_ts, "process.rss_kib", process, rss))
            rows.extend(thread_rows(wall_ts, label, pid))
    return rows


def changed_only(rows: list[Row], last: dict[tuple[str, str], str]) -> list[Row]:
    """The rows whose value differs from the last one written for the same metric and labels;
    `last` keeps those values from tick to tick."""
    kept: list[Row] = []
    for row in rows:
        key = (row[1], row[2])
        if last.get(key) != row[3]:
            last[key] = row[3]
            kept.append(row)
    return kept


def host_source(pid_files: dict[str, Path], clock: Clock) -> Source:
    cgroup = own_cgroup()
    last_ticks: dict[tuple[str, str], str] = {}

    def read() -> list[Row]:
        wall_ts = clock.now()
        values = {**cgroup_values(cgroup), **machine_values()}
        processes = process_rows(wall_ts, pid_files)
        # thousands of idle threads would repeat the same ticks every second
        ticks = changed_only([r for r in processes if r[1].endswith("_ticks")], last_ticks)
        return [(wall_ts, key, "", value) for key, value in values.items()] + \
            [r for r in processes if not r[1].endswith("_ticks")] + ticks

    return read


# ---- nvsmi -------------------------------------------------------------------------------

def csv_lines(*command: str) -> list[list[str]]:
    output = subprocess.run(command, capture_output=True, text=True, check=True,
                            timeout=NVSMI_TIMEOUT_S).stdout
    return [values for values in csv.reader(output.splitlines(), skipinitialspace=True) if values]


def help_fields(help_text: str) -> set[str]:
    """The field names (and their aliases) that `nvidia-smi --help-query-gpu` lists."""
    lines = [line for line in help_text.splitlines() if HELP_FIELD_LINE.match(line)]
    return set(re.findall(r'"([\w.]+)"', "\n".join(lines)))


def nvsmi_source(run_dir: Path, clock: Clock) -> Source:
    status, help_text = command_output("nvidia-smi", "--help-query-gpu")
    if status != 0:
        sys.exit(f"nvidia-smi --help-query-gpu failed: {help_text}")
    config = make_folder(run_dir, "config")
    (config / "nvidia_smi_help_query_gpu.txt").write_text(help_text)
    listed = help_fields(help_text)
    used = [field for field in NVSMI_FIELDS if field in listed]
    skipped = [field for field in NVSMI_FIELDS if field not in listed]
    (config / "nvsmi_fields.txt").write_text(
        f"used={','.join(used)}\nskipped={','.join(skipped)}\n")
    gpu_query = ("nvidia-smi", f"--query-gpu=index,{','.join(used)}",
                 "--format=csv,noheader,nounits")
    apps_query = ("nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
                  "--format=csv,noheader,nounits")

    def read() -> list[Row]:
        wall_ts = clock.now()
        rows: list[Row] = []
        for index, *values in csv_lines(*gpu_query):
            rows += [(wall_ts, field, labels(gpu=index), value)
                     for field, value in zip(used, values)]
        for pid, gpu_uuid, used_memory in csv_lines(*apps_query):
            rows.append((wall_ts, "compute_app.used_memory",
                         labels(pid=pid, gpu_uuid=gpu_uuid), used_memory))
        return rows

    return read


# ---- dcgm --------------------------------------------------------------------------------

def dcgm_discovery(run_dir: Path) -> None:
    """Make sure the DCGM host engine answers, and save what `dcgmi discovery -l` says."""
    status, text = command_output("dcgmi", "discovery", "-l")
    if status != 0:
        with (make_folder(run_dir, "logs") / "nv_hostengine.log").open("ab") as log:
            try:
                subprocess.Popen(["nv-hostengine"], stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)  # it stays running after the sampler
            except OSError as error:
                sys.exit(f"cannot start nv-hostengine: {error}; "
                         "install it with serving/install.sh --dcgm")
        deadline = time.monotonic() + HOSTENGINE_WAIT_S
        while status != 0 and time.monotonic() < deadline:
            time.sleep(5)
            status, text = command_output("dcgmi", "discovery", "-l")
    if status != 0:
        sys.exit(f"dcgmi discovery -l does not answer; see logs/nv_hostengine.log: {text}")
    (make_folder(run_dir, "config") / "dcgm_discovery_check.txt").write_text(text)


def dmon_rows(fields: str, raw_output: Path) -> dict[str, list[list[str]]]:
    """Run `dcgmi dmon` for DCGM_PROBE_S seconds; the raw output is kept, rows are per GPU."""
    with raw_output.open("wb") as raw:
        try:
            dmon = subprocess.Popen(["dcgmi", "dmon", "-e", fields], stdout=raw,
                                    stderr=subprocess.STDOUT)
        except OSError:
            return {}
        try:
            dmon.wait(timeout=DCGM_PROBE_S)
        except subprocess.TimeoutExpired:  # a probe ends this way; SIGTERM lets dcgmi flush
            dmon.terminate()
            dmon.wait()
    rows: dict[str, list[list[str]]] = {}
    for line in raw_output.read_text(errors="replace").splitlines():
        tokens = line.split()
        if len(tokens) == len(fields.split(",")) + 2 and tokens[0] == "GPU":
            rows.setdefault(tokens[1], []).append(tokens[2:])
    return rows


def has_value(value: str) -> bool:
    return value not in ("N/A", "n/a", "NA") and not value.startswith("BLANK")


def probe_group(name: str, fields: str, logs: Path) -> tuple[list[str], dict[str, dict[str, str]]]:
    """The fields of a group that give a value, and the first row per GPU as field -> value.

    A group that gives no row at all is tried again one field at a time.
    """
    rows = dmon_rows(fields, logs / f"dmon_{name}.txt")
    tries = {field: dmon_rows(field, logs / f"dmon_{name}_{field}.txt")
             for field in fields.split(",")} if not rows else {fields: rows}
    working: list[str] = []
    first: dict[str, dict[str, str]] = {}
    for tried, by_gpu in tries.items():
        names = tried.split(",")
        for gpu, gpu_rows in by_gpu.items():
            first.setdefault(gpu, {}).update(zip(names, gpu_rows[0]))
        working += [field for position, field in enumerate(names)
                    if any(has_value(row[position]) for gpu_rows in by_gpu.values()
                           for row in gpu_rows)]
    return working, first


def capabilities() -> tuple[str, bool]:
    """CapEff of this process, and whether it holds CAP_SYS_ADMIN or CAP_PERFMON."""
    found = re.search(r"^CapEff:\s+([0-9a-fA-F]+)", (PROC / "self/status").read_text(), re.M)
    cap_eff = found[1] if found else "0"
    bits = int(cap_eff, 16)
    return cap_eff, bool((bits >> CAP_SYS_ADMIN_BIT) & 1 or (bits >> CAP_PERFMON_BIT) & 1)


def probe_dcgm_fields(run_dir: Path) -> str:
    """The DCGM fields to sample: the working ones of every group, profiling only with the
    capability for it. The result goes to config/dcgm_fields.txt, the raw tries to logs/."""
    logs, config = make_folder(run_dir, "logs"), make_folder(run_dir, "config")
    working = {name: probe_group(name, fields, logs)[0] for name, fields in DCGM_GROUPS.items()}
    cap_eff, can_profile = capabilities()
    _, limits = probe_group("limits", DCGM_LIMIT_FIELDS, logs)
    (config / "dcgm_thermal_limits.txt").write_text("".join(
        f"gpu={gpu} " + " ".join(f"{field}={value}" for field, value in values.items()) + "\n"
        for gpu, values in limits.items()))
    used = [field for name, fields in working.items()
            if name != "profiling" or can_profile for field in fields]
    if not used:
        sys.exit("no DCGM field gives a value; see the dmon_*.txt files in logs/")
    (config / "dcgm_fields.txt").write_text(
        "".join(f"{name}={','.join(fields)}\n" for name, fields in working.items())
        + f"cap_eff={cap_eff}\nprofiling_used={'yes' if can_profile else 'no'}\n"
        + f"fields={','.join(used)}\n")
    return ",".join(used)


def dcgm_source(run_dir: Path, fields: str | None, clock: Clock) -> Source:
    """dcgmi dmon runs for the whole sampling on a pty: dcgmi may block-buffer into a pipe."""
    dcgm_discovery(run_dir)
    sampled = fields or probe_dcgm_fields(run_dir)
    master, slave = pty.openpty()
    try:
        dmon = subprocess.Popen(
            ["dcgmi", "dmon", "-e", sampled], stdin=subprocess.DEVNULL, stdout=slave,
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

    field_ids = sampled.split(",")

    def collect() -> None:
        try:
            with os.fdopen(master, errors="replace") as lines:
                for line in lines:
                    tokens = line.split()
                    if tokens[:1] == ["GPU"] and len(tokens) == len(field_ids) + 2:
                        rows = [(clock.now(), f"dcgm_field_{field}", labels(gpu=tokens[1]), value)
                                for field, value in zip(field_ids, tokens[2:])]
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


# ---- nvlink ------------------------------------------------------------------------------

def nvlink_source(clock: Clock) -> Source:
    import pynvml

    pynvml.nvmlInit()
    atexit.register(pynvml.nvmlShutdown)
    throughput = {"nvlink_throughput_data_tx": pynvml.NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_TX,
                  "nvlink_throughput_data_rx": pynvml.NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX,
                  "nvlink_throughput_raw_tx": pynvml.NVML_FI_DEV_NVLINK_THROUGHPUT_RAW_TX,
                  "nvlink_throughput_raw_rx": pynvml.NVML_FI_DEV_NVLINK_THROUGHPUT_RAW_RX}
    per_link = {**throughput,
                "nvlink_crc_flit_errors": pynvml.NVML_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_TOTAL,
                "nvlink_crc_data_errors": pynvml.NVML_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_TOTAL,
                "nvlink_replay_errors": pynvml.NVML_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_TOTAL,
                "nvlink_recovery_errors": pynvml.NVML_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_TOTAL,
                "nvlink_ecc_data_errors": pynvml.NVML_FI_DEV_NVLINK_ECC_DATA_ERROR_COUNT_TOTAL}
    per_gpu = {"pcie_replay_count": pynvml.NVML_FI_DEV_PCIE_REPLAY_COUNTER,
               "pcie_replay_rollover_count": pynvml.NVML_FI_DEV_PCIE_REPLAY_ROLLOVER_COUNTER}

    def read_fields(wall_ts: float, device: pynvml.c_nvmlDevice_t, names: Sequence[str],
                    requests: Sequence[int | tuple[int, int]],
                    base: Mapping[str, object]) -> list[Row]:
        """One row per field; a read NVML refuses is a row with no value and its return code."""
        try:
            items = pynvml.nvmlDeviceGetFieldValues(device, requests)
        except pynvml.NVMLError as error:
            return [(wall_ts, name, labels(**base, nvml_return=error.value), "") for name in names]
        rows: list[Row] = []
        for name, item in zip(names, items):
            if item.nvmlReturn == 0:
                value = str(getattr(item.value, NVML_VALUE_MEMBER[item.valueType]))
                rows.append((wall_ts, name, labels(**base), value))
            else:
                rows.append((wall_ts, name, labels(**base, nvml_return=item.nvmlReturn), ""))
        return rows

    def read_state(wall_ts: float, device: pynvml.c_nvmlDevice_t, gpu: int, link: int) -> Row:
        base = {"gpu": gpu, "link": link}
        try:
            return (wall_ts, "nvlink.state", labels(**base),
                    str(pynvml.nvmlDeviceGetNvLinkState(device, link)))
        except pynvml.NVMLError as error:
            return (wall_ts, "nvlink.state", labels(**base, nvml_return=error.value), "")

    devices = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
    start_rows: list[Row] = []
    link_counts: list[int] = []
    for gpu, device in enumerate(devices):
        base = {"gpu": gpu, "uuid": pynvml.nvmlDeviceGetUUID(device)}
        (count_row,) = read_fields(clock.now(), device, ["nvlink.link_count"],
                                   [pynvml.NVML_FI_DEV_NVLINK_LINK_COUNT], base)
        start_rows.append(count_row)
        link_counts.append(int(count_row[3] or 0))

    def read() -> list[Row]:
        wall_ts = clock.now()
        rows = start_rows.copy()
        start_rows.clear()
        for gpu, device in enumerate(devices):
            for link in range(link_counts[gpu]):
                rows.append(read_state(wall_ts, device, gpu, link))
                rows += read_fields(wall_ts, device, list(per_link),
                                    [(field, link) for field in per_link.values()],
                                    {"gpu": gpu, "link": link})
            rows += read_fields(wall_ts, device, list(throughput),
                                [(field, ALL_LINKS) for field in throughput.values()],
                                {"gpu": gpu, "link": "all"})
            # PCIe replays belong to the device, not to an NVLink
            rows += read_fields(wall_ts, device, list(per_gpu), list(per_gpu.values()),
                                {"gpu": gpu})
        return rows

    return read


# ---- the loop ----------------------------------------------------------------------------

def read_phase_rows(path: Path) -> list[dict[str, str]]:
    """The finished rows of phases.csv; empty while the file does not exist."""
    try:
        text = path.read_text()
    except OSError:
        return []
    lines = [line for line in text.splitlines(keepends=True)
             if line.endswith("\n") and not line.startswith("#")]
    return list(csv.DictReader(lines))


def tick(read: Source, clock: Clock) -> list[list[str]]:
    """The CSV rows of one read, with the time it took; a failed read is a row too."""
    wall_ts = f"{clock.now():.6f}"
    started = time.monotonic()
    try:
        rows = [[f"{ts:.6f}", metric, row_labels, value]
                for ts, metric, row_labels, value in read()]
    except SourceEnded:
        raise
    except Exception as error:  # a failed tick leaves a gap
        rows = [[wall_ts, "sampler.tick_failed", "", f"{type(error).__name__}: {error}"]]
    rows.append([wall_ts, "sampler.read_seconds", "", f"{time.monotonic() - started:.6f}"])
    return rows


def edge_row(clock: Clock, phase: str, level: str | None,
             seconds_after_end: float | None) -> list[str]:
    """Where the sampler saw a phase end; the start edge has no level and no end."""
    row_labels = labels(phase=phase) if level is None else labels(phase=phase, level=level)
    value = "" if seconds_after_end is None else f"{seconds_after_end:.3f}"
    return [f"{clock.now():.6f}", "sampler.edge", row_labels, value]


def run_loop(read: Source, clock: Clock, out: Path, interval_s: float, phases: Path) -> None:
    stop = threading.Event()

    def request_stop(*_: object) -> None:
        stop.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    with out.open("x", newline="") as handle:
        for key, value in clock.header().items():
            handle.write(f"# {key}: {value}\n")
        writer = csv.writer(handle)
        writer.writerow(["wall_ts", "metric", "labels", "value"])
        writer.writerow(edge_row(clock, "start", None, None))

        def write_edges(seen: int) -> int:
            """An extra tick and an edge row for every phase that ended since the last look."""
            for row in read_phase_rows(phases)[seen:]:
                seen += 1
                late_s = clock.now() - float(row["wall_end_unix"])
                writer.writerows(tick(read, clock))
                writer.writerow(edge_row(clock, row["phase"], row["level"], late_s))
            handle.flush()
            return seen

        seen = 0
        next_tick = time.monotonic()
        try:
            while not stop.is_set():
                writer.writerows(tick(read, clock))
                seen = write_edges(seen)  # also when the tick ran late and no wait follows
                next_tick += interval_s
                while not stop.is_set() and time.monotonic() < next_tick:
                    stop.wait(min(PHASE_POLL_S, max(0.0, next_tick - time.monotonic())))
                    seen = write_edges(seen)
            write_edges(seen)  # phases that ended after the last look
        except SourceEnded as error:
            if not stop.is_set():
                sys.exit(str(error))


def parse_pid_files(items: list[str]) -> dict[str, Path]:
    label_and_path = [item.partition("=") for item in items]
    return {label: Path(path) for label, _, path in label_and_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample one source into a long CSV.",
                                     allow_abbrev=False)
    parser.add_argument("--source", required=True, choices=list(OUTPUT))
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--interval-s", type=float, default=1.0)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="metrics: the server")
    parser.add_argument("--pid-file", action="append", default=[], metavar="LABEL=PATH",
                        help="host: file with the pid of a process to follow, with its children")
    parser.add_argument("--dcgm-fields", default=None,
                        help="dcgm: field ids, comma list; replaces the probe of the fields")
    add_anchor_arguments(parser)
    args = parser.parse_args()
    clock = clock_from(args)

    run_dir: Path = args.run_dir
    out = run_dir / OUTPUT[args.source]
    if out.exists():
        sys.exit(f"{out} already exists; choose another --run-dir")
    out.parent.mkdir(parents=True, exist_ok=True)
    source = {"metrics": lambda: metrics_source(args.base_url, clock),
              "host": lambda: host_source(parse_pid_files(args.pid_file), clock),
              "nvsmi": lambda: nvsmi_source(run_dir, clock),
              "dcgm": lambda: dcgm_source(run_dir, args.dcgm_fields, clock),
              "nvlink": lambda: nvlink_source(clock)}[args.source]()
    run_loop(source, clock, out, args.interval_s, run_dir / "metrics/phases.csv")


if __name__ == "__main__":
    main()
