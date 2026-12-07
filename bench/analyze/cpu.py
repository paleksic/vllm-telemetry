"""Count the CPU cores each process and thread of the server and the client used, per phase.

system/host.csv holds utime and stime ticks per process (process.*_ticks) and per thread
(thread.*_ticks), labelled server or client, with pid, tid and comm; it writes a row only when
the value changes, and a sampler.read_seconds row every tick. Per phase, the window is
runfiles.counter_windows over host.csv's edge ticks; t0 and t1 are the last ticks at or before
its bounds; a value at a tick is the last sample up to the end of that tick's read.
cores = (ticks at t1 - ticks at t0) / clk_tck / (t1 - t0), t0 and t1 the ticks' starts. A
process or thread with no sample up to tick t0 was born after it and counts from 0;
first_sample_s is then its first sample minus t0. Rows:
  pid "all"      the processes of a label (server, client) summed
  tid empty      one process
  tid set        one thread
A process or thread is keyed by label, pid and tid; comm is the one of its last sample in the
window. One that used no CPU time in the window has no row: with rows only on change, an idle
one and one that already ended look the same.
role is the process's name from the "(<role> pid=<pid>)" prefix of logs/server.log; "?" when
no line names the pid (the client, and a process that never logged). No verdict.

Usage: python3 bench/analyze/cpu.py --run-dir DIR [--out FILE]
"""

import bisect
import math
import re
from dataclasses import dataclass
from pathlib import Path

from runfiles import (EDGE, Phase, Samples, arguments, counter_windows, find, fmt, labels,
                      last_at, no_data, open_text, phase_edges, read_long, read_phases,
                      write_table)

TICKS = ("utime_ticks", "stime_ticks")
TICK = "sampler.read_seconds"
ROLE = re.compile(r"\((\w+) pid=(\d+)\)")
FIELDS = ("phase", "level", "label", "pid", "tid", "role", "comm", "cores", "first_sample_s")
Ident = tuple[str, str, str]  # label, pid, tid ("" for a process)
Tick = tuple[float, float]  # start, end of its read


@dataclass
class Task:
    """One process or thread: its utime and stime series, merged over the comm labels it had,
    and when it was seen under which comm."""
    ticks: dict[str, Samples]
    comms: list[tuple[float, str]]


@dataclass(frozen=True)
class Usage:
    cores: float
    comm: str
    first_sample_s: float | None


def wanted(metric: str) -> bool:
    return metric in ("clk_tck", TICK, EDGE) or (
        metric.startswith(("process.", "thread.")) and metric.endswith(TICKS))


def roles(run_dir: Path) -> dict[str, str]:
    path = find(run_dir, "logs/server.log")
    if path is None:
        return {}
    found: dict[str, str] = {}
    with open_text(path) as handle:
        for line in handle:
            match = ROLE.match(line)
            if match:
                found.setdefault(match[2], match[1])
    return found


def usage(task: Task, first: Tick, last: Tick, clk: float) -> Usage | None:
    """The task's cores between two ticks; None when it has no sample up to the last."""
    ticks, born, seen = 0.0, None, False
    for samples in task.ticks.values():
        end = last_at(samples, last[1])
        if end is None:
            continue
        seen = True
        start = last_at(samples, first[1])
        ticks += end - (start or 0.0)
        if start is None:
            at = samples[0][0] - first[0]
            born = at if born is None else min(born, at)
    if not seen:
        return None
    comm = [name for t, name in task.comms if t <= last[1]][-1]
    return Usage(ticks / clk / (last[0] - first[0]), comm, born)


def phase_rows(window: Phase, ticks: Samples, tasks: dict[Ident, Task], clk: float,
               role: dict[str, str]) -> list[list[str]]:
    first, last = last_tick(ticks, window.start), last_tick(ticks, window.end)
    if first is None or last is None or last[0] <= first[0]:
        return []
    found = {ident: u for ident, task in tasks.items()
             if (u := usage(task, first, last, clk)) is not None and u.cores > 0}
    totals: dict[str, float] = {}
    for (label, _, tid), u in found.items():
        if not tid:
            totals[label] = totals.get(label, 0.0) + u.cores
    rows = [[label, "all", "", "", "", fmt(value, 6), ""]
            for label, value in sorted(totals.items())]
    ranked = sorted(found.items(), key=lambda item: (bool(item[0][2]), -item[1].cores))
    rows += [[label, pid, tid, role.get(pid, "?"), u.comm, fmt(u.cores, 6),
              fmt(u.first_sample_s, 3)] for (label, pid, tid), u in ranked]
    return [[window.name, window.level, *row] for row in rows]


def last_tick(ticks: Samples, t: float) -> Tick | None:
    """The last tick that started at or before t: its start and the end of its read (a row of
    the tick carries the time it was read, a little after the start)."""
    index = bisect.bisect_right(ticks, (t, math.inf)) - 1
    return (ticks[index][0], ticks[index][0] + ticks[index][1]) if index >= 0 else None


def read_tasks(series: dict[tuple[str, str], Samples]) -> dict[Ident, Task]:
    tasks: dict[Ident, Task] = {}
    for (metric, text), samples in series.items():
        if metric.endswith(TICKS):
            lab = labels(text)
            tid = lab.get("tid", "") if metric.startswith("thread.") else ""
            ident = (lab.get("label", ""), lab.get("pid", ""), tid)
            task = tasks.setdefault(ident, Task({}, []))
            kind = metric.rsplit(".", 1)[1]
            task.ticks[kind] = sorted(task.ticks.get(kind, []) + samples)
            task.comms += [(t, lab.get("comm", "")) for t, _ in samples]
    for task in tasks.values():
        task.comms.sort()
    return tasks


def main() -> None:
    run_dir, out = arguments("CPU cores per process and thread.", "cpu.csv")
    path, phases = find(run_dir, "system/host.csv"), read_phases(run_dir)
    if path is None or not phases:
        no_data("needs system/host.csv and rows in metrics/phases.csv")
        return
    series = read_long(path, wanted)
    clk = next((s[-1][1] for (m, _), s in series.items() if m == "clk_tck"), None)
    no_ticks: Samples = []
    ticks = next((s for (m, _), s in series.items() if m == TICK), no_ticks)
    if not clk or not ticks:
        no_data(f"no clk_tck or {TICK} rows in {path.name}")
        return
    tasks, role = read_tasks(series), roles(run_dir)
    windows = counter_windows(phases, phase_edges(series))
    rows = [row for window in windows
            for row in phase_rows(window, ticks, tasks, clk, role)]
    write_table(out, [f"source: bench/analyze/cpu.py; {path.name}, metrics/phases.csv, "
                      "logs/server.log", "cores = change of utime + stime ticks between the "
                      "ticks t0 and t1 at the window bounds / clk_tck / (t1 - t0); a task first "
                      "seen after t0 counts from 0 (first_sample_s)"], FIELDS, rows)


if __name__ == "__main__":
    main()
