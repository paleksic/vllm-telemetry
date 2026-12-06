"""Count the CPU cores each process and thread of the server and the client used, per phase.

system/host.csv holds utime and stime ticks per process (process.*_ticks) and per thread
(thread.*_ticks), labelled server or client, with pid, tid and comm; a sampler may write a
row only when the value changes. Per phase of metrics/phases.csv, the value at an edge is
the last sample at or before it; a process or thread first seen inside the phase counts from
its first sample. cores = change of utime + stime / clk_tck / phase duration. Rows:
  pid "all"      the processes of a label (server, client) summed
  tid empty      one process
  tid set        one thread
A process or thread that used no CPU time in the phase has no row: with rows only on change,
an idle one and one that already ended look the same (a server may leave thousands of ended
compiler processes behind).
role is the process's name from the "(<role> pid=<pid>)" prefix of logs/server.log; "?" when
no line names the pid (the client, and a process that never logged). No verdict.

Usage: python3 bench/analyze/cpu.py --run-dir DIR [--out FILE]
"""

import re
from pathlib import Path

from runfiles import (Phase, Samples, arguments, find, fmt, labels, last_at, no_data,
                      open_text, read_long, read_phases, write_table)

TICKS = ("utime_ticks", "stime_ticks")
ROLE = re.compile(r"\((\w+) pid=(\d+)\)")
FIELDS = ("phase", "level", "label", "pid", "tid", "role", "comm", "cores")
Ident = tuple[str, str, str, str]  # label, pid, tid ("" for a process), comm


def wanted(metric: str) -> bool:
    return metric == "clk_tck" or (metric.startswith(("process.", "thread."))
                                   and metric.endswith(TICKS))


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


def ticks_in(samples: Samples, phase: Phase) -> float | None:
    """Ticks between the phase edges; None when the series has no sample up to the end."""
    end = last_at(samples, phase.end)
    if end is None:
        return None
    start = last_at(samples, phase.start)
    return end - (samples[0][1] if start is None else start)


def phase_rows(phase: Phase, ticks: dict[Ident, list[Samples]], clk: float,
               role: dict[str, str]) -> list[list[str]]:
    duration = phase.end - phase.start
    cores: dict[Ident, float] = {}
    for ident, series in ticks.items():
        found = [d for d in (ticks_in(s, phase) for s in series) if d is not None]
        if found and duration > 0:
            cores[ident] = sum(found) / clk / duration
    totals: dict[str, float] = {}
    for (label, _, tid, _), value in cores.items():
        if not tid:
            totals[label] = totals.get(label, 0.0) + value
    rows = [[label, "all", "", "", "", fmt(value, 6)] for label, value in sorted(totals.items())]
    ranked = sorted(cores.items(), key=lambda item: (bool(item[0][2]), -item[1]))
    rows += [[label, pid, tid, role.get(pid, "?"), comm, fmt(value, 6)]
             for (label, pid, tid, comm), value in ranked if value > 0]
    return [[phase.name, phase.level, *row] for row in rows]


def main() -> None:
    run_dir, out = arguments("CPU cores per process and thread.", "cpu.csv")
    path, phases = find(run_dir, "system/host.csv"), read_phases(run_dir)
    if path is None or not phases:
        no_data("needs system/host.csv and rows in metrics/phases.csv")
        return
    series = read_long(path, wanted)
    clk = next((s[-1][1] for (m, _), s in series.items() if m == "clk_tck"), None)
    if not clk:
        no_data(f"no clk_tck in {path.name}")
        return
    ticks: dict[Ident, list[Samples]] = {}
    for (metric, text), samples in series.items():
        if metric != "clk_tck":
            lab = labels(text)
            tid = lab.get("tid", "") if metric.startswith("thread.") else ""
            ident = (lab.get("label", ""), lab.get("pid", ""), tid, lab.get("comm", ""))
            ticks.setdefault(ident, []).append(samples)
    role = roles(run_dir)
    rows = [row for phase in phases for row in phase_rows(phase, ticks, clk, role)]
    write_table(out, [f"source: bench/analyze/cpu.py; {path.name}, metrics/phases.csv, "
                      "logs/server.log", "cores = change of utime + stime ticks between the "
                      "phase edges / clk_tck / phase duration"], FIELDS, rows)


if __name__ == "__main__":
    main()
