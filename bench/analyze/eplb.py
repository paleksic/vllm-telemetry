"""Collect the EPLB balancedness the server logged, per phase, and count its rearrangement lines.

With --enable-eplb and log_balancedness, vLLM logs per step "avg_tokens=..., max_tokens=...,
balancedness=..." (vLLM f31448d vllm/distributed/eplb/eplb_state.py:883-901; the pod ran
f247de72, whose log names line 856). balancedness = avg_tokens / max_tokens, the tokens per EP
rank summed over the MoE layers (eplb_state.py:715-719, computed at :756-765): 1 is an even
load. Lines with avg_tokens 0 (steps without tokens) are left out. Per phase of
metrics/phases.csv: n, mean, min, max of the lines whose log time falls in it.
The log time ("MM-DD HH:MM:SS", the container's clock) is read as UTC in the year of the
phases.csv anchor; it has one-second resolution, so a line belongs to the first phase with
start - 1 s <= time <= end + 1 s, as in the analysis of 2026-12-06. How vLLM formats the time
is unverified. A line in no phase counts in phase "outside". Level "run" holds
rearrange_lines: the lines "Rearranging experts" and "Rearranged experts"
(eplb_state.py:997, :1141), so one finished rearrangement gives two. No verdict.

Usage: python3 bench/analyze/eplb.py --run-dir DIR [--out FILE]
"""

import calendar
import re
import statistics

from runfiles import (Phase, arguments, find, fmt, no_data, open_text, read_header,
                      read_phases, write_table)

LINE = re.compile(r"avg_tokens=([\d.]+), max_tokens=(\d+), balancedness=([\d.]+)")
TIME = re.compile(r"(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)")
REARRANGE = ("Rearranging experts", "Rearranged experts")
FIELDS = ("phase", "level", "stat", "value", "n")


def log_time(line: str, year: int) -> float | None:
    match = TIME.search(line)
    if match is None:
        return None
    month, day, hour, minute, second = map(int, match.groups())
    return float(calendar.timegm((year, month, day, hour, minute, second)))


def phase_of(t: float | None, phases: list[Phase]) -> tuple[str, str]:
    for phase in phases:
        if t is not None and phase.start - 1 <= t <= phase.end + 1:
            return phase.name, phase.level
    return "outside", ""


def main() -> None:
    run_dir, out = arguments("EPLB balancedness per phase.", "eplb.csv")
    log, phases_path = find(run_dir, "logs/server.log"), find(run_dir, "metrics/phases.csv")
    if log is None or phases_path is None:
        no_data("needs logs/server.log and metrics/phases.csv")
        return
    year = int(read_header(phases_path)["wall_anchor_utc"][:4])
    phases = read_phases(run_dir)
    values: dict[tuple[str, str], list[float]] = {}
    rearranges = 0
    with open_text(log) as handle:
        for line in handle:
            rearranges += any(text in line for text in REARRANGE)
            match = LINE.search(line)
            if match and float(match[1]) > 0:
                key = phase_of(log_time(line, year), phases)
                values.setdefault(key, []).append(float(match[3]))
    if not values:
        no_data(f"no balancedness line with avg_tokens > 0 in {log.name}")
        return
    rows: list[list[str]] = []
    order = {(p.name, p.level): i for i, p in enumerate(phases)}
    for (name, level), found in sorted(values.items(), key=lambda kv: order.get(kv[0], 1 << 30)):
        n = str(len(found))
        rows += [[name, level, stat, fmt(value, 6), n] for stat, value in
                 (("mean", statistics.fmean(found)), ("min", min(found)), ("max", max(found)))]
    rows.append(["run", "", "rearrange_lines", str(rearranges), ""])
    write_table(out, [f"source: bench/analyze/eplb.py; {log.name}, metrics/phases.csv",
                      "log time read as UTC, matched to a phase with 1 s slack"], FIELDS, rows)


if __name__ == "__main__":
    main()
