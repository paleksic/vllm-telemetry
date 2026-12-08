"""Collect the EPLB balancedness the server logged, per phase, and count its rearrangements.

With --enable-eplb and log_balancedness, vLLM logs per step "avg_tokens=..., max_tokens=...,
balancedness=..." (vLLM f31448d vllm/distributed/eplb/eplb_state.py:883-901; the pod ran
f247de72, whose log names line 856). balancedness = avg_tokens / max_tokens, where avg_tokens
is the mean EP rank's tokens and max_tokens the busiest rank's, each summed over the MoE layers
(eplb_state.py:69-74, :715-719, computed at :756-765): 1 is an even load. Lines with avg_tokens
0 (steps without tokens) are left out. Per phase of metrics/phases.csv: n, mean, min, max of
the lines whose log time falls in it, and the mean and max of max_tokens / avg_tokens
(max_over_mean_mean, max_over_mean_max).
The log time ("MM-DD HH:MM:SS", the container's clock) is read as UTC in the year of the
phases.csv anchor; it has one-second resolution, so a line belongs to the first phase with
start - 1 s <= time <= end + 1 s, as in the analysis of 2026-12-06. How vLLM formats the time
is unverified. A line in no phase counts in phase "outside".
Rearrangements, per phase by the same rule, as rows rearrange_<kind> (value = lines):
  start    "Rearranging experts", logged at the start in sync and async mode (:996-1000)
  end      "Rearranged experts" (sync mode, :1140-1144) or "Async EPLB rearranged" (async
           mode, vllm/distributed/eplb/async_worker.py:287-293)
  skipped  "[EPLB] Skip rearrange": started, but under 5% gain (:1107-1114)
A line marked "(profile)" is the dummy rearrangement of the memory profiling run, before any
load (:728-729): it counts as start_profile or end_profile. No verdict.

Usage: python3 bench/analyze/eplb.py --run-dir DIR [--out FILE]
"""

import calendar
import re
import statistics

from runfiles import (Phase, arguments, find, fmt, no_data, open_text, read_header,
                      read_phases, write_table)

LINE = re.compile(r"avg_tokens=([\d.]+), max_tokens=(\d+), balancedness=([\d.]+)")
TIME = re.compile(r"(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)")
KINDS = (("start", "Rearranging experts"), ("end", "Rearranged experts"),
         ("end", "Async EPLB rearranged"), ("skipped", "Skip rearrange"))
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


def rearrange_kind(line: str) -> str | None:
    for kind, text in KINDS:
        if text in line:
            return f"{kind}_profile" if "(profile)" in line else kind
    return None


def main() -> None:
    run_dir, out = arguments("EPLB balancedness per phase.", "eplb.csv")
    log, phases_path = find(run_dir, "logs/server.log"), find(run_dir, "metrics/phases.csv")
    if log is None or phases_path is None:
        no_data("needs logs/server.log and metrics/phases.csv")
        return
    year = int(read_header(phases_path)["wall_anchor_utc"][:4])
    phases = read_phases(run_dir)
    values: dict[tuple[str, str], list[float]] = {}
    imbalance: dict[tuple[str, str], list[float]] = {}
    rearranges: dict[tuple[str, str], dict[str, int]] = {}
    with open_text(log) as handle:
        for line in handle:
            kind = rearrange_kind(line)
            if kind:
                counts = rearranges.setdefault(phase_of(log_time(line, year), phases), {})
                counts[kind] = counts.get(kind, 0) + 1
            match = LINE.search(line)
            if match and float(match[1]) > 0:
                key = phase_of(log_time(line, year), phases)
                values.setdefault(key, []).append(float(match[3]))
                imbalance.setdefault(key, []).append(float(match[2]) / float(match[1]))
    if not values:
        no_data(f"no balancedness line with avg_tokens > 0 in {log.name}")
        return
    rows: list[list[str]] = []
    order = {(p.name, p.level): i for i, p in enumerate(phases)}
    for (name, level), found in sorted(values.items(), key=lambda kv: order.get(kv[0], 1 << 30)):
        n = str(len(found))
        ratios = imbalance[(name, level)]
        rows += [[name, level, stat, fmt(value, 6), n] for stat, value in
                 (("mean", statistics.fmean(found)), ("min", min(found)), ("max", max(found)),
                  ("max_over_mean_mean", statistics.fmean(ratios)),
                  ("max_over_mean_max", max(ratios)))]
    keys = [(p.name, p.level) for p in phases] + [("outside", "")]
    for name, level in keys:
        counts = rearranges.get((name, level), {})
        if name != "outside" or counts:
            rows += [[name, level, f"rearrange_{kind}", str(counts.get(kind, 0)), ""]
                     for kind in ("start", "end", "skipped", "start_profile", "end_profile")]
    write_table(out, [f"source: bench/analyze/eplb.py; {log.name}, metrics/phases.csv",
                      "log time read as UTC, matched to a phase with 1 s slack"], FIELDS, rows)


if __name__ == "__main__":
    main()
