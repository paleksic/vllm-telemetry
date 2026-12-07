"""Turn one run's requests, phases and /metrics samples into a per-level summary.csv.

Client side, per concurrency level: the measured requests that returned HTTP 200 without
error ("all"), and the "steady" ones among them: sent after the first round (seq >= C, when
all C clients start at once) and ended by the last dispatch of the level. Whether C requests
really stayed in flight is checked by validate.py, not here. TTFT and TPOT are
nearest-rank percentiles over steady requests (TPOT also over all, suffix _all). TPOT is
(t_last_content - t_first_content) / (completion_tokens - 1), tokens from server usage.
The steady set leaves out requests sent late that ended after the last dispatch, the slowest
ones; so the next columns give TTFT and TPOT also over a second set, "sent" (suffix _sent):
the successful measured requests sent inside the window from the first send with seq >= C to
the last dispatch, whenever they ended. n_steady and n_sent count the two sets. The last two,
max_gap_ms_p50 and max_gap_ms_p95, are over the steady requests' max_gap_ms: the longest
pause between two content chunks of one request (the time to the first one not counted).

Server side: agg_tok_s sums, over the series (label sets) of vllm:generation_tokens_total,
the delta between the first and last poll inside the steady window, over the time between
them; it is empty if a series resets, appears or vanishes there, or is not a finite number.
Peaks cover the load phase; with several engines, running and waiting add up per poll and
KV cache usage is the highest. num_preemptions_delta runs from the last sample between the
previous load phase and this one to the last sample of this level's idle phase, where no
load runs; without either sample, or if it would be negative, it is empty.

The files are read from metrics/ of a run directory, or from its top for an old flat run; each
may be gzip-compressed after the run as <name>.gz.

Usage: python3 bench/analyze/summarize.py --run-dir DIR --out O
"""

import argparse
import csv
import gzip
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TextIO

Row = Mapping[str, str]
Series = dict[str, list[tuple[float, float]]]

KV_CACHE = "vllm:kv_cache_usage_perc"
GAUGES = (KV_CACHE, "vllm:num_requests_waiting", "vllm:num_requests_running")
PREEMPTIONS = "vllm:num_preemptions_total"
GENERATED = "vllm:generation_tokens_total"
MIN_STEADY = 8


def open_text(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", newline="")
    return path.open(newline="")


def read_rows(path: Path) -> list[dict[str, str]]:
    with open_text(path) as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


def read_anchors(path: Path) -> dict[str, str]:
    """The leading '# key: value' lines of requests.csv."""
    anchors: dict[str, str] = {}
    with open_text(path) as handle:
        for line in handle:
            if not line.startswith("# "):
                break
            key, _, value = line[2:].rstrip("\n").partition(": ")
            anchors[key] = value
    return anchors


def run_file(run_dir: Path, name: str, folder: str = "metrics") -> Path:
    """A file of folder/ in a run directory, or at its top in an old flat run; plain or .gz."""
    for path in (run_dir / folder / name, run_dir / folder / f"{name}.gz", run_dir / name,
                 run_dir / f"{name}.gz"):
        if path.exists():
            return path
    return run_dir / folder / name


def read_series(path: Path) -> tuple[Series, Series]:
    """Sorted (wall_ts, value) samples: per metric for the gauges and preemptions, with label
    sets (engines) merged per poll, KV cache usage by max and the others by sum, and per label
    set for generated tokens."""
    merged: dict[tuple[str, float], float] = {}
    generated: Series = {}
    with open_text(path) as handle:  # row by row: metrics.csv grows with the run
        for row in csv.DictReader(line for line in handle if not line.startswith("#")):
            metric, wall_ts = row["metric"], float(row["wall_ts"])
            if metric == GENERATED:
                generated.setdefault(row["labels"], []).append((wall_ts, float(row["value"])))
            if metric not in GAUGES and metric != PREEMPTIONS:
                continue
            key, value = (metric, wall_ts), float(row["value"])
            if key not in merged:
                merged[key] = value
            elif metric == KV_CACHE:
                merged[key] = max(merged[key], value)
            else:
                merged[key] += value
    series: Series = {metric: [] for metric in (*GAUGES, PREEMPTIONS)}
    for (metric, wall_ts), value in sorted(merged.items()):
        series[metric].append((wall_ts, value))
    return series, {labels: sorted(samples) for labels, samples in generated.items()}


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest rank: the sorted value at position ceil(q x n), counted from 1; every analysis
    uses this one."""
    ordered = sorted(values)
    return ordered[max(1, math.ceil(q * len(ordered))) - 1]


def nearest_rank(values: list[float], q: float) -> str:
    return f"{percentile(values, q):.3f}" if values else ""


def tpot_ms(rows: Sequence[Row]) -> list[float]:
    return [(float(r["t_last_content"]) - float(r["t_first_content"])) * 1000
            / (int(r["completion_tokens"]) - 1)
            for r in rows if int(r["completion_tokens"]) > 1]


def series_delta(samples: Sequence[tuple[float, float]], polls: Sequence[float]) -> float | None:
    """Last minus first value of a counter seen at every poll; None if it resets, misses a
    poll or is not a finite number."""
    values = [v for _, v in samples]
    if [t for t, _ in samples] != list(polls) or not all(math.isfinite(v) for v in values):
        return None
    if any(later < earlier for earlier, later in zip(values, values[1:])):
        return None
    return values[-1] - values[0]


def agg_tok_s(generated: Series, steady: Sequence[Row], t_last: float,
              to_wall: Callable[[float], float]) -> str:
    """Generated tokens per second between the first and last poll in the steady window."""
    if not steady:
        return ""
    window_start = to_wall(min(float(r["t_send"]) for r in steady))
    window_end = to_wall(t_last)
    inside = [[(t, v) for t, v in samples if window_start <= t <= window_end]
              for samples in generated.values()]
    inside = [samples for samples in inside if samples]
    polls = sorted({t for samples in inside for t, _ in samples})
    if len(polls) < 2:
        return ""
    deltas = [series_delta(samples, polls) for samples in inside]
    known = [delta for delta in deltas if delta is not None]
    if len(known) < len(deltas):
        return ""
    return f"{sum(known) / (polls[-1] - polls[0]):.3f}"


def preemptions_delta(samples: Sequence[tuple[float, float]], phases: Sequence[Row],
                      load: Row) -> str:
    """Preemptions from before the load phase to the end of the level's idle phase.

    The first sample comes after the previous load phase, the last from inside the idle
    phase, where no load runs and the counter stands still.
    """
    loads = [p for p in phases if p["phase"] == "load"]
    previous = loads[:loads.index(load)]
    after_previous = float(previous[-1]["wall_end_unix"]) if previous else -math.inf
    idle = next((p for p in phases if p["phase"] == "idle" and p["level"] == load["level"]), None)
    idle_end = float(idle["wall_end_unix"]) if idle else -math.inf
    load_start, load_end = float(load["wall_start_unix"]), float(load["wall_end_unix"])
    before = [v for t, v in samples if after_previous < t < load_start]
    after = [v for t, v in samples if load_end <= t <= idle_end]
    if not before or not after or after[-1] < before[-1]:  # a drop means a reset, not a count
        return ""
    return f"{after[-1] - before[-1]:.0f}"


def successful_measured(rows: Sequence[Row]) -> list[Row]:
    return [r for r in rows if r["warmup"] == "0" and r["http_status"] == "200"
            and not r["error"] and r["ttft_ms"] and r["completion_tokens"]]


def last_dispatch(rows: Sequence[Row]) -> float:
    return max(float(r["t_send"]) for r in rows if r["t_send"])


def steady_requests(requests: Sequence[Row], level: str) -> list[Row]:
    """The successful measured requests of a level sent after its first round (seq >= C, when
    all C clients start at once) that ended by its last dispatch."""
    rows = [r for r in requests if r["level"] == level]
    t_last = last_dispatch(rows)
    return [r for r in successful_measured(rows)
            if int(r["seq"]) >= int(level) and float(r["t_end"]) <= t_last]


def sent_requests(requests: Sequence[Row], level: str) -> list[Row]:
    """The successful measured requests of a level sent from its first send with seq >= C to
    its last dispatch, whenever they ended."""
    rows = [r for r in requests if r["level"] == level]
    later = [float(r["t_send"]) for r in rows if r["t_send"] and int(r["seq"]) >= int(level)]
    if not later:
        return []
    start, end = min(later), last_dispatch(rows)
    return [r for r in successful_measured(rows) if start <= float(r["t_send"]) <= end]


def summarize_level(level: str, requests: Sequence[Row], phases: Sequence[Row],
                    series: Series, generated: Series, to_wall: Callable[[float], float],
                    ) -> tuple[dict[str, str], str | None]:
    rows = [r for r in requests if r["level"] == level]
    t_last = last_dispatch(rows)
    steady = steady_requests(rows, level)
    warning = None
    if len(steady) < MIN_STEADY:
        warning = f"WARNING: C={level} n_steady={len(steady)} (< {MIN_STEADY})"

    load = next(p for p in phases if p["phase"] == "load" and p["level"] == level)
    load_start, load_end = float(load["wall_start_unix"]), float(load["wall_end_unix"])

    def peak(metric: str, digits: int) -> str:
        values = [v for t, v in series[metric] if load_start <= t <= load_end]
        return f"{max(values):.{digits}f}" if values else ""

    ttft = [float(r["ttft_ms"]) for r in steady]
    tpot = tpot_ms(steady)
    sent = sent_requests(rows, level)
    ttft_sent, tpot_sent = [float(r["ttft_ms"]) for r in sent], tpot_ms(sent)
    gaps = [float(r["max_gap_ms"]) for r in steady if r.get("max_gap_ms")]
    return {
        "level": level,
        "t_last_dispatch": f"{t_last:.6f}",
        "ttft_p50_ms": nearest_rank(ttft, 0.50),
        "ttft_p95_ms": nearest_rank(ttft, 0.95),
        "tpot_p50_ms": nearest_rank(tpot, 0.50),
        "tpot_p95_ms": nearest_rank(tpot, 0.95),
        "tpot_p95_ms_all": nearest_rank(tpot_ms(successful_measured(rows)), 0.95),
        "agg_tok_s": agg_tok_s(generated, steady, t_last, to_wall),
        "load_phase_s": f"{load_end - load_start:.3f}",
        "kv_cache_usage_perc_peak": peak(KV_CACHE, 4),
        "num_requests_waiting_peak": peak("vllm:num_requests_waiting", 0),
        "num_requests_running_peak": peak("vllm:num_requests_running", 0),
        "num_preemptions_delta": preemptions_delta(series[PREEMPTIONS], phases, load),
        "n_steady": str(len(steady)),
        "n_sent": str(len(sent)),
        "ttft_p50_ms_sent": nearest_rank(ttft_sent, 0.50),
        "ttft_p95_ms_sent": nearest_rank(ttft_sent, 0.95),
        "tpot_p50_ms_sent": nearest_rank(tpot_sent, 0.50),
        "tpot_p95_ms_sent": nearest_rank(tpot_sent, 0.95),
        "max_gap_ms_p50": nearest_rank(gaps, 0.50),
        "max_gap_ms_p95": nearest_rank(gaps, 0.95),
    }, warning


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-level summary of one bench run.",
                                     allow_abbrev=False)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        sys.exit(f"{args.out} already exists; choose another --out")

    run_dir: Path = args.run_dir
    requests = read_rows(run_file(run_dir, "requests.csv"))
    phases = read_rows(run_file(run_dir, "phases.csv"))
    series, generated = read_series(run_file(run_dir, "metrics.csv"))
    anchors = read_anchors(run_file(run_dir, "requests.csv"))
    wall_anchor = float(anchors["wall_anchor_unix"])
    mono_anchor = float(anchors["monotonic_anchor"])

    def to_wall(t: float) -> float:
        return wall_anchor + (t - mono_anchor)

    summaries: list[dict[str, str]] = []
    warnings: list[str] = []
    for level in dict.fromkeys(r["level"] for r in requests):
        summary, warning = summarize_level(level, requests, phases, series, generated,
                                           to_wall)
        summaries.append(summary)
        if warning:
            warnings.append(warning)

    with args.out.open("x", newline="") as handle:
        for warning in warnings:
            handle.write(f"# {warning}\n")
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]) if summaries else ["level"])
        writer.writeheader()
        writer.writerows(summaries)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
