"""Turn one run's requests, phases and /metrics samples into a per-level summary.csv.

Client side, per concurrency level: the measured requests that returned HTTP 200 without
error ("all"), and the "steady" ones among them, which ended by the last dispatch of the
level; this cuts the tail of the level, when no new requests are sent. Whether C requests
really stayed in flight is checked by validate.py, not here. TTFT and TPOT are
nearest-rank percentiles over steady requests (TPOT also over all, suffix _all). TPOT is
(t_last_content - t_first_content) / (completion_tokens - 1), tokens from server usage.

Server side: agg_tok_s is the delta of vllm:generation_tokens_total between the first and
last sample inside the steady window, over the time between them. Peaks cover the load
phase; num_preemptions_delta runs from before the load phase to the end of the idle phase.

Usage: python3 bench/analyze/summarize.py --requests R --phases P --metrics M --out O
"""

import argparse
import csv
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

Row = Mapping[str, str]
Series = dict[str, list[tuple[float, float]]]

GAUGES = ("vllm:kv_cache_usage_perc", "vllm:num_requests_waiting", "vllm:num_requests_running")
PREEMPTIONS = "vllm:num_preemptions_total"
GENERATED = "vllm:generation_tokens_total"
MIN_STEADY = 8


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


def read_anchors(path: Path) -> dict[str, str]:
    """The leading '# key: value' lines of requests.csv."""
    anchors: dict[str, str] = {}
    with path.open() as handle:
        for line in handle:
            if not line.startswith("# "):
                break
            key, _, value = line[2:].rstrip("\n").partition(": ")
            anchors[key] = value
    return anchors


def read_series(path: Path) -> Series:
    """metric -> sorted (wall_ts, value); label sets merge per poll: gauges max, counters sum."""
    merged: dict[tuple[str, float], float] = {}
    with path.open(newline="") as handle:  # row by row: metrics.csv grows with the run
        for row in csv.DictReader(line for line in handle if not line.startswith("#")):
            metric = row["metric"]
            if metric not in GAUGES and metric not in (PREEMPTIONS, GENERATED):
                continue
            key, value = (metric, float(row["wall_ts"])), float(row["value"])
            if key not in merged:
                merged[key] = value
            elif metric in GAUGES:
                merged[key] = max(merged[key], value)
            else:
                merged[key] += value
    series: Series = {metric: [] for metric in (*GAUGES, PREEMPTIONS, GENERATED)}
    for (metric, wall_ts), value in sorted(merged.items()):
        series[metric].append((wall_ts, value))
    return series


def nearest_rank(values: list[float], q: float) -> str:
    if not values:
        return ""
    ordered = sorted(values)
    return f"{ordered[max(1, math.ceil(q * len(ordered))) - 1]:.3f}"


def tpot_ms(rows: Sequence[Row]) -> list[float]:
    return [(float(r["t_last_content"]) - float(r["t_first_content"])) * 1000
            / (int(r["completion_tokens"]) - 1)
            for r in rows if int(r["completion_tokens"]) > 1]


def agg_tok_s(series: Series, steady: Sequence[Row], t_last: float,
              to_wall: Callable[[float], float]) -> str:
    """Generated tokens per second between the first and last sample in the steady window."""
    if not steady:
        return ""
    window_start = to_wall(min(float(r["t_send"]) for r in steady))
    window_end = to_wall(t_last)
    inside = [(t, v) for t, v in series[GENERATED] if window_start <= t <= window_end]
    if len(inside) < 2:
        return ""
    (first_ts, first_count), (last_ts, last_count) = inside[0], inside[-1]
    if last_ts <= first_ts:
        return ""
    return f"{(last_count - first_count) / (last_ts - first_ts):.3f}"


def summarize_level(level: str, requests: Sequence[Row], phases: Sequence[Row],
                    series: Series, to_wall: Callable[[float], float],
                    ) -> tuple[dict[str, str], str | None]:
    rows = [r for r in requests if r["level"] == level]
    t_last = max(float(r["t_send"]) for r in rows if r["t_send"])
    successful_measured = [r for r in rows if r["warmup"] == "0" and r["http_status"] == "200"
                           and not r["error"] and r["ttft_ms"] and r["completion_tokens"]]
    steady = [r for r in successful_measured if float(r["t_end"]) <= t_last]
    warning = None
    if len(steady) < MIN_STEADY:
        warning = f"WARNING: C={level} n_steady={len(steady)} (< {MIN_STEADY})"

    load = next(p for p in phases if p["phase"] == "load" and p["level"] == level)
    idle = next((p for p in phases if p["phase"] == "idle" and p["level"] == level), None)
    load_start, load_end = float(load["wall_start_unix"]), float(load["wall_end_unix"])
    idle_end = float(idle["wall_end_unix"]) if idle else load_end

    def peak(metric: str, digits: int) -> str:
        values = [v for t, v in series[metric] if load_start <= t <= load_end]
        return f"{max(values):.{digits}f}" if values else ""

    before = [v for t, v in series[PREEMPTIONS] if t < load_start]
    inside = [v for t, v in series[PREEMPTIONS] if load_start <= t <= idle_end]
    # a delta needs a sample on each side; with none inside, the count is unknown, not zero
    preemptions = f"{inside[-1] - before[-1]:.0f}" if before and inside else ""

    ttft = [float(r["ttft_ms"]) for r in steady]
    tpot = tpot_ms(steady)
    return {
        "level": level,
        "t_last_dispatch": f"{t_last:.6f}",
        "ttft_p50_ms": nearest_rank(ttft, 0.50),
        "ttft_p95_ms": nearest_rank(ttft, 0.95),
        "tpot_p50_ms": nearest_rank(tpot, 0.50),
        "tpot_p95_ms": nearest_rank(tpot, 0.95),
        "tpot_p95_ms_all": nearest_rank(tpot_ms(successful_measured), 0.95),
        "agg_tok_s": agg_tok_s(series, steady, t_last, to_wall),
        "load_phase_s": f"{load_end - load_start:.3f}",
        "kv_cache_usage_perc_peak": peak("vllm:kv_cache_usage_perc", 4),
        "num_requests_waiting_peak": peak("vllm:num_requests_waiting", 0),
        "num_requests_running_peak": peak("vllm:num_requests_running", 0),
        "num_preemptions_delta": preemptions,
    }, warning


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-level summary of one bench run.")
    for name in ("requests", "phases", "metrics"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        sys.exit(f"{args.out} already exists; choose another --out")

    requests = read_rows(args.requests)
    phases = read_rows(args.phases)
    series = read_series(args.metrics)
    anchors = read_anchors(args.requests)
    wall_anchor = float(anchors["wall_anchor_unix"])
    mono_anchor = float(anchors["monotonic_anchor"])

    def to_wall(t: float) -> float:
        return wall_anchor + (t - mono_anchor)

    summaries: list[dict[str, str]] = []
    warnings: list[str] = []
    for level in dict.fromkeys(r["level"] for r in requests):
        summary, warning = summarize_level(level, requests, phases, series, to_wall)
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
