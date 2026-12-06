"""Server /metrics per phase: request times, KV blocks per request, drafts, waiting, preemptions.

Per phase of metrics/phases.csv; a counter's change is its last sample at or before the phase
end minus its last sample at or before the phase start (runfiles.change). Rows, by quantity:
  request_<x>_time   x = queue, prefill, decode, inference; per engine, from the histogram
                     vllm:request_<x>_time_seconds: delta_sum (s), delta_count, mean (s) =
                     delta_sum / delta_count, and le_<edge>: requests of the phase that took at
                     most <edge> seconds, for every edge the server exports
  kv_blocks_per_running  per engine, over the samples inside the phase with
                     num_requests_running > 0: kv_cache_usage_perc x (num_gpu_blocks - 1) /
                     num_requests_running; median of the phase and median_d1..median_d10 of
                     its tenths, with n. vLLM f31448d computes the usage as 1 - free / (blocks
                     - 1), the null block left out (vllm/v1/core/block_pool.py:937-948), per
                     engine (vllm/v1/metrics/loggers.py:633-640); num_gpu_blocks is each
                     engine's label of vllm:cache_config_info in metrics/metrics_at_start.txt
  spec_decode_<counter>  per engine (and position, for the _per_pos counters): change of
                     vllm:spec_decode_<counter>_total; with acceptance_rate = accepted / draft
                     tokens (a fraction; vLLM f31448d logs the same ratio x 100 as a
                     percentage) and mean_acceptance_length = 1 + accepted / drafts
                     (vllm/v1/spec_decode/metrics.py:120-130)
  waiting            engine "all", num_requests_waiting summed over engines per sample:
                     peak, peak_at_s (from the phase start), samples, samples_gt0,
                     last_gt0_at_s, samples_gt0_after_10s; first_c_send_span_s: the span of
                     the first C sends of the level (C = the level, metrics/requests.csv,
                     warmup 0)
  preemptions        engine "all", num_preemptions_total summed over engines: rising_samples,
                     delta, first_rise_at_s, delta_third_1..3, and kv_at_rise_min / median /
                     max: kv_cache_usage_perc (max over engines) in the samples where it rose
The pod ran vLLM f247de72; f31448d is the nearest public commit. No verdict.

Usage: python3 bench/analyze/server_phases.py --run-dir DIR [--out FILE]
"""

import math
import re
import statistics
from pathlib import Path

from runfiles import (Phase, Samples, Series, arguments, change, find, fmt, grouped, inside,
                      no_data, open_text, read_header, read_long, read_phases, read_rows,
                      write_table)

TIMES = ("queue", "prefill", "decode", "inference")
SPEC = "vllm:spec_decode_"
RUNNING, WAITING = "vllm:num_requests_running", "vllm:num_requests_waiting"
KV, PREEMPT = "vllm:kv_cache_usage_perc", "vllm:num_preemptions_total"
BLOCKS = re.compile(r'^vllm:cache_config_info\{.*?engine="(\d+)".*?num_gpu_blocks="(\d+)"')
FIELDS = ("phase", "level", "engine", "quantity", "stat", "value")
Row = list[str]


def time_name(kind: str) -> str:
    return f"vllm:request_{kind}_time_seconds"


def wanted(metric: str) -> bool:
    return (metric.startswith(SPEC) or metric in (RUNNING, WAITING, KV, PREEMPT)
            or any(metric.startswith(time_name(k)) for k in TIMES))


def per_engine(series: Series, metric: str) -> dict[str, Samples]:
    return {e: s for (e,), s in grouped(series, metric, ("engine",)).items()}


def gpu_blocks(run_dir: Path) -> dict[str, int]:
    """Per engine, num_gpu_blocks from the vllm:cache_config_info lines."""
    path = find(run_dir, "metrics/metrics_at_start.txt")
    if path is None:
        return {}
    with open_text(path) as handle:
        return {m[1]: int(m[2]) for m in map(BLOCKS.match, handle) if m}


def time_rows(phase: Phase, series: Series) -> list[Row]:
    rows: list[Row] = []
    for kind in TIMES:
        name, quantity = time_name(kind), f"request_{kind}_time"
        sums, counts = per_engine(series, name + "_sum"), per_engine(series, name + "_count")
        buckets = grouped(series, name + "_bucket", ("engine", "le"))
        for engine in sorted(sums.keys() & counts.keys()):
            total = change(sums[engine], phase.start, phase.end)
            count = change(counts[engine], phase.start, phase.end)
            mean = total / count if total is not None and count else None
            rows += [[engine, quantity, "delta_sum", fmt(total, 6)],
                     [engine, quantity, "delta_count", fmt(count)],
                     [engine, quantity, "mean", fmt(mean, 6)]]
            edges = sorted((le for e, le in buckets if e == engine),
                           key=lambda le: math.inf if le == "+Inf" else float(le))
            rows += [[engine, quantity, f"le_{le}",
                      fmt(change(buckets[(engine, le)], phase.start, phase.end))]
                     for le in edges]
    return rows


def kv_rows(phase: Phase, series: Series, blocks: dict[str, int]) -> list[Row]:
    kv, running = per_engine(series, KV), per_engine(series, RUNNING)
    rows: list[Row] = []
    span = phase.end - phase.start
    for engine in sorted(kv.keys() & running.keys() & blocks.keys()):
        at = dict(kv[engine])
        tenths: list[list[float]] = [[] for _ in range(10)]
        values: list[float] = []
        for t, r in inside(running[engine], phase.start, phase.end):
            if r > 0 and t in at:
                value = at[t] * (blocks[engine] - 1) / r
                values.append(value)
                tenths[min(9, int(10 * (t - phase.start) / span)) if span else 0].append(value)
        if not values:
            continue
        rows += [[engine, "kv_blocks_per_running", "median", fmt(statistics.median(values), 6)],
                 [engine, "kv_blocks_per_running", "n", str(len(values))]]
        rows += [[engine, "kv_blocks_per_running", f"median_d{i + 1}",
                  fmt(statistics.median(part), 6) if part else ""]
                 for i, part in enumerate(tenths)]
    return rows


def spec_rows(phase: Phase, series: Series) -> list[Row]:
    rows: list[Row] = []
    totals: dict[tuple[str, str], float] = {}
    for metric in sorted({m for m, _ in series if m.startswith(SPEC)}):
        counter = metric.removeprefix(SPEC).removesuffix("_total")
        for (engine, position), samples in sorted(
                grouped(series, metric, ("engine", "position")).items()):
            delta = change(samples, phase.start, phase.end)
            name = f"delta_pos{position}" if position else "delta"
            rows.append([engine, f"spec_decode_{counter}", name, fmt(delta)])
            if delta is not None and not position:
                totals[(engine, counter)] = delta
    for engine in sorted({e for e, _ in totals}):
        draft = totals.get((engine, "num_draft_tokens"))
        accepted = totals.get((engine, "num_accepted_tokens"))
        drafts = totals.get((engine, "num_drafts"))
        if accepted is not None and draft:
            rows.append([engine, "spec_decode", "acceptance_rate", fmt(accepted / draft, 6)])
        if accepted is not None and drafts:
            rows.append([engine, "spec_decode", "mean_acceptance_length",
                         fmt(1 + accepted / drafts, 6)])
    return rows


def sends(run_dir: Path) -> dict[str, list[float]]:
    """Per level, the wall times of the measured (warmup 0) sends, sorted."""
    path = find(run_dir, "metrics/requests.csv")
    if path is None:
        return {}
    header = read_header(path)
    offset = float(header["wall_anchor_unix"]) - float(header["monotonic_anchor"])
    found: dict[str, list[float]] = {}
    for r in read_rows(path):
        if r["warmup"] == "0" and r["t_send"]:
            found.setdefault(r["level"], []).append(float(r["t_send"]) + offset)
    return {level: sorted(times) for level, times in found.items()}


def waiting_rows(phase: Phase, waiting: Samples, level_sends: list[float]) -> list[Row]:
    points = inside(waiting, phase.start, phase.end)
    if not points:
        return []
    peak_t, peak = max(points, key=lambda p: p[1])
    positive = [t for t, v in points if v > 0]
    rows = [["peak", fmt(peak)], ["peak_at_s", fmt(peak_t - phase.start, 3)],
            ["samples", str(len(points))], ["samples_gt0", str(len(positive))],
            ["last_gt0_at_s", fmt(positive[-1] - phase.start, 3) if positive else ""],
            ["samples_gt0_after_10s", str(sum(1 for t in positive if t - phase.start > 10))]]
    if phase.level.isdigit() and level_sends:
        first = level_sends[:int(phase.level)]
        rows.append(["first_c_send_span_s", fmt(first[-1] - first[0], 3)])
    return [["all", "waiting", stat, value] for stat, value in rows]


def preempt_rows(phase: Phase, preempt: Samples, kv_max: dict[float, float]) -> list[Row]:
    rises: list[tuple[float, float]] = []
    previous = None
    for t, v in preempt:
        if t > phase.end:
            break
        if t >= phase.start and previous is not None and v > previous:
            rises.append((t, v - previous))
        previous = v
    span = phase.end - phase.start
    thirds = [0.0, 0.0, 0.0]
    for t, d in rises:
        thirds[min(2, int(3 * (t - phase.start) / span)) if span else 0] += d
    kv = [kv_max[t] for t, _ in rises if t in kv_max]
    rows = [["rising_samples", str(len(rises))], ["delta", fmt(sum(d for _, d in rises))],
            ["first_rise_at_s", fmt(rises[0][0] - phase.start, 3) if rises else ""]]
    rows += [[f"delta_third_{i + 1}", fmt(d)] for i, d in enumerate(thirds)]
    if kv:
        rows += [["kv_at_rise_min", fmt(min(kv), 6)],
                 ["kv_at_rise_median", fmt(statistics.median(kv), 6)],
                 ["kv_at_rise_max", fmt(max(kv), 6)]]
    return [["all", "preemptions", stat, value] for stat, value in rows]


def main() -> None:
    run_dir, out = arguments("Server /metrics per phase.", "server_phases.csv")
    path, phases = find(run_dir, "metrics/metrics.csv"), read_phases(run_dir)
    if path is None or not phases:
        no_data("needs metrics/metrics.csv and rows in metrics/phases.csv")
        return
    series = read_long(path, wanted)
    blocks, level_sends = gpu_blocks(run_dir), sends(run_dir)
    waiting = grouped(series, WAITING, ()).get((), [])
    preempt = grouped(series, PREEMPT, ()).get((), [])
    kv_max: dict[float, float] = {}
    for samples in per_engine(series, KV).values():
        for t, v in samples:
            kv_max[t] = max(v, kv_max.get(t, v))
    rows: list[Row] = []
    for phase in phases:
        found = (time_rows(phase, series) + kv_rows(phase, series, blocks)
                 + spec_rows(phase, series)
                 + waiting_rows(phase, waiting, level_sends.get(phase.level, []))
                 + preempt_rows(phase, preempt, kv_max))
        rows += [[phase.name, phase.level, *row] for row in found]
    write_table(out, [f"source: bench/analyze/server_phases.py; {path.name}, "
                      "metrics/phases.csv, metrics/metrics_at_start.txt, metrics/requests.csv",
                      "counter changes: last sample at or before the phase end minus last "
                      "sample at or before its start"], FIELDS, rows)


if __name__ == "__main__":
    main()
