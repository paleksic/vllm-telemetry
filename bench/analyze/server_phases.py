"""Server /metrics per phase: request times, KV blocks per request, drafts, waiting, preemptions.

Per phase of metrics/phases.csv, and per level over phase "load+idle": from the start of the
level's load phase to the end of its idle phase, since a request sent under load may finish,
and be observed, in the idle phase. A counter's change is taken over the phase's
runfiles.counter_windows (metrics.csv's edge ticks) with runfiles.change; gauges (KV, running,
waiting, the preemption counter's rises) are read inside the phase's own bounds. A load level
that metrics/phases.csv does not close (the run was stopped) is the phase
runfiles.interrupted_load, from its first send to the last metrics.csv sample, with the row
"all, window, interrupted, 1"; it has no idle phase and no load+idle. Rows, by quantity
(load+idle holds only request_<x>_time and request_num_preemptions):
  request_<x>_time   x = queue, prefill, decode, inference; per engine, from the histogram
                     vllm:request_<x>_time_seconds: delta_sum (s), delta_count, mean (s) =
                     delta_sum / delta_count, and le_<edge>: requests of the phase that took at
                     most <edge> seconds, for every edge the server exports
  kv_pages_per_running_all_groups  per engine, over the samples inside the phase with
                     num_requests_running > 0: kv_cache_usage_perc x (blocks - 1) /
                     num_requests_running, the pages a running request holds summed over all
                     KV cache groups; median of the phase and median_d1..median_d10 of its
                     tenths, with n. Engine "all": the pages of all engines over their
                     running requests, at the samples every engine has.
                     vLLM f31448d computes the usage as 1 - free / (blocks - 1)
                     per engine (v1/core/block_pool.py:937-948, v1/metrics/loggers.py:633-640).
                     blocks is the engine's own count, from the "Extended KV cache to N blocks"
                     lines of its workers in logs/server.log: with data parallel, /metrics
                     num_gpu_blocks is the sum over engines (v1/engine/core_client.py:914-917)
  kv_blocks          phase "all": per engine, local (from server.log) and metrics (the
                     num_gpu_blocks label of vllm:cache_config_info in metrics_at_start.txt),
                     or not_computed with the reason
  spec_decode_<counter>  per engine (and position, for the _per_pos counters): change of
                     vllm:spec_decode_<counter>_total; with acceptance_rate = accepted / draft
                     tokens (a fraction; vLLM f31448d logs the same ratio x 100 as a
                     percentage) and mean_acceptance_length = 1 + accepted / drafts
                     (vllm/v1/spec_decode/metrics.py:120-130)
  waiting            engine "all", num_requests_waiting summed over engines per sample:
                     peak, peak_at_s (from the phase start), samples, samples_gt0,
                     last_gt0_at_s, samples_gt0_after_10s; first_c_send_span_s: the span of
                     the sends of the level's first wave, seq < C (C = the level, warmup
                     included, metrics/requests.csv)
  preemptions        per engine, vllm:num_preemptions_total: rising_samples, delta,
                     first_rise_at_s, delta_third_1..3, delta_d1..delta_d10 (tenths), and
                     kv_at_rise_min / median / max: the same engine's kv_cache_usage_perc in
                     the samples where it rose. Engine "all": the counter summed over engines
                     at each sample, without kv_at_rise
  request_num_preemptions  per engine, the finished requests by how often each was preempted,
                     from vllm:request_num_preemptions: requests (change of _count) and
                     requests_with_0..5. vLLM f31448d keeps the buckets 1, 2, 3, 4, 5, 10, 20
                     (vllm/v1/metrics/buckets.py:128-133): le=1 holds 0 and 1 together, and
                     2..5 one value each. So n2..n5 are bucket differences, n1 = change of _sum
                     - 2 n2 - 3 n3 - 4 n4 - 5 n5 and n0 = le_1 - n1. This holds only when le_5
                     equals _count (no request preempted more than 5 times); otherwise, or
                     without those buckets, one row not_reconstructed says why.
The pod ran vLLM f247de72; f31448d is the nearest public commit. No verdict.

Usage: python3 bench/analyze/server_phases.py --run-dir DIR [--out FILE]
"""

import math
import re
import statistics
from collections.abc import Sequence
from pathlib import Path

from runfiles import (EDGE, Phase, Samples, Series, arguments, change, counter_windows, find,
                      fmt, grouped, inside, interrupted_load, labels, no_data, open_text,
                      phase_edges, read_long, read_phases, read_rows, write_table)

TIMES = ("queue", "prefill", "decode", "inference")
SPEC = "vllm:spec_decode_"
RUNNING, WAITING = "vllm:num_requests_running", "vllm:num_requests_waiting"
KV, PREEMPT = "vllm:kv_cache_usage_perc", "vllm:num_preemptions_total"
NUM_PREEMPT = "vllm:request_num_preemptions"
SINGLE = (2, 3, 4, 5)  # buckets that hold one whole number of preemptions each
CACHE_INFO = re.compile(r"^vllm:cache_config_info\{(.*)\}")
EXTENDED = re.compile(r"^\((Worker\w*) pid=\d+\).*Extended KV cache to (\d+) blocks")
DP_RANK = re.compile(r"_DP(\d+)")
KV_PAGES = "kv_pages_per_running_all_groups"
FIELDS = ("phase", "level", "engine", "quantity", "stat", "value")
Row = list[str]


def time_name(kind: str) -> str:
    return f"vllm:request_{kind}_time_seconds"


def wanted(metric: str) -> bool:
    return (metric.startswith((SPEC, NUM_PREEMPT))
            or metric in (RUNNING, WAITING, KV, PREEMPT, EDGE)
            or any(metric.startswith(time_name(k)) for k in TIMES))


def per_engine(series: Series, metric: str) -> dict[str, Samples]:
    return {e: s for (e,), s in grouped(series, metric, ("engine",)).items()}


def metrics_blocks(run_dir: Path) -> dict[str, int]:
    """Per engine, the num_gpu_blocks label of the vllm:cache_config_info lines."""
    path = find(run_dir, "metrics/metrics_at_start.txt")
    if path is None:
        return {}
    found: dict[str, int] = {}
    with open_text(path) as handle:
        for match in map(CACHE_INFO.match, handle):
            info = labels(match[1]) if match else {}
            if "engine" in info and "num_gpu_blocks" in info:
                found[info["engine"]] = int(info["num_gpu_blocks"])
    return found


def local_blocks(run_dir: Path) -> tuple[dict[str, int], dict[str, str]]:
    """Per engine, the KV blocks its workers extended the cache to, or why there is no one
    count: a worker is engine k by its _DP<k> name, engine 0 without one."""
    path = find(run_dir, "logs/server.log")
    seen: dict[str, set[int]] = {}
    if path is not None:
        with open_text(path) as handle:
            for match in map(EXTENDED.match, handle):
                if match:
                    rank = DP_RANK.search(match[1])
                    seen.setdefault(rank[1] if rank else "0", set()).add(int(match[2]))
    blocks = {e: next(iter(n)) for e, n in seen.items() if len(n) == 1}
    reasons = {e: "workers give " + ", ".join(map(str, sorted(n)))
               for e, n in seen.items() if len(n) > 1}
    return blocks, reasons


def block_rows(local: dict[str, int], reasons: dict[str, str],
               metrics: dict[str, int]) -> list[Row]:
    rows: list[Row] = []
    for engine in sorted(local.keys() | reasons.keys() | metrics.keys()):
        if engine in local:
            rows.append([engine, "kv_blocks", "local", str(local[engine])])
        else:
            rows.append([engine, "kv_blocks", "not_computed", reasons.get(
                engine, "no Extended KV cache line in logs/server.log")])
        if engine in metrics:
            rows.append([engine, "kv_blocks", "metrics", str(metrics[engine])])
    return [["all", "", *row] for row in rows]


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


def part(t: float, phase: Phase, parts: int) -> int:
    """Which of `parts` equal parts of the phase t falls in, from 0."""
    span = phase.end - phase.start
    return min(parts - 1, int(parts * (t - phase.start) / span)) if span else 0


def kv_rows(phase: Phase, series: Series, blocks: dict[str, int]) -> list[Row]:
    kv, running = per_engine(series, KV), per_engine(series, RUNNING)
    engines = sorted(kv.keys() & running.keys() & blocks.keys())
    held: dict[str, dict[float, tuple[float, float]]] = {}  # t -> (pages in use, running)
    for engine in engines:
        at = dict(kv[engine])
        held[engine] = {t: (at[t] * (blocks[engine] - 1), r)
                        for t, r in inside(running[engine], phase.start, phase.end) if t in at}
    rows: list[Row] = []
    for engine in engines:
        rows += page_rows(engine, phase, [(t, pages / r) for t, (pages, r)
                                          in sorted(held[engine].items()) if r > 0])
    if engines:
        points: list[tuple[float, float]] = []
        common = set(held[engines[0]]).intersection(*held.values())
        for t in sorted(common):
            pages, r = (sum(held[e][t][k] for e in engines) for k in (0, 1))
            if r > 0:
                points.append((t, pages / r))
        rows += page_rows("all", phase, points)
    return rows


def page_rows(engine: str, phase: Phase, points: Sequence[tuple[float, float]]) -> list[Row]:
    if not points:
        return []
    tenths: list[list[float]] = [[] for _ in range(10)]
    for t, value in points:
        tenths[part(t, phase, 10)].append(value)
    rows = [[engine, KV_PAGES, "median", fmt(statistics.median(v for _, v in points), 6)],
            [engine, KV_PAGES, "n", str(len(points))]]
    return rows + [[engine, KV_PAGES, f"median_d{i + 1}",
                    fmt(statistics.median(values), 6) if values else ""]
                   for i, values in enumerate(tenths)]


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


def first_waves(run_dir: Path) -> dict[str, float]:
    """Per level, the span of the sends of its first wave: seq < C, warmup included."""
    path = find(run_dir, "metrics/requests.csv")
    if path is None:
        return {}
    found: dict[str, list[float]] = {}
    for r in read_rows(path):
        if r["level"].isdigit() and r["t_send"] and int(r["seq"]) < int(r["level"]):
            found.setdefault(r["level"], []).append(float(r["t_send"]))
    return {level: max(times) - min(times) for level, times in found.items()}


def waiting_rows(phase: Phase, waiting: Samples, first_wave: float | None) -> list[Row]:
    points = inside(waiting, phase.start, phase.end)
    if not points:
        return []
    peak_t, peak = max(points, key=lambda p: p[1])
    positive = [t for t, v in points if v > 0]
    rows = [["peak", fmt(peak)], ["peak_at_s", fmt(peak_t - phase.start, 3)],
            ["samples", str(len(points))], ["samples_gt0", str(len(positive))],
            ["last_gt0_at_s", fmt(positive[-1] - phase.start, 3) if positive else ""],
            ["samples_gt0_after_10s", str(sum(1 for t in positive if t - phase.start > 10))]]
    if first_wave is not None:
        rows.append(["first_c_send_span_s", fmt(first_wave, 6)])
    return [["all", "waiting", stat, value] for stat, value in rows]


def preempt_rows(phase: Phase, engine: str, preempt: Samples,
                 kv_at: dict[float, float]) -> list[Row]:
    """The rises of one engine's preemption counter in the phase, with its KV usage then."""
    rises: list[tuple[float, float]] = []
    previous = None
    for t, v in preempt:
        if t > phase.end:
            break
        if t >= phase.start and previous is not None and v > previous:
            rises.append((t, v - previous))
        previous = v
    thirds, tenths = [0.0] * 3, [0.0] * 10
    for t, d in rises:
        thirds[part(t, phase, 3)] += d
        tenths[part(t, phase, 10)] += d
    kv = [kv_at[t] for t, _ in rises if t in kv_at]
    rows = [["rising_samples", str(len(rises))], ["delta", fmt(sum(d for _, d in rises))],
            ["first_rise_at_s", fmt(rises[0][0] - phase.start, 3) if rises else ""]]
    rows += [[f"delta_third_{i + 1}", fmt(d)] for i, d in enumerate(thirds)]
    rows += [[f"delta_d{i + 1}", fmt(d)] for i, d in enumerate(tenths)]
    if kv:
        rows += [["kv_at_rise_min", fmt(min(kv), 6)],
                 ["kv_at_rise_median", fmt(statistics.median(kv), 6)],
                 ["kv_at_rise_max", fmt(max(kv), 6)]]
    return [[engine, "preemptions", stat, value] for stat, value in rows]


def preemption_counts(le: dict[float, float], total: float, weighted: float) -> list[Row]:
    """[stat, value]: requests with 0..5 preemptions, or why they cannot be told apart."""
    missing = [edge for edge in (1, *SINGLE) if edge not in le]
    if missing:
        edges = ", ".join(fmt(edge) for edge in sorted(le))
        return [["not_reconstructed", f"no bucket le={missing[0]} (buckets {edges})"]]
    if le[5] != total:
        return [["not_reconstructed", f"{fmt(total - le[5])} requests preempted more than 5 "
                 "times"]]
    n = {k: le[k] - le[k - 1] for k in SINGLE}
    n[1] = weighted - sum(k * n[k] for k in SINGLE)
    n[0] = le[1] - n[1]
    if min(n.values()) < 0:
        return [["not_reconstructed", "_sum and the buckets give a negative count"]]
    return [["requests", fmt(total)], *([f"requests_with_{k}", fmt(n[k])] for k in range(6))]


def num_preemption_rows(window: Phase, series: Series) -> list[Row]:
    sums = per_engine(series, NUM_PREEMPT + "_sum")
    counts = per_engine(series, NUM_PREEMPT + "_count")
    buckets = grouped(series, NUM_PREEMPT + "_bucket", ("engine", "le"))
    rows: list[Row] = []
    for engine in sorted(sums.keys() & counts.keys()):
        total = change(counts[engine], window.start, window.end)
        weighted = change(sums[engine], window.start, window.end)
        if total is None or weighted is None:
            continue
        le: dict[float, float] = {}
        for (e, edge), samples in buckets.items():
            value = change(samples, window.start, window.end)
            if e == engine and edge != "+Inf" and value is not None:
                le[float(edge)] = value
        rows += [[engine, "request_num_preemptions", *row]
                 for row in preemption_counts(le, total, weighted)]
    return rows


def level_windows(phases: Sequence[Phase]) -> list[Phase]:
    """Per level, from the start of its load phase to the end of its idle phase."""
    idle = {p.level: p for p in phases if p.name == "idle" and p.level}
    return [Phase("load+idle", p.level, p.start, idle[p.level].end)
            for p in phases if p.name == "load" and p.level in idle]


def main() -> None:
    run_dir, out = arguments("Server /metrics per phase.", "server_phases.csv")
    path, phases = find(run_dir, "metrics/metrics.csv"), read_phases(run_dir)
    if path is None or not phases:
        no_data("needs metrics/metrics.csv and rows in metrics/phases.csv")
        return
    series = read_long(path, wanted)
    cut = interrupted_load(run_dir, phases, max(s[-1][0] for s in series.values()))
    phases += [cut] if cut else []
    (blocks, reasons), waves = local_blocks(run_dir), first_waves(run_dir)
    waiting = grouped(series, WAITING, ()).get((), [])
    preempt = per_engine(series, PREEMPT)
    preempt_all = grouped(series, PREEMPT, ()).get(())
    kv_at = {engine: dict(samples) for engine, samples in per_engine(series, KV).items()}
    windows = counter_windows(phases, phase_edges(series))
    rows = block_rows(blocks, reasons, metrics_blocks(run_dir))
    for phase, window in zip(phases, windows):
        found = [["all", "window", "interrupted", "1"]] if phase is cut else []
        found += (time_rows(window, series) + kv_rows(phase, series, blocks)
                  + spec_rows(window, series)
                  + waiting_rows(phase, waiting, waves.get(phase.level)))
        for engine, samples in sorted(preempt.items()):
            found += preempt_rows(phase, engine, samples, kv_at.get(engine, {}))
        if preempt_all:
            found += preempt_rows(phase, "all", preempt_all, {})
        rows += [[phase.name, phase.level, *row] for row in found]
    for window in level_windows(windows):
        found = time_rows(window, series) + num_preemption_rows(window, series)
        rows += [[window.name, window.level, *row] for row in found]
    write_table(out, [f"source: bench/analyze/server_phases.py; {path.name}, "
                      "metrics/phases.csv, metrics/metrics_at_start.txt, metrics/requests.csv",
                      "counter changes over runfiles.counter_windows (sampler.edge ticks); "
                      "load+idle: from the level's load window start to its idle window end",
                      "kv pages: summed over all KV cache groups, with the engine's own block "
                      "count from logs/server.log; engine all: over all engines",
                      "window interrupted: a load phase left open by a stop, from the level's "
                      "first send to the last metrics.csv sample"], FIELDS, rows)


if __name__ == "__main__":
    main()
