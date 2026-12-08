"""Server /metrics per phase (KV pages, preemptions, request times); each first wave over time.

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
                     (vllm/v1/spec_decode/metrics.py:120-130); also draft_tokens_per_draft =
                     draft tokens / drafts (the K a dynamic schedule used on average),
                     verified_acceptance_rate = accepted / verified tokens (adaptive
                     verification checks fewer than were drafted) and acceptance_rate_pos<p>
                     = accepted at position p / drafts, as vLLM 0.35.0 logs it
                     (v1/spec_decode/metrics.py:132-134)
  waiting            engine "all", num_requests_waiting summed over engines per sample:
                     peak, peak_at_s (from the phase start), samples, samples_gt0,
                     last_gt0_at_s, samples_gt0_after_10s; first_c_send_span_s: the span of
                     the sends of the level's first wave, seq < C (C = the level, warmup
                     included, metrics/requests.csv)
  preemptions        per engine, vllm:num_preemptions_total: rising_samples, delta,
                     first_rise_at_s, last_rise_at_s (from the phase start),
                     delta_third_1..3, delta_d1..delta_d10 (tenths), and
                     kv_at_rise_min / median / max: the same engine's kv_cache_usage_perc in
                     the samples where it rose. Engine "all": the counter summed over engines
                     at each sample, without kv_at_rise
  running            load phases only; per engine and summed over engines ("all") per
                     sample: peak (the first sample with the most), peak_at_s (from the phase
                     start), and in that sample waiting_at_peak, preemptions_at_peak (the
                     counter's change from the phase start) and, per engine, kv_at_peak;
                     median, over the samples of the phase
  waiting            load phases only, per engine and "all": median, over the samples of the
                     phase
  request_num_preemptions  per engine, the finished requests by how often each was preempted,
                     from vllm:request_num_preemptions: requests (change of _count) and
                     requests_with_0..5. vLLM f31448d keeps the buckets 1, 2, 3, 4, 5, 10, 20
                     (vllm/v1/metrics/buckets.py:128-133): le=1 holds 0 and 1 together, and
                     2..5 one value each. So n2..n5 are bucket differences, n1 = change of _sum
                     - 2 n2 - 3 n3 - 4 n4 - 5 n5 and n0 = le_1 - n1. This holds only when le_5
                     equals _count (no request preempted more than 5 times); otherwise, or
                     without those buckets, one row not_reconstructed says why.

first_wave.csv, beside --out, per load level (the interrupted one included): the first request
of every worker (warmup included) from metrics/requests.csv against the /metrics samples, all
times in seconds from the level's first send. Rows with t_s are the samples from the first send
to the end of the load phase: first_tokens count (first requests with a first token by then,
engine all), running and waiting value (per engine and summed, all), kv_cache_usage value (per
engine) and mean (all: over the engines, at a sample every engine has) and preemptions delta
(the counter summed over engines, change from the first send).
Rows without t_s sum up the level:
  first_wave         requests, with_first_token, send_span_s (first to last send);
                     ttft_jump_rank k, ttft_before_jump_s, ttft_after_jump_s: the largest step
                     between neighbours of the TTFTs sorted, between the k-th and k+1-th;
                     first_token_before_jump_s, the last first token of those k, and
                     first_token_after_jump_s, the first of the rest; ttft_max_s;
                     first_end_s, the first request of the level (any) to end
  plateau            the longest run of consecutive samples with the same running on every
                     engine and the same waiting summed: start_s, end_s, samples; running,
                     waiting_min / max and kv_min / max per engine; running and waiting, all
requests.csv has a row only for a request that ended. A level with fewer first requests than
clients (a stopped run) has one first_wave not_computed row instead of the rows that need all of
them (send span, TTFT, first_tokens), and its times count from the first send in the file.
The pod ran vLLM f247de72; f31448d is a public commit. No verdict.

Usage: python3 bench/analyze/server_phases.py --run-dir DIR [--out FILE]
"""

import bisect
import math
import re
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from runfiles import (EDGE, Phase, Samples, Series, arguments, change, counter_windows, find,
                      fmt, grouped, inside, interrupted_load, labels, no_data,
                      open_text, phase_edges, read_header, read_long, read_phases, read_rows,
                      write_table)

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
WAVE_FIELDS = ("level", "t_s", "engine", "quantity", "stat", "value")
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
    accepted_at: dict[str, list[tuple[int, float]]] = {}  # per engine: (position, delta)
    for metric in sorted({m for m, _ in series if m.startswith(SPEC)}):
        counter = metric.removeprefix(SPEC).removesuffix("_total")
        for (engine, position), samples in sorted(
                grouped(series, metric, ("engine", "position")).items()):
            delta = change(samples, phase.start, phase.end)
            name = f"delta_pos{position}" if position else "delta"
            rows.append([engine, f"spec_decode_{counter}", name, fmt(delta)])
            if delta is not None and not position:
                totals[(engine, counter)] = delta
            if delta is not None and position and counter == "num_accepted_tokens_per_pos":
                accepted_at.setdefault(engine, []).append((int(position), delta))
    for engine in sorted({e for e, _ in totals}):
        draft = totals.get((engine, "num_draft_tokens"))
        accepted = totals.get((engine, "num_accepted_tokens"))
        drafts = totals.get((engine, "num_drafts"))
        if accepted is not None and draft:
            rows.append([engine, "spec_decode", "acceptance_rate", fmt(accepted / draft, 6)])
        if accepted is not None and drafts:
            rows.append([engine, "spec_decode", "mean_acceptance_length",
                         fmt(1 + accepted / drafts, 6)])
        if draft is not None and drafts:
            rows.append([engine, "spec_decode", "draft_tokens_per_draft", fmt(draft / drafts, 6)])
        verified = totals.get((engine, "num_verified_tokens"))
        if accepted is not None and verified:
            rows.append([engine, "spec_decode", "verified_acceptance_rate",
                         fmt(accepted / verified, 6)])
        if drafts:
            at = sorted(accepted_at.get(engine, []))
            rows += [[engine, "spec_decode", f"acceptance_rate_pos{position}",
                      fmt(delta / drafts, 6)] for position, delta in at]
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
            ["first_rise_at_s", fmt(rises[0][0] - phase.start, 3) if rises else ""],
            ["last_rise_at_s", fmt(rises[-1][0] - phase.start, 3) if rises else ""]]
    rows += [[f"delta_third_{i + 1}", fmt(d)] for i, d in enumerate(thirds)]
    rows += [[f"delta_d{i + 1}", fmt(d)] for i, d in enumerate(tenths)]
    if kv:
        rows += [["kv_at_rise_min", fmt(min(kv), 6)],
                 ["kv_at_rise_median", fmt(statistics.median(kv), 6)],
                 ["kv_at_rise_max", fmt(max(kv), 6)]]
    return [[engine, "preemptions", stat, value] for stat, value in rows]


def running_rows(phase: Phase, engine: str, running: Samples, waiting: Samples,
                 preempt: Samples | None, kv: Mapping[float, float] | None) -> list[Row]:
    """The first sample of the phase with the most running requests, and the queue, the
    preemptions since the phase start and the KV usage in that same sample."""
    points = inside(running, phase.start, phase.end)
    if not points:
        return []
    t, peak = max(points, key=lambda p: p[1])
    rows = [["peak", fmt(peak)], ["peak_at_s", fmt(t - phase.start, 3)],
            ["waiting_at_peak", fmt(dict(waiting).get(t))]]
    if preempt:
        rows.append(["preemptions_at_peak", fmt(change(preempt, phase.start, t))])
    if kv is not None:
        rows.append(["kv_at_peak", fmt(kv.get(t), 6)])
    return [[engine, "running", stat, value] for stat, value in rows]


def median_row(phase: Phase, engine: str, quantity: str, samples: Samples) -> list[Row]:
    """The median of a gauge over the samples inside the phase."""
    points = inside(samples, phase.start, phase.end)
    if not points:
        return []
    return [[engine, quantity, "median", fmt(statistics.median(v for _, v in points))]]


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


@dataclass
class Wave:
    """One level on the wall clock: the send of each worker's first request, (TTFT, first
    token) of those that got one, and the end of every request of the level that ended."""
    sends: list[float] = field(default_factory=list[float])
    firsts: list[tuple[float, float]] = field(default_factory=list[tuple[float, float]])
    ends: list[float] = field(default_factory=list[float])


@dataclass(frozen=True)
class Gauges:
    """Per engine, running, waiting and KV usage at each sample; the preemption counter
    summed over engines."""
    running: dict[str, dict[float, float]]
    waiting: dict[str, dict[float, float]]
    kv: dict[str, dict[float, float]]
    preempt: Samples


def read_waves(run_dir: Path) -> dict[str, Wave]:
    """Per level, its Wave from metrics/requests.csv; a worker's first request is its first
    send of the level."""
    path = find(run_dir, "metrics/requests.csv")
    if path is None:
        return {}
    header = read_header(path)
    offset = float(header["wall_anchor_unix"]) - float(header["monotonic_anchor"])
    waves: dict[str, Wave] = {}
    first: dict[tuple[str, str], dict[str, str]] = {}
    for r in read_rows(path):
        if not (r["level"].isdigit() and r["t_send"]):
            continue
        wave = waves.setdefault(r["level"], Wave())
        if r["t_end"]:
            wave.ends.append(float(r["t_end"]) + offset)
        key = (r["level"], r["worker"])
        if key not in first or float(r["t_send"]) < float(first[key]["t_send"]):
            first[key] = r
    for (level, _), r in first.items():
        wave = waves[level]
        wave.sends.append(float(r["t_send"]) + offset)
        if r["t_first_content"] and r["ttft_ms"]:
            wave.firsts.append((float(r["ttft_ms"]) / 1000, float(r["t_first_content"]) + offset))
    return waves


def largest_step(values: Sequence[float]) -> int:
    """k where values[k] - values[k - 1] is the largest step of the sorted values."""
    return max(range(1, len(values)), key=lambda k: values[k] - values[k - 1])


def wave_rows(level: str, wave: Wave, zero: float) -> list[Row]:
    """[t_s, engine, quantity, stat, value] summing up the first requests of the level."""
    rows = [["requests", str(len(wave.sends))], ["with_first_token", str(len(wave.firsts))]]
    if len(wave.sends) < int(level):
        rows.append(["not_computed", f"{len(wave.sends)} of {level} first requests in "
                     "metrics/requests.csv, which has a row only for a request that ended; "
                     "times count from the first send in the file"])
    else:
        rows.append(["send_span_s", fmt(max(wave.sends) - min(wave.sends), 6)])
        firsts = sorted(wave.firsts)
        if len(firsts) > 1:
            k = largest_step([ttft for ttft, _ in firsts])
            rows += [["ttft_jump_rank", str(k)],
                     ["ttft_before_jump_s", fmt(firsts[k - 1][0], 6)],
                     ["ttft_after_jump_s", fmt(firsts[k][0], 6)],
                     ["first_token_before_jump_s",
                      fmt(max(t for _, t in firsts[:k]) - zero, 6)],
                     ["first_token_after_jump_s", fmt(min(t for _, t in firsts[k:]) - zero, 6)]]
        if firsts:
            rows.append(["ttft_max_s", fmt(firsts[-1][0], 6)])
    if wave.ends:
        rows.append(["first_end_s", fmt(min(wave.ends) - zero, 6)])
    return [["", "all", "first_wave", stat, value] for stat, value in rows]


def plateau_rows(times: Sequence[float], gauges: Gauges, zero: float) -> list[Row]:
    """The longest run of consecutive samples with the same running on every engine and the
    same waiting summed over engines (the first of equal runs)."""
    engines = sorted(gauges.running)

    def state(t: float) -> tuple[tuple[float, ...], float]:
        return (tuple(gauges.running[e][t] for e in engines),
                sum(gauges.waiting[e][t] for e in engines))

    best, start = (0, 0), 0
    for k in range(1, len(times) + 1):
        if k == len(times) or state(times[k]) != state(times[start]):
            best = max(best, (k - start, -start))
            start = k
    run = times[-best[1]:-best[1] + best[0]]
    if not run:
        return []
    rows = [["all", "start_s", fmt(run[0] - zero, 3)], ["all", "end_s", fmt(run[-1] - zero, 3)],
            ["all", "samples", str(len(run))]]
    for e in engines:
        queue = [gauges.waiting[e][t] for t in run]
        rows += [[e, "running", fmt(gauges.running[e][run[0]])],
                 [e, "waiting_min", fmt(min(queue))], [e, "waiting_max", fmt(max(queue))]]
        kv = [gauges.kv[e][t] for t in run if t in gauges.kv.get(e, {})]
        if kv:
            rows += [[e, "kv_min", fmt(min(kv), 6)], [e, "kv_max", fmt(max(kv), 6)]]
    rows += [["all", "running", fmt(sum(gauges.running[e][run[0]] for e in engines))],
             ["all", "waiting", fmt(state(run[0])[1])]]
    return [["", engine, "plateau", stat, value] for engine, stat, value in rows]


def sample_rows(wave: Wave, complete: bool, times: Sequence[float], gauges: Gauges,
                zero: float) -> list[Row]:
    """Per sample: first requests with a first token by then, running, waiting, KV usage (and
    its mean over the engines when every engine has it) and preemptions since the first send."""
    engines = sorted(gauges.running)
    tokens = sorted(t for _, t in wave.firsts)
    rows: list[Row] = []
    for t in times:
        at = fmt(t - zero, 3)
        if complete:
            rows.append([at, "all", "first_tokens", "count",
                         str(bisect.bisect_right(tokens, t))])
        for name, values in (("running", gauges.running), ("waiting", gauges.waiting)):
            rows += [[at, e, name, "value", fmt(values[e][t])] for e in engines]
            rows.append([at, "all", name, "value", fmt(sum(values[e][t] for e in engines))])
        usage = {e: gauges.kv[e][t] for e in engines if t in gauges.kv.get(e, {})}
        rows += [[at, e, "kv_cache_usage", "value", fmt(v, 6)] for e, v in usage.items()]
        if usage and len(usage) == len(engines):
            rows.append([at, "all", "kv_cache_usage", "mean",
                         fmt(statistics.fmean(usage.values()), 6)])
        if gauges.preempt:
            rows.append([at, "all", "preemptions", "delta",
                         fmt(change(gauges.preempt, zero, t))])
    return rows


def first_wave_rows(phase: Phase, wave: Wave, gauges: Gauges) -> list[Row]:
    """The rows of one load level for first_wave.csv: its sum-up, then its samples from the
    first send to the end of the phase (those where every engine has running and waiting)."""
    zero = min(wave.sends)
    engines = sorted(gauges.running)
    times = sorted(t for t in gauges.running[engines[0]] if zero <= t <= phase.end
                   and all(t in gauges.running[e] and t in gauges.waiting.get(e, {})
                           for e in engines)) if engines else []
    complete = len(wave.sends) >= int(phase.level)
    rows = (wave_rows(phase.level, wave, zero) + plateau_rows(times, gauges, zero)
            + sample_rows(wave, complete, times, gauges, zero))
    return [[phase.level, *row] for row in rows]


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
    running = per_engine(series, RUNNING)
    running_all = grouped(series, RUNNING, ()).get((), [])
    waiting_at = per_engine(series, WAITING)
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
        if phase.name == "load":
            for engine, samples in sorted(running.items()):
                found += running_rows(phase, engine, samples, waiting_at.get(engine, []),
                                      preempt.get(engine), kv_at.get(engine, {}))
            found += running_rows(phase, "all", running_all, waiting, preempt_all, None)
            for quantity, by_engine, summed in (("running", running, running_all),
                                                ("waiting", waiting_at, waiting)):
                for engine, samples in [*sorted(by_engine.items()), ("all", summed)]:
                    found += median_row(phase, engine, quantity, samples)
        rows += [[phase.name, phase.level, *row] for row in found]
    for window in level_windows(windows):
        found = time_rows(window, series) + num_preemption_rows(window, series)
        rows += [[window.name, window.level, *row] for row in found]
    gauges = Gauges({e: dict(s) for e, s in running.items()},
                    {e: dict(s) for e, s in waiting_at.items()}, kv_at, preempt_all or [])
    first = read_waves(run_dir)
    wave_out = out.with_name("first_wave.csv")
    wave = [row for phase in phases if phase.name == "load" and phase.level in first
            for row in first_wave_rows(phase, first[phase.level], gauges)]
    for target in (out, wave_out) if wave else (out,):
        if target.exists():
            raise SystemExit(f"{target} exists; not overwritten")
    write_table(out, [f"source: bench/analyze/server_phases.py; {path.name}, "
                      "metrics/phases.csv, metrics/metrics_at_start.txt, metrics/requests.csv",
                      "counter changes over runfiles.counter_windows (sampler.edge ticks); "
                      "load+idle: from the level's load window start to its idle window end",
                      "kv pages: summed over all KV cache groups, with the engine's own block "
                      "count from logs/server.log; engine all: over all engines",
                      "window interrupted: a load phase left open by a stop, from the level's "
                      "first send to the last metrics.csv sample"], FIELDS, rows)
    if not wave:
        no_data("first_wave.csv needs a load level's requests in metrics/requests.csv")
        return
    write_table(wave_out, ["source: bench/analyze/server_phases.py; metrics/requests.csv, "
                           f"{path.name}, metrics/phases.csv",
                           "first request: each worker's first send of the level, warmup "
                           "included; t_s and every _s value: seconds from the level's first "
                           "send",
                           "rows with t_s: /metrics samples from the first send to the end of "
                           "the load phase; rows without: the level summed up"],
                WAVE_FIELDS, wave)


if __name__ == "__main__":
    main()
