"""Break the profiled steps of a run into kernel classes and collectives, per rank and per step.

Reads profile/traces/<rank>.<id>.pt.trace.json.gz (one torch profiler trace per rank), as a
stream of events; only kernels, CUDA runtime and driver calls and the
execute_context_N(t)_generation_M(t) annotations are kept, no call tree. ts is in µs on one
clock for all ranks of the pod.
A step on the GPU is the gpu_user_annotation pieces of one External id (a long piece on the
main stream, short ones on others, and sometimes a short one just after): from the first start
to the last end. The kernels between two annotated steps form one unannotated step. Kernel
classes, by name, first match wins (patterns in the CSV comment): collective, moe_gemm,
moe_other, attention, other.
summary/profiler_summary.csv, per rank (rank, stat, value):
  cpu_steps, gpu_steps, unannotated_steps, window_start_us, window_end_us
  step_ms_sum, step_ms_median     annotated steps on the GPU
  <class>_ms                      kernel time inside annotated steps
  busy_ms                         union of kernel intervals inside annotated steps
  idle_in_steps_ms                step_ms_sum - busy_ms
  gap_between_steps_ms            GPU time between consecutive steps, annotated or not
  unannotated_ms                  span of the unannotated steps
  top_<class>_<i>                 the class's largest kernels, "<ms> <name>"
and over the pairs annotated on every rank (rank "all"; a pair's tokens and gpu_dur_ms are
the largest of its ranks, tokens = context + generation): pairs_complete, then each group as
n, gpu_dur_ms_min and gpu_dur_ms_max:
  pairs_tokens_le_<S>, pairs_tokens_gt_<S>   S = max_cudagraph_capture_size of
                  --compilation-config in config/server_argv.txt, its own row; without it
                  that row says "not found" and these two groups are left out
  pairs_prefill_ranks_<k>                    k ranks with context tokens, 0 to the rank count
summary/profiler_steps.csv (beside it), one row per step and rank: pair (the step of the first
rank it is matched to: the nearest start, at most half that step's length away, inside the
window every rank covers; empty otherwise), annotated, the request and token counts of the
annotation, gpu_start_us, gpu_end_us, gpu_dur_ms; from the CPU annotation of the step (the
user_annotation with the same External id): cpu_dur_ms, and among the CUDA runtime and driver
calls of its thread inside it graph_launches (cudaGraphLaunch), kernel_launches (calls named
exactly cudaLaunchKernel, not the Ex variants) and kernel_sum_ms (the summed time of the
kernels with the correlation of one of those calls; copies and memsets not counted), empty
for an unannotated step; and per collective name (AllGatherV, AllGather, ReduceScatter,
AllReduce, ...) its first start, last end, summed time and count in the step. A kernel's time
is not pure waiting: start and end show where it sat.
summary/profiler_pairs.csv (beside it), one row per pair annotated on every rank: pair,
tokens_max and gpu_dur_ms_max (the largest of its ranks), prefill_ranks. No verdict.

Usage: python3 bench/analyze/profiler_summary.py --run-dir DIR [--out FILE]
"""

import bisect
import gzip
import json
import re
import statistics
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from runfiles import arguments, flag, fmt, no_data, server_argv, write_table

STEP = re.compile(r"^execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)$")
CLASSES = (
    ("collective", re.compile(r"^ncclDevKernel_|allreduce|all_reduce|cross_device_reduce",
                              re.IGNORECASE)),
    ("moe_gemm", re.compile(r"fused_moe_kernel|fp8_blockscale_gemm|moe_gemm|grouped_gemm",
                            re.IGNORECASE)),
    ("moe_other", re.compile(r"moe|topkgating|cutlass_kernels::finalize|expandinputrows",
                             re.IGNORECASE)),
    ("attention", re.compile(r"gated_delta|gdn|_qsa_|fmha|flash_?attn|attention|causal_conv",
                             re.IGNORECASE)),
)
NCCL = re.compile(r"^ncclDevKernel_([A-Za-z]+?)_")
OTHER_COLLECTIVES = (("multimem_all_reduce", "MultimemAllReduce"),
                     ("trtllm_mnnvl_allreduce", "FlashInferAllReduce"),
                     ("cross_device_reduce", "CustomAllReduce"))
TOP = 5
CAPTURE_SIZE = re.compile(r'"max_cudagraph_capture_size"\s*:\s*(\d+)')
CALLS = ("cuda_runtime", "cuda_driver")
Kernel = tuple[float, float, str]  # start µs, duration µs, name
Piece = tuple[float, float, str, int]  # start µs, duration µs, annotation, External id
Annotation = tuple[float, float, str, int]  # start µs, duration µs, thread, External id
Call = tuple[float, str, int]  # start µs, name, correlation


@dataclass
class Step:
    start: float
    end: float
    name: str  # the annotation; "" for an unannotated step
    kernels: list[Kernel] = field(default_factory=lambda: [])
    external_id: int | None = None  # shared with the step's CPU annotation


@dataclass(frozen=True)
class Launches:
    """The CPU side of one annotated step: its length, its launches, its kernels' time."""
    cpu_ms: float
    graph: int
    kernel: int
    kernel_ms: float


@dataclass
class Rank:
    name: str
    cpu_steps: int
    steps: list[Step]
    kernels: list[Kernel]
    launches: dict[int, Launches]  # by External id


def events(path: Path) -> Iterator[dict[str, Any]]:
    """The objects of the trace's traceEvents array, decoded one at a time."""
    decoder = json.JSONDecoder()
    with gzip.open(path, "rt") as handle:
        buffer = ""
        while '"traceEvents"' not in buffer:
            chunk = handle.read(1 << 16)
            if not chunk:
                return
            buffer += chunk
        buffer = buffer[buffer.index("[", buffer.index('"traceEvents"')) + 1:]
        pos = 0
        while True:
            while True:
                while pos < len(buffer) and buffer[pos] in " \t\r\n,":
                    pos += 1
                if pos < len(buffer) and buffer[pos] == "]":
                    return
                try:
                    event, pos = decoder.raw_decode(buffer, pos)
                    break
                except json.JSONDecodeError:
                    chunk = handle.read(1 << 20)
                    if not chunk:
                        return
                    buffer, pos = buffer[pos:] + chunk, 0
            yield event
            if pos > 1 << 20:
                buffer, pos = buffer[pos:], 0


def read_rank(path: Path) -> Rank:
    kernels: list[Kernel] = []
    pieces: list[Piece] = []
    annotations: list[Annotation] = []
    calls: dict[str, list[Call]] = {}
    kernel_us: dict[int, float] = {}
    for event in events(path):
        kind, name = event.get("cat"), str(event.get("name", ""))
        args: dict[str, Any] = event.get("args", {})
        start, duration = float(event.get("ts", 0)), float(event.get("dur", 0))
        if kind == "kernel":
            kernels.append((start, duration, name))
            if "correlation" in args:
                correlation = int(args["correlation"])
                kernel_us[correlation] = kernel_us.get(correlation, 0.0) + duration
        elif kind in CALLS:
            calls.setdefault(str(event.get("tid")), []).append(
                (start, name, int(args.get("correlation", -1))))
        elif kind == "gpu_user_annotation" and STEP.match(name):
            pieces.append((start, duration, name, int(args.get("External id", -1))))
        elif kind == "user_annotation" and STEP.match(name):
            annotations.append((start, duration, str(event.get("tid")),
                                int(args.get("External id", -1))))
    kernels.sort()
    return Rank(path.name.split(".")[0], len(annotations), gpu_steps(sorted(pieces), kernels),
                kernels, launches(annotations, calls, kernel_us))


def launches(annotations: Sequence[Annotation], calls: dict[str, list[Call]],
             kernel_us: dict[int, float]) -> dict[int, Launches]:
    """Per CPU annotation, the calls of its thread that start inside it and the kernels they
    launched, found by correlation."""
    starts: dict[str, list[float]] = {}
    for thread, ordered in calls.items():
        ordered.sort()
        starts[thread] = [call[0] for call in ordered]
    found: dict[int, Launches] = {}
    for start, duration, thread, external_id in annotations:
        times = starts.get(thread, [])
        inside = calls.get(thread, [])[bisect.bisect_left(times, start):
                                       bisect.bisect_right(times, start + duration)]
        names = [name for _, name, _ in inside]
        correlations = {correlation for _, _, correlation in inside}
        found[external_id] = Launches(
            duration / 1000, names.count("cudaGraphLaunch"), names.count("cudaLaunchKernel"),
            sum(kernel_us.get(c, 0.0) for c in correlations) / 1000)
    return found


def gpu_steps(pieces: Sequence[Piece], kernels: Sequence[Kernel]) -> list[Step]:
    """Annotated steps from the pieces of one External id, then unannotated ones from the
    kernels between them, each with its kernels."""
    by_id: dict[int, Step] = {}
    for start, duration, name, external_id in pieces:
        step = by_id.setdefault(external_id, Step(start, start + duration, name,
                                                  external_id=external_id))
        step.end = max(step.end, start + duration)
    annotated = sorted(by_id.values(), key=lambda step: step.start)
    steps: list[Step] = []
    loose: list[Kernel] = []
    index = 0
    for step in annotated:
        while index < len(kernels) and kernels[index][0] < step.start:
            loose.append(kernels[index])
            index += 1
        if loose:
            steps.append(Step(loose[0][0], max(k[0] + k[1] for k in loose), "", loose))
            loose = []
        while index < len(kernels) and kernels[index][0] <= step.end:
            step.kernels.append(kernels[index])
            index += 1
        steps.append(step)
    rest = list(kernels[index:])
    if rest:
        steps.append(Step(rest[0][0], max(k[0] + k[1] for k in rest), "", rest))
    return steps


def kernel_class(name: str) -> str:
    return next((c for c, pattern in CLASSES if pattern.search(name)), "other")


def collective(name: str) -> str | None:
    match = NCCL.match(name)
    if match:
        return match[1]
    return next((label for part, label in OTHER_COLLECTIVES if part in name), None)


def busy_us(kernels: Sequence[Kernel], start: float, end: float) -> float:
    """The union of the kernels' intervals, clipped to [start, end]."""
    total, reach = 0.0, start
    for k_start, duration, _ in kernels:
        a, b = max(k_start, reach), min(k_start + duration, end)
        if b > a:
            total += b - a
            reach = b
    return total


def summary_rows(rank: Rank) -> list[list[str]]:
    annotated = [s for s in rank.steps if s.name]
    loose = [s for s in rank.steps if not s.name]
    spans = [(s.end - s.start) / 1000 for s in annotated]
    by_class: dict[str, float] = {}
    by_name: dict[tuple[str, str], float] = {}
    busy = 0.0
    for step in annotated:
        busy += busy_us(step.kernels, step.start, step.end)
        for _, duration, name in step.kernels:
            kind = kernel_class(name)
            by_class[kind] = by_class.get(kind, 0.0) + duration
            by_name[(kind, name)] = by_name.get((kind, name), 0.0) + duration
    gaps = sum(max(0.0, b.start - a.end) for a, b in zip(rank.steps, rank.steps[1:]))
    stats = [("cpu_steps", str(rank.cpu_steps)), ("gpu_steps", str(len(annotated))),
             ("unannotated_steps", str(len(loose))),
             ("window_start_us", fmt(rank.kernels[0][0], 3) if rank.kernels else ""),
             ("window_end_us", fmt(max(k[0] + k[1] for k in rank.kernels), 3)
              if rank.kernels else ""),
             ("step_ms_sum", fmt(sum(spans), 3)),
             ("step_ms_median", fmt(statistics.median(spans), 3) if spans else "")]
    stats += [(f"{kind}_ms", fmt(by_class.get(kind, 0.0) / 1000, 3))
              for kind in (*(c for c, _ in CLASSES), "other")]
    stats += [("busy_ms", fmt(busy / 1000, 3)),
              ("idle_in_steps_ms", fmt(sum(spans) - busy / 1000, 3)),
              ("gap_between_steps_ms", fmt(gaps / 1000, 3)),
              ("unannotated_ms", fmt(sum(s.end - s.start for s in loose) / 1000, 3))]
    for kind in (*(c for c, _ in CLASSES), "other"):
        top = sorted(((us, name) for (c, name), us in by_name.items() if c == kind),
                     reverse=True)[:TOP]
        stats += [(f"top_{kind}_{i + 1}", f"{us / 1000:.3f} {name}")
                  for i, (us, name) in enumerate(top)]
    return [[rank.name, stat, value] for stat, value in stats]


def capture_limit(run_dir: Path) -> int | None:
    """max_cudagraph_capture_size of the server's --compilation-config, if it gives one."""
    found = CAPTURE_SIZE.search(flag(server_argv(run_dir), "--compilation-config") or "")
    return int(found[1]) if found else None


def complete_pairs(ranks: Sequence[Rank], matched: dict[tuple[int, int], int]
                   ) -> list[tuple[int, int, int, float]]:
    """Pairs annotated on every rank, by pair: (pair, most tokens on one rank, ranks with
    context tokens, the largest gpu_dur_ms)."""
    steps: dict[int, dict[int, Step]] = {}
    for (r, i), j in matched.items():
        steps.setdefault(j, {})[r] = ranks[r].steps[i]
    found: list[tuple[int, int, int, float]] = []
    for j, by_rank in sorted(steps.items()):
        counts = [STEP.match(s.name) for s in by_rank.values()]
        known = [c for c in counts if c]
        if len(known) < len(ranks):
            continue
        tokens = max(int(c[2]) + int(c[4]) for c in known)
        prefill = sum(1 for c in known if int(c[2]) > 0)
        duration = max(s.end - s.start for s in by_rank.values()) / 1000
        found.append((j, tokens, prefill, duration))
    return found


def pair_rows(complete: Sequence[tuple[int, int, int, float]],
              ranks: int, limit: int | None) -> list[list[str]]:
    """The complete pairs grouped by the most tokens on one rank against the capture limit
    and by the number of ranks with context tokens: n and gpu_dur_ms range."""
    found = [(tokens, prefill, duration) for _, tokens, prefill, duration in complete]
    rows = [["all", "pairs_complete", str(len(found))]]
    groups: list[tuple[str, list[float]]] = []
    if limit is None:
        rows.append(["all", "max_cudagraph_capture_size", "not found"])
    else:
        rows.append(["all", "max_cudagraph_capture_size", str(limit)])
        groups += [(f"pairs_tokens_le_{limit}", [d for t, _, d in found if t <= limit]),
                   (f"pairs_tokens_gt_{limit}", [d for t, _, d in found if t > limit])]
    groups += [(f"pairs_prefill_ranks_{k}", [d for _, p, d in found if p == k])
               for k in range(ranks + 1)]
    for name, durations in groups:
        rows += [["all", f"{name}_n", str(len(durations))],
                 ["all", f"{name}_gpu_dur_ms_min", fmt(min(durations), 3) if durations else ""],
                 ["all", f"{name}_gpu_dur_ms_max", fmt(max(durations), 3) if durations else ""]]
    return rows


def pairs(ranks: Sequence[Rank]) -> dict[tuple[int, int], int]:
    """(rank index, step index) -> index of the first rank's step it is matched to."""
    ends = [max(s.end for s in r.steps) for r in ranks if r.steps]
    starts = [min(s.start for s in r.steps) for r in ranks if r.steps]
    if not ends or not ranks[0].steps:
        return {}
    low, high = max(starts), min(ends)
    reference = ranks[0].steps
    ref_starts = [s.start for s in reference]
    matched: dict[tuple[int, int], int] = {}
    for r, rank in enumerate(ranks):
        used: set[int] = set()
        for i, step in enumerate(rank.steps):
            if not low <= step.start <= high:
                continue
            j = nearest(ref_starts, step.start)
            ref = reference[j]
            if j not in used and abs(ref.start - step.start) <= (ref.end - ref.start) / 2:
                matched[(r, i)] = j
                used.add(j)
    return matched


def nearest(sorted_values: Sequence[float], value: float) -> int:
    index = bisect.bisect_left(sorted_values, value)
    candidates = [i for i in (index - 1, index) if 0 <= i < len(sorted_values)]
    return min(candidates, key=lambda i: abs(sorted_values[i] - value))


def step_rows(ranks: Sequence[Rank], matched: dict[tuple[int, int], int]
              ) -> tuple[list[str], list[list[str]]]:
    names = sorted({c for r in ranks for s in r.steps for _, _, n in s.kernels
                    if (c := collective(n))})
    fields = ["pair", "rank", "annotated", "context_reqs", "context_tokens", "generation_reqs",
              "generation_tokens", "gpu_start_us", "gpu_end_us", "gpu_dur_ms", "cpu_dur_ms",
              "graph_launches", "kernel_launches", "kernel_sum_ms"]
    fields += [f"{n}_{stat}" for n in names
               for stat in ("first_start_us", "last_end_us", "sum_ms", "n")]
    rows: list[list[str]] = []
    for r, rank in enumerate(ranks):
        for i, step in enumerate(rank.steps):
            counts = STEP.match(step.name)
            pair = matched.get((r, i))
            row = ["" if pair is None else str(pair), rank.name, "1" if counts else "0",
                   *(counts.groups() if counts else ("", "", "", "")),
                   fmt(step.start, 3), fmt(step.end, 3), fmt((step.end - step.start) / 1000, 3),
                   *launch_fields(rank, step)]
            for name in names:
                found = [k for k in step.kernels if collective(k[2]) == name]
                row += [fmt(min(k[0] for k in found), 3),
                        fmt(max(k[0] + k[1] for k in found), 3),
                        fmt(sum(k[1] for k in found) / 1000, 3), str(len(found))] if found else [
                            "", "", "", "0"]
            rows.append(row)
    return fields, rows


def launch_fields(rank: Rank, step: Step) -> list[str]:
    found = None if step.external_id is None else rank.launches.get(step.external_id)
    if found is None:
        return ["", "", "", ""]
    return [fmt(found.cpu_ms, 3), str(found.graph), str(found.kernel), fmt(found.kernel_ms, 3)]


def main() -> None:
    run_dir, out = arguments("Profiled steps by kernel class and collective.",
                             "profiler_summary.csv")
    traces = sorted((run_dir / "profile" / "traces").glob("*.pt.trace.json.gz"))
    if not traces:
        no_data("no profile/traces/*.pt.trace.json.gz")
        return
    began = time.monotonic()
    ranks: list[Rank] = []
    for path in traces:
        ranks.append(read_rank(path))
        print(f"read {path.name}: {len(ranks[-1].kernels)} kernels, "
              f"{time.monotonic() - began:.1f} s so far")
    patterns = "; ".join(f"{c}: {p.pattern}" for c, p in CLASSES)
    source = "source: bench/analyze/profiler_summary.py; profile/traces/*.pt.trace.json.gz"
    matched = pairs(ranks)
    complete = complete_pairs(ranks, matched)
    largest = "a pair's tokens and gpu_dur_ms are the largest of its ranks"
    write_table(out, [source + ", config/server_argv.txt",
                      f"classes (first match, else other): {patterns}",
                      f"rank all: pairs annotated on every rank; {largest}"],
                ("rank", "stat", "value"),
                [row for r in ranks for row in summary_rows(r)]
                + pair_rows(complete, len(ranks), capture_limit(run_dir)))
    write_table(out.with_name("profiler_pairs.csv"),
                [source, f"one row per pair annotated on every rank; {largest}; tokens = "
                 "context + generation; prefill_ranks: ranks with context tokens"],
                ("pair", "tokens_max", "prefill_ranks", "gpu_dur_ms_max"),
                [[str(j), str(tokens), str(prefill), fmt(duration, 3)]
                 for j, tokens, prefill, duration in complete])
    fields, rows = step_rows(ranks, matched)
    write_table(out.with_name("profiler_steps.csv"),
                [source, "pair: the first rank's step matched by nearest start; times in µs "
                 "on the pod's clock", "cpu_dur_ms ... kernel_sum_ms: the step's CPU "
                 "annotation, joined by External id; kernel_sum_ms by correlation, kernels "
                 "only"], fields, rows)
    print(f"profiler_summary took {time.monotonic() - began:.1f} s")


if __name__ == "__main__":
    main()
