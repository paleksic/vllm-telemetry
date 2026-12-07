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
A kernel launch is a call named cudaLaunchKernel, cudaLaunchKernelExC, cuLaunchKernelEx or
cuLaunchKernel; a graph launch is cudaGraphLaunch. A kernel's launch call is the one with its
correlation (a kernel replayed in a graph has its cudaGraphLaunch).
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
and (rank "requests") the longest pause of a request with the profiler on against without
it: per level of profile/metrics/requests.csv (the profile load) and the same level of
metrics/requests.csv (the sweep), over the successful measured requests
(summarize.successful_measured): n, completion_tokens_min and _max, max_gap_ms_p50, _p95 and
_max, median_gap_ms_p50 (nearest rank, summarize.percentile), as
<profile|sweep>_level_<C>_<stat>.
summary/profiler_steps.csv (beside it), one row per step and rank:
  pair            the step of the first rank it is matched to: one whose start is at most
                  half its length away; per rank each step on either side is taken once, the
                  same kind (annotated or not) before the other, then the closest first;
                  empty when none is left (a rank's steps while the others ran one long
                  unannotated stretch)
  device          the CUDA device of the rank's kernels, as the trace gives it
  annotated, the request and token counts of the annotation
  gpu_start_us, gpu_end_us, gpu_dur_ms
  busy_ms, idle_ms               union of the step's kernel intervals; gpu_dur_ms - busy_ms
  gaps, longest_gap_us           holes in that union from the step's start to its last
                                 kernel's end (the time after the last kernel is in idle_ms)
  gaps_launched_late, gaps_launched_late_ms   the holes where the next kernel's launch call
                                 began after the hole did (the GPU had nothing queued)
  call_to_kernel_median_us       over the step's kernels with a launch call found, the
                                 median time from the call's start to the kernel's start
  late_gap_median_us, late_call_to_kernel_median_us   over the late holes, the median length
                                 and the median time from the launch call's start to the
                                 next kernel's start
  typical_gap_*                  the late hole whose length is closest to that median (the
                                 first of equals): before_start_us and before_kind of the
                                 kernel whose end began it (kind: a collective's name or
                                 compute), start_us, call_start_us, call_end_us and call (name)
                                 of the next kernel's launch, end_us (the next kernel's start),
                                 after_end_us and after_kind of the next kernel
  graph_kernels                  the step's kernels launched by a cudaGraphLaunch
and from the CPU annotation of the step (the user_annotation with the same External id;
empty for an unannotated step): cpu_start_rel_ms and cpu_end_rel_ms (its start and end less
gpu_start_us), cpu_dur_ms, and among the CUDA runtime and driver calls of its thread inside
it graph_launches, kernel_launches (the four calls above) and kernel_sum_ms (the summed time
of the kernels with the correlation of one of those calls; copies and memsets not counted);
then per collective name (AllGatherV, AllGather, ReduceScatter, AllReduce, ...) its first
start, last end, summed time and count in the step, and, for a pair on every rank with as
many of its kernels on each: lead_ms, summed over its kernels in order, how much earlier
this rank's kernel started than the last rank's, and last_n, how often it started last. A
kernel's time is not pure waiting: start and end show where it sat.
summary/profiler_pairs.csv (beside it), one row per pair annotated on every rank: pair,
tokens_max and gpu_dur_ms_max (the largest of its ranks), prefill_ranks, graph_ranks (ranks
whose CPU annotation has a cudaGraphLaunch). No verdict.
summary/profiler_timeline.csv (beside it), the pairs annotated on every rank with more
tokens than S and the pair annotated on every rank just before each, per rank as intervals
(pair, rank, row, kind, start_us, end_us). Row gpu, kinds: a collective's name (as in
profiler_steps.csv), compute (any other kernel; where kernels overlap a collective wins, the
first by name), launched_late (a hole whose next kernel was launched after it began) and
no_kernel (the rest: no launch call found, after the last kernel); a hole whose next kernel
was already queued is added to the work before it. Row cpu: step (the CPU annotation),
kernel_launch and graph_launch (each call on its thread inside it).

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

from runfiles import arguments, find, flag, fmt, no_data, read_rows, server_argv, write_table
from summarize import percentile, successful_measured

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
KERNEL_LAUNCHES = ("cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernelEx",
                   "cuLaunchKernel")
GRAPH_LAUNCH = "cudaGraphLaunch"
LAUNCHES = (*KERNEL_LAUNCHES, GRAPH_LAUNCH)
TYPICAL = tuple(f"typical_gap_{name}" for name in (
    "before_start_us", "before_kind", "start_us", "call_start_us", "call_end_us", "call",
    "end_us", "after_end_us", "after_kind"))
Kernel = tuple[float, float, str, int]  # start µs, duration µs, name, correlation (-1: none)
Piece = tuple[float, float, str, int]  # start µs, duration µs, annotation, External id
Annotation = tuple[float, float, str, int]  # start µs, duration µs, thread, External id
Call = tuple[float, float, str, int]  # start µs, duration µs, name, correlation
Segment = tuple[str, float, float]  # kind, start µs, end µs


@dataclass
class Step:
    start: float
    end: float
    name: str  # the annotation; "" for an unannotated step
    kernels: list[Kernel] = field(default_factory=lambda: [])
    external_id: int | None = None  # shared with the step's CPU annotation


@dataclass(frozen=True)
class Launches:
    """The CPU side of one annotated step: its span, its launch calls, its kernels' time."""
    start: float  # µs
    end: float
    graph: int
    kernel: int
    kernel_ms: float
    calls: tuple[Call, ...]  # the kernel and graph launches, in order


@dataclass(frozen=True)
class Hole:
    """A stretch of a step with no kernel running, up to the next kernel's start."""
    start: float
    end: float
    before: Kernel | None  # the kernel whose end began the hole; None: the step's start did
    after: Kernel  # the next kernel
    call: Call | None  # the next kernel's launch call; None: not found

    @property
    def late(self) -> bool | None:
        """Whether the next kernel's launch began after the hole did; None: no call found."""
        return None if self.call is None else self.call[0] > self.start


@dataclass
class Rank:
    name: str
    cpu_steps: int
    steps: list[Step]
    kernels: list[Kernel]
    launches: dict[int, Launches]  # by External id
    launched: dict[int, Call]  # correlation -> its launch call
    device: str  # the CUDA device of its kernels, as the trace gives it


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
    devices: dict[str, int] = {}
    for event in events(path):
        kind, name = event.get("cat"), str(event.get("name", ""))
        args: dict[str, Any] = event.get("args", {})
        start, duration = float(event.get("ts", 0)), float(event.get("dur", 0))
        if kind == "kernel":
            correlation = int(args.get("correlation", -1))
            kernels.append((start, duration, name, correlation))
            kernel_us[correlation] = kernel_us.get(correlation, 0.0) + duration
            device = str(args.get("device", ""))
            devices[device] = devices.get(device, 0) + 1
        elif kind in CALLS:
            calls.setdefault(str(event.get("tid")), []).append(
                (start, duration, name, int(args.get("correlation", -1))))
        elif kind == "gpu_user_annotation" and STEP.match(name):
            pieces.append((start, duration, name, int(args.get("External id", -1))))
        elif kind == "user_annotation" and STEP.match(name):
            annotations.append((start, duration, str(event.get("tid")),
                                int(args.get("External id", -1))))
    kernels.sort()
    kernel_us.pop(-1, None)
    for ordered in calls.values():
        ordered.sort()
    launched: dict[int, Call] = {}
    for call in sorted(c for cs in calls.values() for c in cs):
        if call[2] in LAUNCHES:
            launched.setdefault(call[3], call)
    return Rank(path.name.split(".")[0], len(annotations), gpu_steps(sorted(pieces), kernels),
                kernels, launches(annotations, calls, kernel_us), launched,
                max(devices, key=lambda d: devices[d], default=""))


def launches(annotations: Sequence[Annotation], calls: dict[str, list[Call]],
             kernel_us: dict[int, float]) -> dict[int, Launches]:
    """Per CPU annotation, the calls of its thread that start inside it and the kernels they
    launched, found by correlation."""
    starts = {thread: [call[0] for call in ordered] for thread, ordered in calls.items()}
    found: dict[int, Launches] = {}
    for start, duration, thread, external_id in annotations:
        times = starts.get(thread, [])
        inside = calls.get(thread, [])[bisect.bisect_left(times, start):
                                       bisect.bisect_right(times, start + duration)]
        names = [name for _, _, name, _ in inside]
        correlations = {correlation for _, _, _, correlation in inside}
        found[external_id] = Launches(
            start, start + duration, names.count(GRAPH_LAUNCH),
            sum(names.count(name) for name in KERNEL_LAUNCHES),
            sum(kernel_us.get(c, 0.0) for c in correlations) / 1000,
            tuple(call for call in inside if call[2] in LAUNCHES))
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


def by_collective(step: Step) -> dict[str, list[Kernel]]:
    found: dict[str, list[Kernel]] = {}
    for kernel in step.kernels:
        name = collective(kernel[2])
        if name:
            found.setdefault(name, []).append(kernel)
    return found


def busy_us(kernels: Sequence[Kernel], start: float, end: float) -> float:
    """The union of the kernels' intervals, clipped to [start, end]."""
    total, reach = 0.0, start
    for k_start, duration, _, _ in kernels:
        a, b = max(k_start, reach), min(k_start + duration, end)
        if b > a:
            total += b - a
            reach = b
    return total


def holes(step: Step, launched: dict[int, Call]) -> list[Hole]:
    """The holes in the union of the step's kernels, from its start to its last kernel's end,
    each with the kernels around it and the next kernel's launch call."""
    found: list[Hole] = []
    reach, last = step.start, None
    for kernel in step.kernels:
        if kernel[0] > reach:
            found.append(Hole(reach, kernel[0], last, kernel, launched.get(kernel[3])))
        if kernel[0] + kernel[1] > reach:
            reach, last = kernel[0] + kernel[1], kernel
    return found


def typical(late: Sequence[Hole]) -> Hole | None:
    """The late hole whose length is closest to the median length, the first of equals."""
    if not late:
        return None
    middle = statistics.median(h.end - h.start for h in late)
    return min(late, key=lambda h: abs(h.end - h.start - middle))


def summary_rows(rank: Rank) -> list[list[str]]:
    annotated = [s for s in rank.steps if s.name]
    loose = [s for s in rank.steps if not s.name]
    spans = [(s.end - s.start) / 1000 for s in annotated]
    by_class: dict[str, float] = {}
    by_name: dict[tuple[str, str], float] = {}
    busy = 0.0
    for step in annotated:
        busy += busy_us(step.kernels, step.start, step.end)
        for _, duration, name, _ in step.kernels:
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
                   ) -> list[tuple[int, int, int, float, int]]:
    """Pairs annotated on every rank, by pair: (pair, most tokens on one rank, ranks with
    context tokens, the largest gpu_dur_ms, ranks whose CPU annotation launched a graph)."""
    steps: dict[int, dict[int, Step]] = {}
    for (r, i), j in matched.items():
        steps.setdefault(j, {})[r] = ranks[r].steps[i]
    found: list[tuple[int, int, int, float, int]] = []
    for j, by_rank in sorted(steps.items()):
        counts = [STEP.match(s.name) for s in by_rank.values()]
        known = [c for c in counts if c]
        if len(known) < len(ranks):
            continue
        tokens = max(int(c[2]) + int(c[4]) for c in known)
        prefill = sum(1 for c in known if int(c[2]) > 0)
        duration = max(s.end - s.start for s in by_rank.values()) / 1000
        graphs = sum(1 for r, s in by_rank.items() if graph_launches(ranks[r], s) > 0)
        found.append((j, tokens, prefill, duration, graphs))
    return found


def graph_launches(rank: Rank, step: Step) -> int:
    found = None if step.external_id is None else rank.launches.get(step.external_id)
    return 0 if found is None else found.graph


def pair_rows(complete: Sequence[tuple[int, int, int, float, int]],
              ranks: int, limit: int | None) -> list[list[str]]:
    """The complete pairs grouped by the most tokens on one rank against the capture limit
    and by the number of ranks with context tokens: n and gpu_dur_ms range."""
    found = [(tokens, prefill, duration) for _, tokens, prefill, duration, _ in complete]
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


def request_rows(run_dir: Path) -> list[list[str]]:
    """Per level of the profile load, the longest pause of its requests and of the sweep's
    requests at the same level."""
    profile = find(run_dir, "profile/metrics/requests.csv")
    sweep = find(run_dir, "metrics/requests.csv")
    if profile is None or sweep is None:
        return [["requests", "requests_csv", "not found"]]
    by_source = {"profile": successful_measured(read_rows(profile)),
                 "sweep": successful_measured(read_rows(sweep))}
    rows: list[list[str]] = []
    for level in sorted({r["level"] for r in by_source["profile"]}, key=int):
        for source, requests in by_source.items():
            chosen = [r for r in requests if r["level"] == level and r["max_gap_ms"]]
            gaps = [float(r["max_gap_ms"]) for r in chosen]
            medians = [float(r["median_gap_ms"]) for r in chosen if r["median_gap_ms"]]
            tokens = [int(r["completion_tokens"]) for r in chosen]
            stats = [("n", str(len(chosen))),
                     ("completion_tokens_min", str(min(tokens)) if tokens else ""),
                     ("completion_tokens_max", str(max(tokens)) if tokens else ""),
                     ("max_gap_ms_p50", fmt(percentile(gaps, 0.50), 3) if gaps else ""),
                     ("max_gap_ms_p95", fmt(percentile(gaps, 0.95), 3) if gaps else ""),
                     ("max_gap_ms_max", fmt(max(gaps), 3) if gaps else ""),
                     ("median_gap_ms_p50", fmt(percentile(medians, 0.50), 3) if medians
                      else "")]
            rows += [["requests", f"{source}_level_{level}_{stat}", value]
                     for stat, value in stats]
    return rows


def pairs(ranks: Sequence[Rank]) -> dict[tuple[int, int], int]:
    """(rank index, step index) -> index of the first rank's step it is matched to. A step may
    take any first-rank step whose start is at most half that step's length from its own;
    per rank, each step on either side is taken once, the same kind (annotated or not) before
    the other kind, then the closest first."""
    if not ranks or not ranks[0].steps:
        return {}
    reference = ranks[0].steps
    ref_starts = [s.start for s in reference]
    reach = max(s.end - s.start for s in reference) / 2
    matched: dict[tuple[int, int], int] = {}
    for r, rank in enumerate(ranks):
        offers: list[tuple[bool, float, int, int]] = []
        for i, step in enumerate(rank.steps):
            for j in range(bisect.bisect_left(ref_starts, step.start - reach),
                           bisect.bisect_right(ref_starts, step.start + reach)):
                ref = reference[j]
                distance = abs(ref.start - step.start)
                if distance <= (ref.end - ref.start) / 2:
                    offers.append((bool(ref.name) != bool(step.name), distance, i, j))
        taken: set[int] = set()
        used: set[int] = set()
        for _, _, i, j in sorted(offers):
            if i not in taken and j not in used:
                matched[(r, i)] = j
                taken.add(i)
                used.add(j)
    return matched


def members(ranks: Sequence[Rank], matched: dict[tuple[int, int], int]
            ) -> dict[int, list[tuple[int, int]]]:
    """Per pair on every rank, its (rank index, step index), in rank order."""
    found: dict[int, list[tuple[int, int]]] = {}
    for key, j in sorted(matched.items()):
        found.setdefault(j, []).append(key)
    return {j: keys for j, keys in found.items() if len(keys) == len(ranks)}


def collective_waits(ranks: Sequence[Rank], matched: dict[tuple[int, int], int]
                     ) -> dict[tuple[int, int], dict[str, tuple[float, int]]]:
    """Per step of a pair on every rank and per collective with as many kernels on each of
    its ranks: the summed lead in µs of this rank's kernel start over the last rank's, kernel
    by kernel in order, and how often this rank started last."""
    found: dict[tuple[int, int], dict[str, tuple[float, int]]] = {}
    for keys in members(ranks, matched).values():
        grouped = [by_collective(ranks[r].steps[i]) for r, i in keys]
        for name in set(grouped[0]):
            starts = [sorted(k[0] for k in g.get(name, [])) for g in grouped]
            if any(len(s) != len(starts[0]) for s in starts):
                continue
            lead = [0.0] * len(keys)
            last = [0] * len(keys)
            for column in zip(*starts):
                latest = max(column)
                last[column.index(latest)] += 1
                for m, start in enumerate(column):
                    lead[m] += latest - start
            for m, key in enumerate(keys):
                found.setdefault(key, {})[name] = (lead[m], last[m])
    return found


def step_rows(ranks: Sequence[Rank], matched: dict[tuple[int, int], int]
              ) -> tuple[list[str], list[list[str]]]:
    names = sorted({c for r in ranks for s in r.steps for _, _, n, _ in s.kernels
                    if (c := collective(n))})
    waits = collective_waits(ranks, matched)
    fields = ["pair", "rank", "device", "annotated", "context_reqs", "context_tokens",
              "generation_reqs", "generation_tokens", "gpu_start_us", "gpu_end_us",
              "gpu_dur_ms", "busy_ms", "idle_ms", "gaps", "longest_gap_us",
              "gaps_launched_late", "gaps_launched_late_ms", "call_to_kernel_median_us",
              "late_gap_median_us", "late_call_to_kernel_median_us", *TYPICAL,
              "graph_kernels", "cpu_start_rel_ms", "cpu_end_rel_ms", "cpu_dur_ms",
              "graph_launches", "kernel_launches", "kernel_sum_ms"]
    fields += [f"{n}_{stat}" for n in names
               for stat in ("first_start_us", "last_end_us", "sum_ms", "n", "lead_ms",
                            "last_n")]
    rows: list[list[str]] = []
    for r, rank in enumerate(ranks):
        for i, step in enumerate(rank.steps):
            counts = STEP.match(step.name)
            pair = matched.get((r, i))
            row = ["" if pair is None else str(pair), rank.name, rank.device,
                   "1" if counts else "0",
                   *(counts.groups() if counts else ("", "", "", "")),
                   fmt(step.start, 3), fmt(step.end, 3), fmt((step.end - step.start) / 1000, 3),
                   *gpu_fields(rank, step), *launch_fields(rank, step)]
            grouped = by_collective(step)
            for name in names:
                found = grouped.get(name, [])
                wait = waits.get((r, i), {}).get(name)
                row += [fmt(min(k[0] for k in found), 3),
                        fmt(max(k[0] + k[1] for k in found), 3),
                        fmt(sum(k[1] for k in found) / 1000, 3), str(len(found))] if found else [
                            "", "", "", "0"]
                row += ["", ""] if wait is None else [fmt(wait[0] / 1000, 3), str(wait[1])]
            rows.append(row)
    return fields, rows


def gpu_fields(rank: Rank, step: Step) -> list[str]:
    busy = busy_us(step.kernels, step.start, step.end)
    found = holes(step, rank.launched)
    late = [h for h in found if h.late]
    lags = [h.end - h.call[0] for h in late if h.call is not None]
    every = [k[0] - rank.launched[k[3]][0] for k in step.kernels if k[3] in rank.launched]
    in_graphs = sum(1 for k in step.kernels
                    if k[3] in rank.launched and rank.launched[k[3]][2] == GRAPH_LAUNCH)
    return [fmt(busy / 1000, 3), fmt((step.end - step.start - busy) / 1000, 3), str(len(found)),
            fmt(max((h.end - h.start for h in found), default=0.0), 3), str(len(late)),
            fmt(sum(h.end - h.start for h in late) / 1000, 3),
            fmt(statistics.median(every), 3) if every else "",
            fmt(statistics.median(h.end - h.start for h in late), 3) if late else "",
            fmt(statistics.median(lags), 3) if lags else "", *typical_fields(typical(late)),
            str(in_graphs)]


def typical_fields(hole: Hole | None) -> list[str]:
    """The columns TYPICAL for a step's typical late hole; empty without one."""
    if hole is None or hole.call is None:
        return [""] * len(TYPICAL)
    before = hole.before
    return ["" if before is None else fmt(before[0], 3),
            "" if before is None else gpu_kind(before[2]), fmt(hole.start, 3),
            fmt(hole.call[0], 3), fmt(hole.call[0] + hole.call[1], 3), hole.call[2],
            fmt(hole.end, 3), fmt(hole.after[0] + hole.after[1], 3), gpu_kind(hole.after[2])]


def launch_fields(rank: Rank, step: Step) -> list[str]:
    found = None if step.external_id is None else rank.launches.get(step.external_id)
    if found is None:
        return ["", "", "", "", "", ""]
    return [fmt((found.start - step.start) / 1000, 3), fmt((found.end - step.start) / 1000, 3),
            fmt((found.end - found.start) / 1000, 3), str(found.graph), str(found.kernel),
            fmt(found.kernel_ms, 3)]


def gpu_kind(name: str) -> str:
    return collective(name) or "compute"


def merged(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    found: list[tuple[float, float]] = []
    for a, b in sorted(intervals):
        if found and a <= found[-1][1]:
            found[-1] = (found[-1][0], max(found[-1][1], b))
        else:
            found.append((a, b))
    return found


def covers(intervals: Sequence[tuple[float, float]], starts: Sequence[float],
           t: float) -> bool:
    i = bisect.bisect_right(starts, t) - 1
    return i >= 0 and intervals[i][1] > t


def joined(segments: Sequence[Segment]) -> list[Segment]:
    found: list[Segment] = []
    for kind, a, b in segments:
        if found and found[-1][0] == kind:
            found[-1] = (kind, found[-1][1], b)
        else:
            found.append((kind, a, b))
    return found


def gpu_segments(step: Step, launched: dict[int, Call]) -> list[Segment]:
    """The step on the GPU as kinds over time (see the docstring: row gpu)."""
    kinds = [gpu_kind(k[2]) for k in step.kernels]
    order = [*sorted(set(kinds) - {"compute"}), "compute"]
    spans = {kind: merged([(k[0], k[0] + k[1])
                           for k, c in zip(step.kernels, kinds) if c == kind])
             for kind in order}
    starts = {kind: [a for a, _ in spans[kind]] for kind in order}
    edges = sorted({step.start, *(k[0] for k in step.kernels),
                    *(k[0] + k[1] for k in step.kernels)})
    edges = [t for t in edges if t >= step.start]
    raw = joined([(next((kind for kind in order if covers(spans[kind], starts[kind],
                                                          (a + b) / 2)), ""), a, b)
                  for a, b in zip(edges, edges[1:])])
    first: dict[float, int] = {}
    for k_start, _, _, correlation in step.kernels:
        first.setdefault(k_start, correlation)
    found: list[Segment] = []
    for kind, a, b in raw:
        if not kind:
            call = launched.get(first[b]) if b in first else None
            if call is not None and call[0] > a:
                kind = "launched_late"
            elif call is not None and found:
                kind = found[-1][0]
            else:
                kind = "no_kernel"
        found.append((kind, a, b))
    if found and step.end > found[-1][2]:
        found.append(("no_kernel", found[-1][2], step.end))
    return joined(found)


def cpu_segments(launches: Launches) -> list[Segment]:
    return [("step", launches.start, launches.end),
            *((("graph_launch" if name == GRAPH_LAUNCH else "kernel_launch"), start,
               start + duration) for start, duration, name, _ in launches.calls)]


def timeline_rows(ranks: Sequence[Rank], matched: dict[tuple[int, int], int],
                  complete: Sequence[tuple[int, int, int, float, int]], limit: int
                  ) -> list[list[str]]:
    """The pairs over the limit and the complete pair just before each, as intervals."""
    chosen: set[int] = set()
    for n, (j, tokens, *_) in enumerate(complete):
        if tokens > limit:
            chosen.add(j)
            if n:
                chosen.add(complete[n - 1][0])
    by_pair = members(ranks, matched)
    rows: list[list[str]] = []
    for j in sorted(chosen):
        for r, i in by_pair[j]:
            rank, step = ranks[r], ranks[r].steps[i]
            cpu = None if step.external_id is None else rank.launches.get(step.external_id)
            for row, segments in (("gpu", gpu_segments(step, rank.launched)),
                                  ("cpu", [] if cpu is None else cpu_segments(cpu))):
                rows += [[str(j), rank.name, row, kind, fmt(a, 3), fmt(b, 3)]
                         for kind, a, b in segments]
    return rows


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
    limit = capture_limit(run_dir)
    largest = "a pair's tokens and gpu_dur_ms are the largest of its ranks"
    write_table(out, [source + ", config/server_argv.txt, profile/metrics/requests.csv, "
                      "metrics/requests.csv",
                      f"classes (first match, else other): {patterns}",
                      f"rank all: pairs annotated on every rank; {largest}",
                      "rank requests: successful measured requests of the profile load and "
                      "of the sweep at the same level; nearest-rank percentiles"],
                ("rank", "stat", "value"),
                [row for r in ranks for row in summary_rows(r)]
                + pair_rows(complete, len(ranks), limit) + request_rows(run_dir))
    write_table(out.with_name("profiler_pairs.csv"),
                [source, f"one row per pair annotated on every rank; {largest}; tokens = "
                 "context + generation; prefill_ranks: ranks with context tokens; "
                 "graph_ranks: ranks whose CPU annotation has a cudaGraphLaunch"],
                ("pair", "tokens_max", "prefill_ranks", "gpu_dur_ms_max", "graph_ranks"),
                [[str(j), str(tokens), str(prefill), fmt(duration, 3), str(graphs)]
                 for j, tokens, prefill, duration, graphs in complete])
    fields, rows = step_rows(ranks, matched)
    write_table(out.with_name("profiler_steps.csv"),
                [source, "pair: the first rank's step matched by start, the same kind (annotated "
                 "or not) first, then the closest; times in µs on the pod's clock",
                 "gaps: holes in the union of the step's kernels up to the last one; launched "
                 "late: the next kernel's launch call began after the hole did",
                 "call_to_kernel_median_us (every kernel), late_call_to_kernel_median_us "
                 "(late holes): from the launch call's start to the kernel's start; "
                 "typical_gap_*: the late hole closest to the median length, "
                 "the first of equals",
                 "cpu_start_rel_ms ... kernel_sum_ms: the step's CPU annotation, joined by "
                 "External id; kernel_launches: cudaLaunchKernel, cudaLaunchKernelExC, "
                 "cuLaunchKernelEx, cuLaunchKernel; kernel_sum_ms by correlation, kernels only",
                 "<collective>_lead_ms, _last_n: pairs on every rank with as many of its "
                 "kernels on each; lead = last rank's kernel start - this rank's, summed"],
                fields, rows)
    timeline = out.with_name("profiler_timeline.csv")
    if limit is None:
        no_data(f"{timeline.name}: no max_cudagraph_capture_size")
    else:
        write_table(timeline,
                    [source, f"pairs annotated on every rank with tokens_max > {limit} and the "
                     "one before each; row gpu: a collective's name, compute, launched_late, "
                     "no_kernel (a hole with its next kernel already queued is joined to the "
                     "work before it); row cpu: step, kernel_launch, graph_launch"],
                    ("pair", "rank", "row", "kind", "start_us", "end_us"),
                    timeline_rows(ranks, matched, complete, limit))
    print(f"profiler_summary took {time.monotonic() - began:.1f} s")


if __name__ == "__main__":
    main()
