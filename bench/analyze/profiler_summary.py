"""Break the profiled steps of a run into kernel classes and collectives, per rank and per step.

Reads profile/traces/<rank>.<id>.pt.trace.json.gz (one torch profiler trace per rank), as a
stream of events; only kernels and the execute_context_N(t)_generation_M(t) annotations are
kept, no call tree. ts is in µs on one clock for all ranks of the pod.
A step on the GPU is a run of gpu_user_annotation pieces of one name that overlap (one long
piece on the main stream, short ones on others): from the first start to the last end. The
kernels between two annotated steps form one unannotated step. Kernel classes, by name, first
match wins (patterns in the CSV comment): collective, moe_gemm, moe_other, attention, other.
summary/profiler_summary.csv, per rank (rank, stat, value):
  cpu_steps, gpu_steps, unannotated_steps, window_start_us, window_end_us
  step_ms_sum, step_ms_median     annotated steps on the GPU
  <class>_ms                      kernel time inside annotated steps
  busy_ms                         union of kernel intervals inside annotated steps
  idle_in_steps_ms                step_ms_sum - busy_ms
  gap_between_steps_ms            GPU time between consecutive steps, annotated or not
  unannotated_ms                  span of the unannotated steps
  top_<class>_<i>                 the class's largest kernels, "<ms> <name>"
summary/profiler_steps.csv (beside it), one row per step and rank: pair (the step of the first
rank it is matched to: the nearest start, at most half that step's length away, inside the
window every rank covers; empty otherwise), annotated, the request and token counts of the
annotation, gpu_start_us, gpu_end_us, gpu_dur_ms, and per collective name (AllGatherV,
AllGather, ReduceScatter, AllReduce, ...) its first start, last end, summed time and count in
the step. A kernel's time is not pure waiting: start and end show where it sat. No verdict.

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

from runfiles import arguments, fmt, no_data, write_table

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
Kernel = tuple[float, float, str]  # start µs, duration µs, name


@dataclass
class Step:
    start: float
    end: float
    name: str  # the annotation; "" for an unannotated step
    kernels: list[Kernel] = field(default_factory=lambda: [])


@dataclass
class Rank:
    name: str
    cpu_steps: int
    steps: list[Step]
    kernels: list[Kernel]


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
    pieces: list[Kernel] = []
    cpu_steps = 0
    for event in events(path):
        kind, name = event.get("cat"), str(event.get("name", ""))
        if kind == "kernel":
            kernels.append((float(event["ts"]), float(event.get("dur", 0)), name))
        elif kind == "gpu_user_annotation" and STEP.match(name):
            pieces.append((float(event["ts"]), float(event.get("dur", 0)), name))
        elif kind == "user_annotation" and STEP.match(name):
            cpu_steps += 1
    kernels.sort()
    return Rank(path.name.split(".")[0], cpu_steps, gpu_steps(sorted(pieces), kernels), kernels)


def gpu_steps(pieces: Sequence[Kernel], kernels: Sequence[Kernel]) -> list[Step]:
    """Annotated steps from overlapping pieces of one name, then unannotated ones from the
    kernels between them, each with its kernels."""
    annotated: list[Step] = []
    for start, duration, name in pieces:
        last = annotated[-1] if annotated else None
        if last and last.name == name and start <= last.end:
            last.end = max(last.end, start + duration)
        else:
            annotated.append(Step(start, start + duration, name))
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


def step_rows(ranks: Sequence[Rank]) -> tuple[list[str], list[list[str]]]:
    names = sorted({c for r in ranks for s in r.steps for _, _, n in s.kernels
                    if (c := collective(n))})
    fields = ["pair", "rank", "annotated", "context_reqs", "context_tokens", "generation_reqs",
              "generation_tokens", "gpu_start_us", "gpu_end_us", "gpu_dur_ms"]
    fields += [f"{n}_{stat}" for n in names
               for stat in ("first_start_us", "last_end_us", "sum_ms", "n")]
    matched = pairs(ranks)
    rows: list[list[str]] = []
    for r, rank in enumerate(ranks):
        for i, step in enumerate(rank.steps):
            counts = STEP.match(step.name)
            pair = matched.get((r, i))
            row = ["" if pair is None else str(pair), rank.name, "1" if counts else "0",
                   *(counts.groups() if counts else ("", "", "", "")),
                   fmt(step.start, 3), fmt(step.end, 3), fmt((step.end - step.start) / 1000, 3)]
            for name in names:
                found = [k for k in step.kernels if collective(k[2]) == name]
                row += [fmt(min(k[0] for k in found), 3),
                        fmt(max(k[0] + k[1] for k in found), 3),
                        fmt(sum(k[1] for k in found) / 1000, 3), str(len(found))] if found else [
                            "", "", "", "0"]
            rows.append(row)
    return fields, rows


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
    write_table(out, [source, f"classes (first match, else other): {patterns}"],
                ("rank", "stat", "value"), [row for r in ranks for row in summary_rows(r)])
    fields, rows = step_rows(ranks)
    write_table(out.with_name("profiler_steps.csv"),
                [source, "pair: the first rank's step matched by nearest start; times in µs "
                 "on the pod's clock"], fields, rows)
    print(f"profiler_summary took {time.monotonic() - began:.1f} s")


if __name__ == "__main__":
    main()
