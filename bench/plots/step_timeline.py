"""Lay out one profiled step over time on every GPU (step-timeline), or one gap in it (step-gap).

step-timeline, from the rows of one pair of profiler_timeline.csv and the ranks' rows of
profiler_steps.csv: a band per GPU of its GPU row, from the earliest start of the pair on any
GPU; each pixel column split among computing, the collective operation with the most time
(all-gather, all-reduce, ...), the other collectives together and no kernel running, by the
share of the column's time each took. Over each band the GPU's prompt and decode tokens and,
at the right, its time with no kernel (idle_ms). The companion CSV rows hold each GPU's time
per kind as drawn.
step-gap, from the rows of one pair of profiler_steps.csv: on the GPU with the most gaps
launched late, its typical late gap (typical_gap_*): the kernel before it, the gap and the
kernel after it on a GPU row, the call that launched the next kernel on a CPU row, and three
moments marked. The companion CSV rows hold the intervals and moments in µs from the axis' 0.
A GPU is named by the CUDA device of its kernels (the device column).
"""

from collections.abc import Sequence

import style
from by_level import CsvRow, Rows

COMPUTE, NO_KERNEL, OTHER = "computing", "no kernel running", "in other collectives"
LAUNCH = "CPU launching the next kernel"
OPERATIONS = (("allgather", "all-gather"), ("allreduce", "all-reduce"),
              ("reducescatter", "reduce-scatter"), ("alltoall", "all-to-all"))
QUIET = {"compute", "launched_late", "no_kernel"}  # the GPU kinds that are not collectives
Interval = tuple[str, float, float]  # kind in words, start µs, end µs


def chart(timeline: Rows, steps: Rows, pair: str, context: str
          ) -> tuple[style.TimelineChart, list[CsvRow]]:
    """The whole step of one pair, and its CSV rows."""
    rows = [r for r in timeline if r["pair"] == pair and r["row"] == "gpu"]
    if not rows:
        raise ValueError(f"pair {pair} is not in profiler_timeline.csv, which holds the pairs "
                         "over the capture limit and the pair before each")
    ranks = list(dict.fromkeys(r["rank"] for r in rows))
    mine = {r["rank"]: r for r in steps if r["pair"] == pair}
    named = main_operation(rows)
    gpu = {rank: [(gpu_words(r["kind"], named), float(r["start_us"]), float(r["end_us"]))
                  for r in rows if r["rank"] == rank] for rank in ranks}
    origin = min(a for intervals in gpu.values() for _, a, _ in intervals)
    end = max(b for intervals in gpu.values() for _, _, b in intervals)
    kinds = ordered([k for intervals in gpu.values() for k, _, _ in intervals])
    bands = [(f"GPU {mine[rank]['device']}: {mine[rank]['context_tokens']} prompt + "
              f"{mine[rank]['generation_tokens']} decode", shifted(gpu[rank], kinds, origin))
             for rank in ranks]
    right = [f"no kernel: {float(mine[rank]['idle_ms']):.1f} ms" for rank in ranks]
    csv_rows = [{"pair": pair, "rank": rank, "gpu": mine[rank]["device"],
                 "context_tokens": mine[rank]["context_tokens"],
                 "generation_tokens": mine[rank]["generation_tokens"],
                 "idle_ms": mine[rank]["idle_ms"], "kind": kind,
                 "ms_drawn": f"{sum(b - a for k, a, b in gpu[rank] if k == kind) / 1000:.3f}"}
                for rank in ranks for kind in kinds]
    return style.TimelineChart(
        title="Where the step's time went on each GPU", subtitle="", note="",
        x_label="ms from the step's first start on any GPU",
        kinds=[(kind, colour(kind)) for kind in kinds], rows=bands, end=(end - origin) / 1000,
        right=right, method=(*whole_method(pair), *common_method(context))), csv_rows


def gap_chart(steps: Rows, pair: str, context: str
              ) -> tuple[style.TimelineChart, list[CsvRow]]:
    """The typical late gap of the pair's GPU with the most late gaps, and its CSV rows."""
    mine = [r for r in steps if r["pair"] == pair and r["gaps_launched_late"]]
    if not mine:
        raise ValueError(f"pair {pair} is not in profiler_steps.csv")
    row = max(mine, key=lambda r: int(r["gaps_launched_late"]))
    if not row["typical_gap_start_us"]:
        raise ValueError(f"pair {pair}: no late gap with its launch call on {row['rank']}")
    at = {name: float(row[f"typical_gap_{name}"]) for name in (
        "start_us", "call_start_us", "call_end_us", "end_us", "after_end_us")}
    origin = (float(row["typical_gap_before_start_us"]) if row["typical_gap_before_start_us"]
              else at["start_us"])
    gpu = [(gpu_words(row["typical_gap_before_kind"], ""), origin, at["start_us"]),
           (NO_KERNEL, at["start_us"], at["end_us"]),
           (gpu_words(row["typical_gap_after_kind"], ""), at["end_us"], at["after_end_us"])]
    cpu = [(LAUNCH, at["call_start_us"], at["call_end_us"])]
    kinds = ordered([k for k, a, b in gpu + cpu if b > a])
    marks = [(at["start_us"], "previous kernel finishes"),
             (at["call_start_us"], "CPU starts the next launch"),
             (at["end_us"], "next kernel starts")]
    device = row["device"]
    shared = {"pair": pair, "rank": row["rank"], "gpu": device,
              "gaps_launched_late": row["gaps_launched_late"],
              "late_gap_median_us": row["late_gap_median_us"],
              "late_call_to_kernel_median_us": row["late_call_to_kernel_median_us"],
              "call": row["typical_gap_call"]}
    csv_rows = [{**shared, "row": name, "what": kind, "start_us": f"{a - origin:.3f}",
                 "end_us": f"{b - origin:.3f}"}
                for name, intervals in (("CPU", cpu), ("GPU", gpu)) for kind, a, b in intervals]
    csv_rows += [{**shared, "row": "mark", "what": text, "start_us": f"{t - origin:.3f}",
                  "end_us": f"{t - origin:.3f}"} for t, text in marks]
    return style.TimelineChart(
        title=f"One of {int(row['gaps_launched_late']):,} gaps on GPU {device}", subtitle="",
        note="", x_label="µs from the previous kernel's start",
        kinds=[(kind, colour(kind)) for kind in kinds],
        rows=[("CPU", shifted(cpu, kinds, origin, 1)),
              (f"GPU {device}", shifted(gpu, kinds, origin, 1))],
        end=at["after_end_us"] - origin, marks=[(t - origin, text) for t, text in marks],
        track=True, method=(*gap_method(origin), *common_method(context))), csv_rows


def operation(kind: str) -> str:
    """The collective operation in words, e.g. "all-gather" for AllGatherV; else its name."""
    low = kind.lower()
    return next((word for part, word in OPERATIONS if part in low), kind)


def main_operation(rows: Rows) -> str:
    """The collective operation with the most time on the GPU rows; "" for none."""
    totals: dict[str, float] = {}
    for r in rows:
        if r["kind"] not in QUIET:
            word = operation(r["kind"])
            totals[word] = totals.get(word, 0.0) + float(r["end_us"]) - float(r["start_us"])
    return max(totals, key=lambda word: totals[word], default="")


def gpu_words(kind: str, named: str) -> str:
    """A GPU kind in words; a collective is "in <operation>" for the named operation, or
    when no operation is named, and else one of the other collectives."""
    if kind == "compute":
        return COMPUTE
    if kind in QUIET:
        return NO_KERNEL
    word = operation(kind)
    return f"in {word}" if not named or word == named else OTHER


def ordered(present: Sequence[str]) -> list[str]:
    """The kinds drawn, in stacking and legend order."""
    found = list(dict.fromkeys(present))
    first = [COMPUTE] + sorted(k for k in found if k.startswith("in ") and k != OTHER)
    return [k for k in (*first, OTHER, NO_KERNEL, LAUNCH) if k in found]


def colour(kind: str) -> style.Colour:
    return {COMPUTE: style.PALETTE[0], OTHER: style.PALETTE[4], NO_KERNEL: style.PALETTE[3],
            LAUNCH: style.PALETTE[2]}.get(kind, style.PALETTE[1])


def shifted(intervals: Sequence[Interval], kinds: Sequence[str], origin: float,
            per_unit: float = 1000) -> list[tuple[int, float, float]]:
    """The intervals as (kind index, start, end) from origin, µs over per_unit."""
    return [(kinds.index(k), (a - origin) / per_unit, (b - origin) / per_unit)
            for k, a, b in intervals if b > a]


def whole_method(pair: str) -> tuple[str, ...]:
    return (f"Pair {pair} of profiler_timeline.csv (bench/analyze/profiler_summary.py): the "
            "step matched on every rank by its start. A band covers its GPU's step from the "
            "earliest start of the pair on any GPU; each pixel column is split by the share "
            "of its time in each kind, heights rounded to half a pixel.",
            "Kinds: a collective's kernels (where kernels overlap a collective wins), other "
            "kernels (computing), no kernel running (holes whose next kernel's launch call "
            "began after the hole did, and time with no kernel otherwise). A hole whose next "
            "kernel was already queued is drawn as the work before it, so the yellow of a "
            "band can be a little shorter than its no kernel time, which is idle_ms of "
            "profiler_steps.csv: all time in the step with no kernel running.",
            "The collective operation with the most time is named (AllGatherV is all-gather; "
            "CustomAllReduce and NCCL AllReduce are all-reduce); the others are drawn "
            "together.",
            "Prompt and decode are the context and generation tokens of the step's "
            "annotation on that GPU.")


def gap_method(origin: float) -> tuple[str, ...]:
    return ("The GPU: of the pair's ranks in profiler_steps.csv "
            "(bench/analyze/profiler_summary.py), the one with the most gaps launched late "
            "(holes in its kernels whose next kernel's launch call began after the hole did).",
            "The gap: its typical late gap (typical_gap_*), the late hole whose length is "
            "closest to the median length of that GPU's late holes in the step, the first of "
            "equals. The kernel before it is the one whose end began the hole.",
            f"0 is the previous kernel's start, {origin:.3f} µs on the trace's clock. The CPU "
            "row shows only the launch call of the next kernel, on the thread that made it.")


def common_method(context: str) -> tuple[str, ...]:
    return ("GPU n is the CUDA device of the rank's kernels in its trace (the device column "
            "of profiler_steps.csv).", f"{context[:1].upper()}{context[1:]}.")
