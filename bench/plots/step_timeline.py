"""Lay out one profiled step over time on every rank, or one stretch of it on two (step-timeline).

From the rows of one pair of profiler_timeline.csv, with the ranks' tokens from
profiler_steps.csv. The whole step: a band per rank of its GPU row, from the earliest start
of the pair on any rank; each pixel column split among computing, each collective (with more
than two, the one with the most time named and the rest together), no kernel before a late
launch and no kernel otherwise, by the share of the column's time each took. The stretch
(zoom): the rank with the most time before late launches and the rank with the least, each
with its CPU row (launch calls, the rest of the step's annotation) above its GPU row, from
the end of one kernel run of a collective on the second rank to the end of its longest run
of that collective (from that rank's first interval, if no run comes before). The companion
CSV rows hold, for the whole step, each rank's time per kind; for the stretch, its
intervals, in ms from the axis' 0.
"""

from collections.abc import Sequence

import style
from by_level import CsvRow, Rows
from step_ranks import rank_words

GPU_WORDS = {"compute": "computing", "launched_late": "no kernel: next one launched late",
             "no_kernel": "no kernel, other"}
CPU_WORDS = {"launch": "CPU launching a kernel or graph", "step": "CPU in the step, other"}
COLOURS = {"computing": style.PALETTE[0], GPU_WORDS["launched_late"]: style.PALETTE[3],
           GPU_WORDS["no_kernel"]: style.PALETTE[5], CPU_WORDS["launch"]: style.PALETTE[2],
           CPU_WORDS["step"]: style.GRID}
COLLECTIVE_COLOURS = (style.PALETTE[1], style.PALETTE[4])  # the most time first
Interval = tuple[str, float, float]  # kind in words, start µs, end µs


def chart(timeline: Rows, steps: Rows, name: str, pair: str, sizes: tuple[int, int, int],
          zoom: bool, context: str) -> tuple[style.TimelineChart, list[CsvRow]]:
    """The chart of one pair of one run, named `name`, whose tensor, data and pipeline
    parallel sizes are `sizes`: the whole step, or with zoom the stretch; and its CSV rows."""
    rows = [r for r in timeline if r["pair"] == pair]
    if not rows:
        raise ValueError(f"pair {pair} is not in profiler_timeline.csv, which holds the pairs "
                         "over the capture limit and the pair before each")
    ranks = list(dict.fromkeys(r["rank"] for r in rows))
    tokens = {r["rank"]: (r["context_tokens"], r["generation_tokens"]) for r in steps
              if r["pair"] == pair}
    collectives = named_collectives(rows)
    gpu = {rank: [(gpu_words(r["kind"], collectives), float(r["start_us"]), float(r["end_us"]))
                  for r in rows if r["rank"] == rank and r["row"] == "gpu"] for rank in ranks}
    words = {rank: rank_words(rank, sizes) for rank in ranks}
    if zoom:
        return stretch(rows, gpu, words, tokens, collectives, name, pair, context)
    origin = min(a for intervals in gpu.values() for _, a, _ in intervals)
    end = max(b for intervals in gpu.values() for _, _, b in intervals)
    kinds = legend(collectives, [k for intervals in gpu.values() for k, _, _ in intervals])
    bands = [(f"{words[rank]}: {tokens[rank][0]} prompt and {tokens[rank][1]} generated tokens",
              shifted(gpu[rank], kinds, origin)) for rank in ranks]
    csv_rows = [{"pair": pair, "rank": rank, "context_tokens": tokens[rank][0],
                 "generation_tokens": tokens[rank][1], "kind": kind,
                 "ms": f"{sum(b - a for k, a, b in gpu[rank] if k == kind) / 1000:.3f}"}
                for rank in ranks for kind in kinds]
    return style.TimelineChart(
        title="Where one step's time went on each GPU",
        subtitle=(f"Step {pair} of the profiled window, matched on every rank by its start; "
                  f"server {name}; {context}"),
        note="Each pixel column of a band is split by the share of its time in each kind.",
        x_label="ms from the step's first start on any rank",
        kinds=[(kind, colour(kind, collectives)) for kind in kinds], rows=bands,
        end=(end - origin) / 1000, method=method(False)), csv_rows


def stretch(rows: Rows, gpu: dict[str, list[Interval]], words: dict[str, str],
            tokens: dict[str, tuple[str, str]], collectives: Sequence[str], name: str,
            pair: str, context: str) -> tuple[style.TimelineChart, list[CsvRow]]:
    """The zoom: see the module's docstring."""
    late = {rank: sum(b - a for k, a, b in intervals if k == GPU_WORDS["launched_late"])
            for rank, intervals in gpu.items()}
    busy = max(late, key=lambda rank: late[rank])
    quiet = min(late, key=lambda rank: late[rank])
    waits = [i for i in gpu[quiet] if i[0].startswith("in ")]
    if busy == quiet or not waits:
        raise ValueError(f"pair {pair}: no two ranks to compare or no collective on {quiet}")
    longest = max(waits, key=lambda i: i[2] - i[1])
    before = [i for i in waits if i[0] == longest[0] and i[2] <= longest[1]]
    start = before[-1][2] if before else min(a for _, a, _ in gpu[quiet])
    end = longest[2]
    cpu = {rank: cpu_intervals(rows, rank) for rank in (busy, quiet)}
    shown = [(rank, row, clipped(intervals, start, end))
             for rank in (busy, quiet)
             for row, intervals in (("CPU", cpu[rank]), ("GPU", gpu[rank]))]
    kinds = legend(collectives, [k for _, _, intervals in shown for k, _, _ in intervals])
    bands = [(f"{words[rank]}, {tokens[rank][0]} prompt tokens: {row}",
              shifted(intervals, kinds, start)) for rank, row, intervals in shown]
    csv_rows = [{"pair": pair, "rank": rank, "row": row, "kind": kind,
                 "start_ms": f"{(a - start) / 1000:.4f}", "end_ms": f"{(b - start) / 1000:.4f}"}
                for rank, row, intervals in shown for kind, a, b in intervals]
    wait = longest[0].removeprefix("in ")
    return style.TimelineChart(
        title="Up to one GPU's longest wait in a collective",
        subtitle=(f"Step {pair}, up to the end of the longest {wait} on {words[quiet]}; "
                  f"server {name}; {context}"),
        note="", x_label=f"ms from the end of the {wait} before the longest",
        kinds=[(kind, colour(kind, collectives)) for kind in kinds], rows=bands,
        end=(end - start) / 1000, spaced=[2], method=method(True)), csv_rows


def named_collectives(rows: Rows) -> list[str]:
    """The pair's collectives on the GPU rows, the one with the most time first."""
    totals: dict[str, float] = {}
    for r in rows:
        if r["row"] == "gpu" and r["kind"] not in GPU_WORDS:
            totals[r["kind"]] = (totals.get(r["kind"], 0.0)
                                 + float(r["end_us"]) - float(r["start_us"]))
    return sorted(totals, key=lambda kind: -totals[kind])


def gpu_words(kind: str, collectives: Sequence[str]) -> str:
    if kind in GPU_WORDS:
        return GPU_WORDS[kind]
    if len(collectives) <= len(COLLECTIVE_COLOURS) or collectives.index(kind) == 0:
        return f"in {kind}"
    return "in other collectives"


def colour(kind: str, collectives: Sequence[str]) -> style.Colour:
    if kind in COLOURS:
        return COLOURS[kind]
    names = [f"in {c}" for c in collectives]
    return COLLECTIVE_COLOURS[min(names.index(kind) if kind in names else 1, 1)]


def legend(collectives: Sequence[str], present: Sequence[str]) -> list[str]:
    """The kinds drawn, in stacking and legend order."""
    order = [GPU_WORDS["compute"], *(f"in {c}" for c in collectives), "in other collectives",
             GPU_WORDS["launched_late"], GPU_WORDS["no_kernel"], CPU_WORDS["launch"],
             CPU_WORDS["step"]]
    found = set(present)
    return [kind for kind in order if kind in found]


def cpu_intervals(rows: Rows, rank: str) -> list[Interval]:
    """The CPU row without overlaps: each launch call, and the step's annotation around them."""
    mine = [r for r in rows if r["rank"] == rank and r["row"] == "cpu"]
    calls = sorted((float(r["start_us"]), float(r["end_us"])) for r in mine
                   if r["kind"] != "step")
    found: list[Interval] = []
    for r in (r for r in mine if r["kind"] == "step"):
        reach = float(r["start_us"])
        for a, b in calls:
            if a > reach:
                found.append((CPU_WORDS["step"], reach, a))
            found.append((CPU_WORDS["launch"], max(a, reach), b))
            reach = max(reach, b)
        if float(r["end_us"]) > reach:
            found.append((CPU_WORDS["step"], reach, float(r["end_us"])))
    return found


def clipped(intervals: Sequence[Interval], start: float, end: float) -> list[Interval]:
    return [(k, max(a, start), min(b, end)) for k, a, b in intervals if b > start and a < end]


def shifted(intervals: Sequence[Interval], kinds: Sequence[str], origin: float
            ) -> list[tuple[int, float, float]]:
    """The intervals as (kind index, start ms, end ms) from origin."""
    return [(kinds.index(k), (a - origin) / 1000, (b - origin) / 1000) for k, a, b in intervals
            if b > a]


def method(zoom: bool) -> tuple[str, ...]:
    common = ("One step of one run, from profiler_timeline.csv of "
              "bench/analyze/profiler_summary.py. A GPU row: a collective's kernels, other "
              "kernels (computing; a collective wins where they overlap), holes whose next "
              "kernel's launch call began after the hole did (no kernel: next one launched "
              "late) and other time with no kernel; a hole "
              "whose next kernel was already queued is drawn as the work before it.",)
    if not zoom:
        return (*common,
                "A band covers its rank's step from the earliest start of the pair on any "
                "rank; each pixel column is split by the share of its time in each kind, "
                "heights rounded to half a pixel.",
                "With more than two collectives, the one with the most time is named and the "
                "others are drawn together.")
    return (*common,
            "The two ranks: the one with the most time with no kernel before a late launch, "
            "and the one with the least. The stretch: on the second, from the end of the "
            "run of that collective before its longest run to the end of the longest run "
            "(a run: the collective's consecutive kernels, with queued holes joined).",
            "A CPU row: each launch call on the step's thread, and the rest of the step's "
            "CPU annotation.")
