"""Lay out one profiled step on every rank as horizontal bars (step-ranks).

From the rows of one pair of profiler_steps.csv: per rank the step on the GPU (gpu_dur_ms),
the step's CPU annotation (cpu_dur_ms), the kernels its calls launched (kernel_sum_ms, the
collectives' kernels included) and each collective with kernels in the pair (<name>_sum_ms),
with the rank's tokens and launch counts above its bars. The companion CSV rows hold the
values as the analysis wrote them.
"""

import re

import style
from by_level import CsvRow, Rows

BARS = (("gpu_dur_ms", "step on the GPU"), ("cpu_dur_ms", "step on the CPU"),
        ("kernel_sum_ms", "kernels launched, collectives included"))
RANK = re.compile(r"dp(\d+)_pp(\d+)_tp(\d+)")


def chart(rows: Rows, name: str, pair: str, sizes: tuple[int, int, int], context: str
          ) -> tuple[style.BarChart, list[CsvRow]]:
    """The chart of one pair of one run, named `name`, whose tensor, data and pipeline
    parallel sizes are `sizes`, and its CSV rows."""
    found = [r for r in rows if r["pair"] == pair]
    if not found:
        raise ValueError(f"no pair {pair} in profiler_steps.csv")
    collectives = [c.removesuffix("_n") for c in found[0]
                   if c.endswith("_n") and any(int(r[c] or 0) > 0 for r in found)]
    columns = [*BARS, *((f"{c}_sum_ms", f"in {c}") for c in collectives)]
    groups = [([f"{rank_words(r['rank'], sizes)}: {r['context_tokens']} prompt and "
                f"{r['generation_tokens']} generated tokens",
                f"{r['kernel_launches']} kernel launches, {r['graph_launches']} CUDA graph "
                "launches"],
               [float(r[c]) if r[c] else None for c, _ in columns]) for r in found]
    csv_rows = [{"pair": pair, "rank": r["rank"], "context_tokens": r["context_tokens"],
                 "generation_tokens": r["generation_tokens"],
                 "kernel_launches": r["kernel_launches"], "graph_launches": r["graph_launches"],
                 **{c: r[c] for c, _ in columns}} for r in found]
    return style.BarChart(
        title="One step on every rank: GPU time, CPU time and collectives",
        subtitle=(f"Server: {name}; step {pair} of the profiled window, matched on every rank "
                  "by its start; "
                  "the CPU step is the step's annotation on the CPU, its kernels those its "
                  f"calls launched; ms; {context}"),
        note="One step of one run. The kernels' time includes the collectives' kernels.",
        x_label="ms", series=[name for _, name in columns], groups=groups,
        value_format=lambda v: f"{v:.1f}"), csv_rows


def rank_words(rank: str, sizes: tuple[int, int, int]) -> str:
    """E.g. "data parallel rank 1" from dp1_pp0_tp0_..."""
    found = RANK.search(rank)
    if not found:
        return rank
    dp, pp, tp = (int(v) for v in found.groups())
    parts = [f"{kind} parallel rank {index}" for kind, index, size in
             (("data", dp, sizes[1]), ("tensor", tp, sizes[0]), ("pipeline", pp, sizes[2]))
             if size > 1]
    return ", ".join(parts) or "the only rank"
