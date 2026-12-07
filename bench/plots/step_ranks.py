"""Lay out one profiled step on every rank as horizontal bars (step-ranks).

From the rows of one pair of profiler_steps.csv: per rank the step on the GPU (gpu_dur_ms),
its time with no kernel running (idle_ms) and, of that, the holes before a kernel launched
late (gaps_launched_late_ms), the step's CPU annotation (cpu_dur_ms) and each collective with
kernels in the pair (<name>_sum_ms), with the rank's tokens and launch counts above its bars.
The kernels' summed time (kernel_sum_ms) is in the CSV, not drawn: with the time without a
kernel beside the step it adds little, and a seventh bar would repeat a colour. The companion
CSV rows hold the values as the analysis wrote them.
"""

import re

import style
from by_level import CsvRow, Rows

BARS = (("gpu_dur_ms", "step on the GPU"), ("idle_ms", "GPU with no kernel running"),
        ("gaps_launched_late_ms", "of that, waiting for a late launch"),
        ("cpu_dur_ms", "step on the CPU"))
RANK = re.compile(r"dp(\d+)_pp(\d+)_tp(\d+)")


def chart(rows: Rows, name: str, pair: str, sizes: tuple[int, int, int], context: str
          ) -> tuple[style.BarChart, list[CsvRow]]:
    """The chart of one pair of one run, named `name`, whose tensor, data and pipeline
    parallel sizes are `sizes`, and its CSV rows."""
    found = [r for r in rows if r["pair"] == pair]
    if not found:
        raise ValueError(f"no pair {pair} in profiler_steps.csv")
    collectives = [c.removesuffix("_n") for c in found[0]
                   if c.endswith("_n") and not c.endswith("_last_n")
                   and any(int(r[c] or 0) > 0 for r in found)]
    columns = [*BARS, *((f"{c}_sum_ms", f"in {c}") for c in collectives)]
    if len(columns) > len(style.PALETTE):
        raise ValueError(f"{len(columns)} bars, more than the {len(style.PALETTE)} colours")
    groups = [([f"{rank_words(r['rank'], sizes)}: {r['context_tokens']} prompt and "
                f"{r['generation_tokens']} generated tokens",
                f"{r['kernel_launches']} kernel launches, {r['graph_launches']} CUDA graph "
                "launches"],
               [float(r[c]) if r[c] else None for c, _ in columns]) for r in found]
    csv_rows = [{"pair": pair, "rank": r["rank"], "context_tokens": r["context_tokens"],
                 "generation_tokens": r["generation_tokens"],
                 "kernel_launches": r["kernel_launches"], "graph_launches": r["graph_launches"],
                 "kernel_sum_ms": r["kernel_sum_ms"], **{c: r[c] for c, _ in columns}}
                for r in found]
    return style.BarChart(
        title="One step on every rank: GPU time, CPU time and collectives",
        subtitle=(f"Step {pair} of the profiled window, matched on every rank by its start; "
                  f"server {name}; {context}"),
        note="", x_label="ms", series=[name for _, name in columns], groups=groups,
        value_format=lambda v: f"{v:.1f}",
        method=("One step of one run.",
                "GPU with no kernel running: the step's time outside the union of its kernels' "
                "intervals (idle_ms). Waiting for a late launch: the holes between kernels "
                "whose next kernel's launch call began after the hole did "
                "(gaps_launched_late_ms); the rest of the time without a kernel had its next "
                "kernel already queued, or lies after the last kernel.",
                "The CPU step is the step's annotation on the CPU. kernel_sum_ms, not drawn, "
                "sums the kernels its calls launched, the collectives' kernels included.",
                "Kernel launches count cudaLaunchKernel, cudaLaunchKernelExC, cuLaunchKernelEx "
                "and cuLaunchKernel.")), csv_rows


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
