"""Lay out each profiled step's time against the most tokens one rank had in it (step-tokens).

A point per pair of profiler_pairs.csv (a step matched on every rank): x tokens_max, log scale,
y gpu_dur_ms_max; a series per run, no lines. A dashed line marks max_cudagraph_capture_size of
server_config.csv, labelled as a configured value: the run's server flags set it in
--compilation-config. The companion CSV rows hold the values as the analysis wrote them.
"""

from collections.abc import Mapping

import style
from by_level import CsvRow, Rows


def chart(runs: Mapping[str, Rows], colours: Mapping[str, int], limits: Mapping[str, str],
          context: str) -> tuple[style.LineChart, list[CsvRow]]:
    """The chart of the runs' pairs, keyed by legend name, each run's rings in colours[name];
    limits holds each run's max_cudagraph_capture_size as server_config.csv writes it (""
    when missing)."""
    series = [style.Series(name, [(int(r["tokens_max"]), float(r["gpu_dur_ms_max"]))
                                  for r in rows], [], colours[name])
              for name, rows in runs.items()]
    csv_rows = [{"series": name, "pair": r["pair"], "tokens_max": r["tokens_max"],
                 "gpu_dur_ms_max": r["gpu_dur_ms_max"], "prefill_ranks": r["prefill_ranks"],
                 "max_cudagraph_capture_size": limits[name]}
                for name, rows in runs.items() for r in rows]
    most = max(int(r["tokens_max"]) for rows in runs.values() for r in rows)
    ticks = [1.0]
    while ticks[-1] < most:
        ticks.append(ticks[-1] * 4)
    refs = [(float(limit), f"CUDA graphs up to {limit} tokens, as configured")
            for limit in sorted({int(v) for v in limits.values() if v.isdigit()})]
    return style.LineChart(
        title="Step time on the GPUs against the most tokens on one rank",
        subtitle=("A point per profiled step matched on every rank: its longest GPU time and "
                  f"the most tokens one rank had; {context}"),
        note="", x_label="most tokens on one rank, log scale", y_label="step on the GPUs, ms",
        series=series, x_ticks=ticks, connect=False, x_refs=refs,
        method=("One profiled window per run.",
                "Tokens are prompt and generated tokens.",
                "The dashed line is max_cudagraph_capture_size, a configured value: set in "
                "--compilation-config of config/server_argv.txt and read back from the engine "
                "log into server_config.csv.")), csv_rows
