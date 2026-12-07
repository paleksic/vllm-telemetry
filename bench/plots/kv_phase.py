"""Lay out KV pages per running request and preemptions through one load phase (kv-phase).

Two panels on the tenths of the load phase of one level, a line per run, from the engine "all"
rows of server_phases.csv: kv_pages_per_running_all_groups median_d1..median_d10 above,
preemptions delta_d1..delta_d10 below. A phase the run's stop left open (window interrupted)
is named so in the legend. The companion CSV rows hold the values as the analysis wrote them.
"""

from collections.abc import Mapping

import style
from by_level import CLIENTS, CsvRow, Rows

KV, PREEMPT = "kv_pages_per_running_all_groups", "preemptions"
TENTHS = range(1, 11)


def chart(runs: Mapping[str, Rows], colours: Mapping[str, int], level: str, context: str,
          note: str) -> tuple[style.StackedChart, list[CsvRow]]:
    """The chart of one level of the runs, keyed by legend name, each run's lines in
    colours[name], and its CSV rows."""
    kv: list[style.Series] = []
    preempt: list[style.Series] = []
    csv_rows: list[CsvRow] = []
    cut = False
    for name, rows in runs.items():
        values = {(r["quantity"], r["stat"]): r["value"] for r in rows
                  if r["phase"] == "load" and r["level"] == level and r["engine"] == "all"}
        if not values:
            raise ValueError(f"{name}: no load phase of level {level} in server_phases.csv")
        interrupted = values.get(("window", "interrupted")) == "1"
        cut = cut or interrupted
        shown = f"{name}, interrupted" if interrupted else name
        pages = [values.get((KV, f"median_d{i}"), "") for i in TENTHS]
        counts = [values.get((PREEMPT, f"delta_d{i}"), "") for i in TENTHS]
        kv.append(style.Series(shown, [(i, float(v)) for i, v in zip(TENTHS, pages) if v], [],
                               colours[name]))
        preempt.append(style.Series(shown, [(i, float(v)) for i, v in zip(TENTHS, counts) if v],
                                    [], colours[name]))
        csv_rows += [{"series": name, "level": level, "tenth": str(i), f"{KV}_median": p,
                      f"{PREEMPT}_delta": c, "interrupted": "1" if interrupted else ""}
                     for i, p, c in zip(TENTHS, pages, counts)]
    ticks = [float(i) for i in TENTHS]
    open_note = ("Interrupted: the run was stopped; the phase ends at its last /metrics sample."
                 if cut else "")
    return style.StackedChart(
        title=f"KV pages per running request and preemptions through the load phase, "
              f"{int(level):,} clients",
        subtitle=("Per tenth of the load phase, over all engines: the median of the KV pages "
                  "a running request holds, summed over all KV cache groups, and the "
                  f"preemptions counted in that tenth; {CLIENTS}; {context}"),
        note="\n".join(part for part in (open_note, note) if part),
        x_label="tenth of the load phase",
        panels=[style.LineChart("", "", "", "", "KV pages per running request, median", kv,
                                ticks, x_log=False),
                style.LineChart("", "", "", "", "preemptions in the tenth", preempt, ticks,
                                x_log=False)]), csv_rows
