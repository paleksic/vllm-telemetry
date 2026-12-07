"""Lay out output against time per output token: a point per load level, a line per run.

x is tpot_p50_ms and y agg_tok_s of summary.csv; the label at a point is its number of clients.
A level without one of the two values has no point. The companion CSV rows hold both values as
summary.csv writes them.
"""

from collections.abc import Mapping

import style
from by_level import CLIENTS, MEASURED, CsvRow, Rows, drawn, words

X, Y = "tpot_p50_ms", "agg_tok_s"


def chart(runs: Mapping[str, Rows], colours: Mapping[str, int], context: str,
          note: str) -> tuple[style.LineChart, list[CsvRow]]:
    """The chart of the runs, keyed by legend name, each line in colours[name], and its CSV
    rows. context ends the subtitle (the model); note is added to the note (settings that
    differ)."""
    series = [style.Series(name, [(float(r[X]), float(r[Y])) for r in drawn(rows, X, Y)],
                           [r["level"] for r in drawn(rows, X, Y)], colours[name])
              for name, rows in runs.items()]
    levels = sorted({int(r["level"]) for rows in runs.values() for r in drawn(rows, X, Y)})
    csv_rows = [{"series": name, "level": r["level"], X: r[X], Y: r[Y], "label": r["level"]}
                for name, rows in runs.items() for r in drawn(rows, X, Y)]
    return style.LineChart(
        title=f"Output against time per output token at {words(levels)} clients",
        subtitle=("Output: tokens/s from vLLM's generation counter; time per output token: "
                  f"median over the steady requests, ms; the number at a point is the number "
                  f"of clients; {CLIENTS}; {context}"),
        note=f"{MEASURED}\n{note}".strip(), x_label="time per output token, p50, ms",
        y_label="output, tokens/s", series=series), csv_rows
