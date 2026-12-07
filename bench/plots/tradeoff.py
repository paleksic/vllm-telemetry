"""Lay out output against time per output token: a point per load level, a line per run.

x is tpot_p50_ms and y agg_tok_s of summary.csv; the label at a point is its number of clients.
A level without one of the two values has no point. The companion CSV rows hold both values as
summary.csv writes them.
"""

from collections.abc import Mapping

import style
from by_level import CLIENTS, MEASURED, CsvRow, Rows, drawn, joint_name

X, Y = "tpot_p50_ms", "agg_tok_s"


def chart(runs: Mapping[str, Rows], colours: Mapping[str, int],
          context: str) -> tuple[style.LineChart, list[CsvRow]]:
    """The chart of the runs, keyed by legend name, each line in colours[name], and its CSV
    rows. context ends the subtitle (the model)."""
    series = [style.Series(name, [(float(r[X]), float(r[Y])) for r in drawn(rows, X, Y)],
                           [r["level"] for r in drawn(rows, X, Y)], colours[name])
              for name, rows in runs.items()]
    csv_rows = [{"series": name, "level": r["level"], X: r[X], Y: r[Y], "label": r["level"]}
                for name, rows in runs.items() for r in drawn(rows, X, Y)]
    return style.LineChart(
        title="Output against time per output token, by server layout",
        subtitle=("Output tokens/s from vLLM's generation counter; the number at a point is "
                  f"its clients; {context}"),
        note="", x_label="time per output token, median over the steady requests, ms",
        y_label="output, tokens/s",
        series=series, joint=joint_name, method=(MEASURED, CLIENTS)), csv_rows
