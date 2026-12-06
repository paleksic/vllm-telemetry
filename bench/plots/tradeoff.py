"""Lay out output against time per output token: a point per load level, a line per run.

x is tpot_p50_ms and y agg_tok_s of summary.csv; the label at a point is its level. A level
without one of the two values has no point. The table holds both values as summary.csv writes
them, two rows per run.
"""

from collections.abc import Mapping, Sequence

import style
from by_level import value_at

Rows = Sequence[Mapping[str, str]]
X, Y = "tpot_p50_ms", "agg_tok_s"


def chart(runs: Mapping[str, Rows]) -> style.Chart:
    """The chart of the runs, keyed by label, in the given order."""
    series = [style.Series(label, [(float(row[X]), float(row[Y])) for row in drawn(rows)],
                           [f"C={row['level']}" for row in drawn(rows)])
              for label, rows in runs.items()]
    levels = sorted({int(row["level"]) for rows in runs.values() for row in drawn(rows)})
    cells = [(f"{label} {column}", [value_at(rows, level, column) for level in levels])
             for label, rows in runs.items() for column in (X, Y)]
    return style.Chart(
        title="Output against time per output token",
        subtitle=f"From summary/summary.csv of each run: {Y} against {X}; one point per level",
        x_label=f"{X} (median time per output token, ms)",
        y_label=f"{Y} (output tokens/s)", series=series,
        table=style.Table([f"C={level}" for level in levels], cells))


def drawn(rows: Rows) -> list[Mapping[str, str]]:
    """The rows with both values."""
    return [row for row in rows if row[X] and row[Y]]
