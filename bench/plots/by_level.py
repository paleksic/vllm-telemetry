"""Lay out one column of summary.csv against the load level: one line per run (by-level).

A point is a level with a value in that column; a run without the level has no point there and
an empty cell in the table. The table holds the values as summary.csv writes them.
"""

from collections.abc import Mapping, Sequence

import style

Rows = Sequence[Mapping[str, str]]


def chart(runs: Mapping[str, Rows], column: str) -> style.Chart:
    """The chart of column for the runs, keyed by label, in the given order."""
    levels = sorted({int(row["level"]) for rows in runs.values() for row in rows if row[column]})
    series = [style.Series(label, [(int(row["level"]), float(row[column]))
                                   for row in rows if row[column]])
              for label, rows in runs.items()]
    cells = [(label, [value_at(rows, level, column) for level in levels])
             for label, rows in runs.items()]
    return style.Chart(
        title=f"{column} by load level",
        subtitle="From summary/summary.csv of each run; one line per run",
        x_label="clients (C), log2 scale", y_label=column, series=series,
        table=style.Table([f"C={level}" for level in levels], cells), x_ticks=levels)


def value_at(rows: Rows, level: int, column: str) -> str:
    """The column's text at the level, or "" when the run has no such level."""
    return next((row[column] for row in rows if int(row["level"]) == level), "")
