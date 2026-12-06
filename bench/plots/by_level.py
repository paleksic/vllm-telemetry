"""Lay out one quantity of summary.csv against the number of clients: a line per run (by-level).

A point is a level with a value; its label is that value rounded as the axis reads it. The rows
of the companion CSV hold the values as summary.csv writes them, next to the labels drawn.
"""

from collections.abc import Mapping, Sequence

import style

Rows = Sequence[Mapping[str, str]]
CsvRow = dict[str, str]
# column: (what, axis label, definition, label format)
WORDS = {
    "agg_tok_s": ("Output", "output, tokens/s",
                  "Output: tokens/s from vLLM's generation counter over the steady part of each "
                  "level", "{:.0f}"),
    "tpot_p50_ms": ("Time per output token", "time per output token, p50, ms",
                    "Time per output token: median over the steady requests of each level, ms",
                    "{:.1f}"),
    "tpot_p95_ms": ("Time per output token, p95", "time per output token, p95, ms",
                    "Time per output token: 95th percentile over the steady requests of each "
                    "level, ms", "{:.1f}"),
    "ttft_p50_ms": ("Time to first token", "time to first token, p50, ms",
                    "Time to first token: median over the steady requests of each level, ms",
                    "{:.0f}"),
    "ttft_p95_ms": ("Time to first token, p95", "time to first token, p95, ms",
                    "Time to first token: 95th percentile over the steady requests of each "
                    "level, ms", "{:.0f}"),
}
CLIENTS = "a client keeps one request in flight"
MEASURED = ("Measured only at the points; a line only joins the points of one series, nothing "
            "was measured between them; one run per series, one measurement per point.")


def chart(runs: Mapping[str, Rows], column: str, context: str,
          note: str) -> tuple[style.LineChart, list[CsvRow]]:
    """The chart of column for the runs, keyed by legend name, and its CSV rows. context ends
    the subtitle (the model); note is added to the note (settings that differ)."""
    what, axis, definition, label = WORDS[column]
    levels = sorted({int(row["level"]) for rows in runs.values() for row in rows if row[column]})
    series = [style.Series(name, [(int(r["level"]), float(r[column])) for r in kept],
                           [label.format(float(r[column])) for r in kept])
              for name, kept in ((name, drawn(rows, column)) for name, rows in runs.items())]
    csv_rows = [{"series": s.name, "level": r["level"], column: r[column], "label": text}
                for s, rows in zip(series, runs.values(), strict=True)
                for r, text in zip(drawn(rows, column), s.labels, strict=True)]
    return style.LineChart(
        title=f"{what} at {words(levels)} clients, by server configuration",
        subtitle=f"{definition}; {CLIENTS}; {context}", note=f"{MEASURED} {note}".strip(),
        x_label="clients, log scale", y_label=axis, series=series, x_ticks=levels), csv_rows


def drawn(rows: Rows, *columns: str) -> list[Mapping[str, str]]:
    """The rows with a value in every one of the columns."""
    return [row for row in rows if all(row[column] for column in columns)]


def words(levels: Sequence[int]) -> str:
    """16, 64, 256 and 512."""
    text = [str(level) for level in levels]
    return text[0] if len(text) == 1 else f"{', '.join(text[:-1])} and {text[-1]}"
