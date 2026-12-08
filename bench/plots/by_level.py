"""Lay out one quantity of summary.csv against the number of clients: a line per run (by-level),
or a group of horizontal bars per level, a bar per run (level-bars).

by-level: a point is a level with a value; the levels are evenly spaced categories. A line is
named beside it, with its value at the last level. level-bars: only the levels where every run
has a value; each bar has its value at its end, and the first group's bars name their run, so
there is no legend; no subtitle: the definition and the model are "# " lines of the CSV. The
rows of the companion CSV hold the values as summary.csv writes them.
"""

from collections.abc import Mapping, Sequence

import style

Rows = Sequence[Mapping[str, str]]
CsvRow = dict[str, str]
# column: (what, axis label, definition, unit)
WORDS = {
    "agg_tok_s": ("Output", "output, tokens/s",
                  "Output: tokens/s from vLLM's generation counter over the steady part of each "
                  "level", "tokens/s"),
    "tpot_p50_ms": ("Time per output token", "time per output token, p50, ms",
                    "Time per output token: median over the steady requests of each level, ms",
                    "ms"),
    "tpot_p95_ms": ("Time per output token, p95", "time per output token, p95, ms",
                    "Time per output token: 95th percentile over the steady requests of each "
                    "level, ms", "ms"),
    "ttft_p50_ms": ("Time to first token", "time to first token, p50, ms",
                    "Time to first token: median over the steady requests of each level, ms",
                    "ms"),
    "ttft_p95_ms": ("Time to first token, p95", "time to first token, p95, ms",
                    "Time to first token: 95th percentile over the steady requests of each "
                    "level, ms", "ms"),
    "max_gap_ms_p50": ("Longest pause in a stream", "longest pause, p50, ms",
                       "A request's longest gap between two streamed chunks after the first, "
                       "median over the steady requests of each level, ms", "ms"),
}
CLIENTS = "A client keeps one request in flight."
X_LABEL = "concurrent clients"
MEASURED = "Measured only at the points; one run per series, one measurement per point."
EP = " + expert parallel"  # as make_charts.layout_name writes it


def chart(runs: Mapping[str, Rows], colours: Mapping[str, int], column: str,
          context: str) -> tuple[style.LineChart, list[CsvRow]]:
    """The chart of column for the runs, keyed by legend name, each line in colours[name],
    and its CSV rows. context ends the subtitle (the model)."""
    what, axis, definition, unit = WORDS[column]
    levels = sorted({int(row["level"]) for rows in runs.values() for row in rows if row[column]})
    series = [style.Series(name, [(int(r["level"]), float(r[column]))
                                  for r in drawn(rows, column)], [], colours[name])
              for name, rows in runs.items()]
    csv_rows = [{"series": name, "level": r["level"], column: r[column]}
                for name, rows in runs.items() for r in drawn(rows, column)]
    return style.LineChart(
        title=f"{what} against the number of clients",
        subtitle=f"{definition}; {context}", note="", x_label=X_LABEL, y_label=axis,
        series=series, x_ticks=levels, x_log=False,
        end_format=lambda v: f"{value_text(v)} {unit}", joint=joint_name,
        method=(MEASURED, CLIENTS)), csv_rows


def bar_chart(runs: Mapping[str, Rows], colours: Mapping[str, int], column: str,
              context: str) -> tuple[style.BarChart, list[CsvRow]]:
    """The level-bars chart of column for the runs, keyed by legend name, each run's bars in
    colours[name], and its CSV rows."""
    what, axis, definition, unit = WORDS[column]
    values = {name: {int(r["level"]): float(r[column]) for r in drawn(rows, column)}
              for name, rows in runs.items()}
    levels = sorted(level for level in next(iter(values.values()))
                    if all(level in found for found in values.values()))
    if not levels:
        raise ValueError(f"no level where every run has {column}")
    groups = [([f"{level:,} clients"], [values[name][level] for name in runs])
              for level in levels]
    csv_rows = [{"series": name, "level": r["level"], column: r[column]}
                for name, rows in runs.items() for r in drawn(rows, column)
                if int(r["level"]) in levels]
    return style.BarChart(
        title=f"{what} at each number of clients", subtitle="", note="", x_label=axis,
        series=list(runs), groups=groups, value_format=lambda v: f"{bar_text(v)} {unit}",
        method=(f"{definition}.", "One run per series, one measurement per bar.", CLIENTS,
                f"Only the levels every run has: {words(levels)}.",
                f"{context[:1].upper()}{context[1:]}."),
        colours=[colours[name] for name in runs], named=True), csv_rows


def drawn(rows: Rows, *columns: str) -> list[Mapping[str, str]]:
    """The rows with a value in every one of the columns."""
    return [row for row in rows if all(row[column] for column in columns)]


def words(levels: Sequence[int]) -> str:
    """16, 64, 256 and 2,048."""
    return style.joined([f"{level:,}" for level in levels])


def bar_text(value: float) -> str:
    """E.g. 1,234, 117, 7.5, 11.0: one decimal under 100, so the bars of a group compare."""
    return f"{value:,.0f}" if value >= 100 else f"{value:.1f}"


def value_text(value: float) -> str:
    """E.g. 1,234, 117, 7.25."""
    return f"{value:,.0f}" if value >= 100 else f"{value:.3g}"


def joint_name(series: Sequence[style.Series]) -> str:
    """Words for lines that coincide: e.g. "tensor parallel, 4 GPUs, with and without expert
    parallel" for one layout with and without it, else their names joined with "and"."""
    return layouts_joined([s.tag or s.name for s in series])


def layouts_joined(names: Sequence[str]) -> str:
    """See joint_name; the same names count once."""
    names = list(dict.fromkeys(names))
    plain = {name.replace(EP, "") for name in names}
    if len(names) == 2 and len(plain) == 1:
        return f"{plain.pop()}, with and without expert parallel"
    return style.joined(names)
