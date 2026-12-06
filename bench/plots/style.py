"""Draw a line chart with a table of its numbers under it, as an SVG; every matplotlib call.

A chart is a title, a subtitle, one line of points per series and a table whose cells are the
numbers drawn, copied as text from the run's files. The same inputs give the same bytes: the SVG
has no date and a fixed hash salt, and text stays text (svg.fonttype none).

matplotlib 3.11.2 types **kwargs of its drawing calls as unknown, so each such call carries an
ignore of pyright's reportUnknownMemberType (project rule 8); they stay in this module.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox

WIDTH, PLOT_H, ROW_H, TOP_H, AXIS_H = 760, 360, 22, 70, 60  # px; at 72 dpi 1 pt = 1 px
DPI = 72
COLOURS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8e5bd6", "#52514e")
TEXT, MUTED, GRID = "#0b0b0b", "#6b6a66", "#e1e0d9"
LEFT, RIGHT = 0.1, 0.97  # the plot's edges, as fractions of the width

mpl.rcParams["svg.fonttype"] = "none"
mpl.rcParams["svg.hashsalt"] = "vllm-telemetry"
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.size"] = 12


@dataclass(frozen=True)
class Series:
    """One line: its name in the legend, its points (x, y) and an optional label per point."""
    name: str
    points: Sequence[tuple[float, float]]
    point_labels: Sequence[str] = ()


@dataclass(frozen=True)
class Table:
    """The numbers under the plot: column headers, then rows of (row header, cells)."""
    columns: Sequence[str]
    rows: Sequence[tuple[str, Sequence[str]]]


@dataclass(frozen=True)
class Chart:
    """Everything one chart shows. x_ticks given: a log2 x axis with those ticks."""
    title: str
    subtitle: str
    x_label: str
    y_label: str
    series: Sequence[Series]
    table: Table
    x_ticks: Sequence[float] = ()


def draw(chart: Chart, out: Path) -> None:
    """Write the chart to out, an .svg file in an existing folder."""
    table_h = ROW_H * (len(chart.table.rows) + 1)
    height = TOP_H + PLOT_H + AXIS_H + table_h
    figure = Figure(figsize=(WIDTH / DPI, height / DPI), dpi=DPI)
    figure.subplots_adjust(left=LEFT, right=RIGHT, top=1 - TOP_H / height,
                           bottom=(table_h + AXIS_H) / height)
    add_heading(figure, height, chart.title, chart.subtitle)
    plot = figure.add_subplot()
    for index, series in enumerate(chart.series):
        add_series(plot, series, COLOURS[index % len(COLOURS)])
    add_axes_texts(plot, chart)
    add_table(figure, (0.02, 8 / height, RIGHT - 0.02, table_h / height), chart.table)
    figure.savefig(  # pyright: ignore[reportUnknownMemberType]
        out, format="svg", metadata={"Date": None})


def add_heading(figure: Figure, height: float, title: str, subtitle: str) -> None:
    figure.text(  # pyright: ignore[reportUnknownMemberType]
        0.02, 1 - 28 / height, title, fontsize=16, fontweight="bold", color=TEXT)
    figure.text(  # pyright: ignore[reportUnknownMemberType]
        0.02, 1 - 50 / height, subtitle, color=MUTED)


def add_series(plot: Axes, series: Series, colour: str) -> None:
    """The series' line with a dot per point, and each point's label beside it."""
    xs, ys = [x for x, _ in series.points], [y for _, y in series.points]
    plot.plot(  # pyright: ignore[reportUnknownMemberType]
        xs, ys, color=colour, marker="o", label=series.name)
    if not series.point_labels:
        return
    for point, label in zip(series.points, series.point_labels, strict=True):
        plot.annotate(  # pyright: ignore[reportUnknownMemberType]
            label, point, xytext=(6, 4), textcoords="offset points", color=colour, fontsize=10)


def add_axes_texts(plot: Axes, chart: Chart) -> None:
    """Axis scale, ticks, labels, grid and legend."""
    if chart.x_ticks:
        plot.set_xscale("log", base=2)  # pyright: ignore[reportUnknownMemberType]
        plot.set_xticks(  # pyright: ignore[reportUnknownMemberType]
            chart.x_ticks, [f"{x:g}" for x in chart.x_ticks])
        plot.minorticks_off()
    plot.set_xlabel(chart.x_label, color=MUTED)  # pyright: ignore[reportUnknownMemberType]
    plot.set_ylabel(chart.y_label, color=MUTED)  # pyright: ignore[reportUnknownMemberType]
    plot.grid(True, color=GRID)  # pyright: ignore[reportUnknownMemberType]
    plot.legend(frameon=False)  # pyright: ignore[reportUnknownMemberType]


def add_table(figure: Figure, box: tuple[float, float, float, float], table: Table) -> None:
    """The table in its own axes without frame, at box (left, bottom, width, height); the
    first column holds the row headers, so the whole table stays inside the box."""
    holder = figure.add_axes(box)  # pyright: ignore[reportUnknownMemberType]
    holder.set_axis_off()
    drawn = holder.table(  # pyright: ignore[reportUnknownMemberType]
        cellText=[[name, *cells] for name, cells in table.rows], colLabels=["", *table.columns],
        cellLoc="right", bbox=Bbox.from_bounds(0, 0, 1, 1))
    drawn.auto_set_font_size(False)
    drawn.set_fontsize(11)
