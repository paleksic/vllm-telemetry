"""Draw a chart in the blog's look as an SVG; every matplotlib call of bench/plots.

Five forms: lines (LineChart), line panels one under the other (StackedChart), horizontal bars
in groups (BarChart), panels of coloured cells (CellChart) and bands over time
(TimelineChart); draw() takes any of them.

The look is that of the published beyondthegpu figures (post4/nvlink-per-token.svg): 711 px
wide, one axes covering the figure in px from the top left (72 dpi, 1 pt = 1 px), a title of
one line 18 px at weight 600, a subtitle of at most two lines, legend 15 px, ticks, labels and
a note of at most one line 14 px, lines 1.8 px, the blog's font stack. Every colour has a light
and a dark value; the SVG draws the light one and takes the dark one under
prefers-color-scheme: dark, as the blog's figures do. A one-panel line chart names its lines
beside them, with the value at the last point, when the words fit off the data and the grid
lines; else it keeps its legend. Text stays text (svg.fonttype none); the same chart gives
the same bytes (no date, fixed hash salt).

matplotlib 3.11.2 types **kwargs of its drawing calls as unknown, so each such call carries an
ignore of pyright's reportUnknownMemberType (project rule 8); they stay in this module.
"""

import itertools
import logging
import math
import re
import textwrap
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from io import StringIO
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from matplotlib.ticker import MaxNLocator

Colour = tuple[str, str]  # light, dark
# The blog's colours (post4/nvlink-per-token.svg), light and dark; it has no dark value for
# purple and NEUTRAL, so those two are ours.
BG, TEXT, STRONG = ("#fcfcfb", "#1a1a19"), ("#52514e", "#c3c2b7"), ("#0b0b0b", "#f0efec")
MUTED, GRID, AXIS = ("#898781", "#898781"), ("#e1e0d9", "#2c2c2a"), ("#c3c2b7", "#383835")
PALETTE = (("#2a78d6", "#3987e5"), ("#eb6834", "#d95926"), ("#1baf7a", "#199e70"),
           ("#eda100", "#c98500"), ("#8a5cd6", "#9a70e0"), ("#52514e", "#c3c2b7"))
NEUTRAL = ("#eeede8", "#2c2c2a")  # the middle of a diverging cell scale
COLOUR_NAMES = ("blue", "orange", "green", "yellow", "purple", "grey")  # PALETTE in words
LAYOUT_COLOURS = {"tensor parallel": 0, "tensor parallel + expert parallel": 1,
                  "data parallel + expert parallel": 2, "data parallel": 3}  # PALETTE index
REPEAT_COLOUR = 4  # a second run of a layout in one chart

WIDTH, LEFT, RIGHT = 711, 64, 20
PLOT_W, PLOT_H = WIDTH - LEFT - RIGHT, 250
LINE_H = 18  # baseline to baseline of 14 px lines
SMALL_LINE_H = 14  # baseline to baseline of small lines
CORE = 40  # px from a group's median point within which a point is in its core
SUBTITLE_LINES, NOTE_LINES = 2, 1  # the most lines each may take; a title takes one
LINE_W = 1.8  # px, as the blog's .l1-.l4
X_END = 1.03  # a linear x axis ends this far past the largest value
LOG_PAD = 0.25  # octaves a log x axis reaches past the outer ticks
FONT = "font-family: system-ui, -apple-system, 'Segoe UI', sans-serif"  # the blog's stack
DASHES = (6, 4)  # px on, px off
PANEL_H = 150  # one panel of a StackedChart
BAR_H, BAR_GAP, VALUE_W = 12, 3, 72  # a bar, the space under it, room for its value
CELL_H, CELL_GAP, SCALE_W = 7, 24, 300  # a cell row, the space between panels, the scale bar
CELL_GAMMA = 0.7  # a cell's opacity is its distance from centre, scaled to 0..1, to this power
MARK_ROOM = 36  # px from the panels' names to their cells with marks (else 12)
BAND_H, BAND_STEP = 22, 0.5  # a TimelineChart band; px its kinds' heights are rounded to
KINDS = {"title": (18, 600, STRONG), "base": (15, "normal", TEXT), "small": (14, "normal", MUTED)}
CHAR_W = {"title": 18 * 0.55, "small": 14 * 0.55, "base": 8.0}  # px per character, estimated
LINE_GAP = 6  # px between a line and the words beside it
NEAR = 12  # px the words beside a line keep from every other line
# Places tried for a point's label, (dx, dy, anchor), in this order (inference-lab tradeoff.py).
LABEL_PLACES = ((8, -8, "start"), (8, 17, "start"), (-8, -8, "end"), (-8, 17, "end"),
                (0, -12, "middle"), (0, 24, "middle"), (12, 4, "start"), (-12, 4, "end"),
                (16, -18, "start"), (-16, -18, "end"), (16, 28, "start"), (-16, 28, "end"),
                # then further up and down, for points that lie within a few px of each other
                *((dx, dy, anchor) for step in (16, 32, 48)
                  for dx, anchor in ((8, "start"), (-8, "end")) for dy in (-8 - step, 17 + step)))
END_NUDGES = (0, -5, 5, -10, 10)  # px a value at a line's end may move up or down
ANCHORS = {"start": "left", "middle": "center", "end": "right"}

mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["DejaVu Sans", "Helvetica", "Arial"]
mpl.rcParams["svg.fonttype"] = "none"
mpl.rcParams["svg.hashsalt"] = "vllm-telemetry"
# DejaVu Sans has no weight 600: matplotlib measures with 700, warns, and writes 600.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 in px
Point = tuple[float, float]


class NoRoom(Exception):
    """The words beside a line have no place off the data."""


def number_text(value: float) -> str:
    """E.g. 0.25, 512, 16,384."""
    return f"{value:,g}"


@dataclass(frozen=True)
class Series:
    """One line: its legend name, its points (x, y) and the label written at each point, or
    no labels at all; colour is a palette index (-1: the series' own), dashed its style, tag
    the words beside the line ("": its name)."""
    name: str
    points: Sequence[Point]
    labels: Sequence[str]
    colour: int = -1
    dashed: bool = False
    tag: str = ""


def joined(texts: Sequence[str]) -> str:
    """a, b and c."""
    return texts[0] if len(texts) == 1 else f"{', '.join(texts[:-1])} and {texts[-1]}"


def tags_joined(series: Sequence[Series]) -> str:
    return joined(list(dict.fromkeys(s.tag or s.name for s in series)))


@dataclass(frozen=True)
class LineChart:
    """A line chart. x_ticks given: x is log2 (x_log) or categories, evenly spaced, a tick
    each; else linear from 0 to just past the largest x. A series without labels has none at
    its points; connect False draws the rings only, rings False the lines only. x_end ends a
    linear x axis there instead of just past the largest x, so panels can share it; y_end makes
    the y axis reach at least that value. x_refs are dashed vertical lines with a label (none
    when ""), ending at the line, or starting there when that would leave the plot or cover
    another label, a line lower when neither fits; key
    adds legend entries for line styles (name, dashed). end_format writes the value
    at a line's last point, start_format above its first; joint names lines that coincide as
    drawn, beside them, or after the value at the end with named_end. legend_note is added to
    the note when the chart keeps its legend. groups are words written beside a group of
    points (points, text), by most of them (core()), on their side of every reference line,
    off every point, line, reference and label, in two lines where one does not fit; legend
    False draws none. method holds the notes for the CSV beside the chart; it is not drawn."""
    title: str
    subtitle: str
    note: str
    x_label: str
    y_label: str
    series: Sequence[Series]
    x_ticks: Sequence[float] = ()
    x_log: bool = True
    connect: bool = True
    x_refs: Sequence[tuple[float, str]] = ()
    key: Sequence[tuple[str, bool]] = ()
    y_format: Callable[[float], str] = number_text
    end_format: Callable[[float], str] | None = None
    start_format: Callable[[float], str] | None = None
    named_end: bool = False
    joint: Callable[[Sequence[Series]], str] = tags_joined
    legend_note: str = ""
    groups: Sequence[tuple[Sequence[Point], str]] = ()
    legend: bool = True
    rings: bool = True
    x_end: float | None = None
    y_end: float | None = None
    method: Sequence[str] = ()


@dataclass(frozen=True)
class StackedChart:
    """Line panels one under the other on the same x; the legend is the first panel's. Of a
    panel only y_label, series and the x settings are used."""
    title: str
    subtitle: str
    note: str
    x_label: str
    panels: Sequence[LineChart]
    method: Sequence[str] = ()


@dataclass(frozen=True)
class BarChart:
    """Horizontal bars in groups, a bar per series and its value at its end. A group has label
    lines (the first in the legend's size) and a value or None per series. colours holds a
    palette index per series (none: the series' index). named draws no legend: the first
    group's bars carry their series' name after the value."""
    title: str
    subtitle: str
    note: str
    x_label: str
    series: Sequence[str]
    groups: Sequence[tuple[Sequence[str], Sequence[float | None]]]
    value_format: Callable[[float], str] = number_text
    method: Sequence[str] = ()
    colours: Sequence[int] = ()
    named: bool = False


def scale_text(value: float) -> str:
    """E.g. 0.25, 0.589."""
    return f"{value:.3g}"


@dataclass(frozen=True)
class CellChart:
    """Panels of cells side by side, rows by columns each, on one diverging scale from low to
    high: centre in a neutral shade, blue below it, orange above, both full at the farther of
    low and high from centre (cell()). A value outside low..high is an error. value_format
    writes the scale's values and the marks'. marks are cells (panel, row, column), each
    outlined, with its value written above its panel and a line down to it, and its row
    number beside its panel."""
    title: str
    subtitle: str
    note: str
    row_label: str
    col_label: str
    scale_label: str
    panels: Sequence[tuple[str, Sequence[Sequence[float]]]]  # name, rows of values
    col_names: Sequence[str]
    row_ticks: Sequence[int]
    centre: float
    low: float
    high: float
    method: Sequence[str] = ()
    value_format: Callable[[float], str] = scale_text
    marks: Sequence[tuple[int, int, int]] = ()


@dataclass(frozen=True)
class TimelineChart:
    """Bands on one time axis, from 0 to end in the unit x_label names: per row its label,
    written above it, and its intervals (index into kinds, start, end), which must not
    overlap. Each pixel column of a band is split bottom up among the kinds, in the order of
    kinds, by the share of the column's time each takes; time without an interval stays empty
    (in GRID with track). kinds are the legend's (name, colour); one that fills no pixel is
    left out of it. right holds a text per row, written above its band at the right edge. A
    row whose index is in spaced has more room above it. marks are moments (time, text): a
    dashed line down through the bands under its text, each text on its own line above the
    rows, in the order that lets the fewest lines cross a text."""
    title: str
    subtitle: str
    note: str
    x_label: str
    kinds: Sequence[tuple[str, Colour]]
    rows: Sequence[tuple[str, Sequence[tuple[int, float, float]]]]
    end: float
    spaced: Sequence[int] = ()
    right: Sequence[str] = ()
    marks: Sequence[tuple[float, str]] = ()
    track: bool = False
    method: Sequence[str] = ()


Chart = LineChart | StackedChart | BarChart | CellChart | TimelineChart


class Canvas:
    """What is drawn, kept until the height is known; save() renders it in drawing order."""

    def __init__(self) -> None:
        self.texts: list[tuple[float, float, str, str, str, Colour]] = []
        self.lines: list[tuple[list[float], list[float], Colour, float,
                               tuple[float, float] | None]] = []
        self.rects: list[tuple[float, float, float, float, Colour, float]] = []
        self.swatches: list[tuple[float, float, Colour]] = []
        self.rings: list[tuple[float, float, Colour]] = []

    def text(self, x: float, y: float, value: str, kind: str, anchor: str = "start",
             colour: Colour | None = None) -> None:
        self.texts.append((x, y, value, kind, anchor, colour or KINDS[kind][2]))

    def line(self, xs: list[float], ys: list[float], colour: Colour, width: float = 1,
             dashes: tuple[float, float] | None = None) -> None:
        self.lines.append((xs, ys, colour, width, dashes))

    def rect(self, x: float, y: float, width: float, height: float, colour: Colour,
             alpha: float = 1.0) -> None:
        self.rects.append((x, y, width, height, colour, alpha))

    def colours(self) -> list[Colour]:
        return [BG, *(c for *_, c in self.texts), *(c for _, _, c, _, _ in self.lines),
                *(c for *_, c, _ in self.rects), *(c for *_, c in self.swatches),
                *(c for *_, c in self.rings)]

    def save(self, path: Path, height: float) -> None:
        figure = Figure(figsize=(WIDTH / 72, height / 72), dpi=72, facecolor=BG[0])
        axes = figure.add_axes((0, 0, 1, 1))  # pyright: ignore[reportUnknownMemberType]
        axes.set_xlim(0, WIDTH)
        axes.set_ylim(height, 0)
        axes.set_axis_off()
        for xs, ys, colour, width, dashes in self.lines:
            axes.plot(  # pyright: ignore[reportUnknownMemberType]
                xs, ys, color=colour[0], linewidth=width, solid_capstyle="butt",
                solid_joinstyle="round", dashes=dashes or (None, None))
        for x, y, w, h, colour, alpha in self.rects:  # over the grid, which lines draw
            axes.add_patch(Rectangle((x, y), w, h, linewidth=0, facecolor=colour[0],
                                     alpha=alpha, zorder=2.5))
        for x, y, colour in self.swatches:
            axes.add_patch(FancyBboxPatch((x, y), 10, 10, boxstyle="round,pad=0,rounding_size=2",
                                          linewidth=0, facecolor=colour[0]))
        for x, y, colour in self.rings:
            axes.add_patch(Circle((x, y), 3, fill=False, edgecolor=colour[0], linewidth=3))
        for x, y, value, kind, anchor, colour in self.texts:
            size, weight, _ = KINDS[kind]
            axes.text(  # pyright: ignore[reportUnknownMemberType]
                x, y, value, fontsize=size, fontweight=weight, color=colour[0],
                va="baseline", ha=ANCHORS[anchor])
        stream = StringIO()
        figure.savefig(  # pyright: ignore[reportUnknownMemberType]
            stream, format="svg", metadata={"Date": None})
        path.write_text(themed(stream.getvalue(), height, self.colours()), encoding="utf-8")


def themed(svg: str, height: float, colours: Iterable[Colour]) -> str:
    """The SVG in CSS px, in the blog's font, with the dark value of each colour drawn."""
    # Keep the backend's viewBox; give the size in CSS px, as the blog's figures do.
    size = f'width="{WIDTH}pt" height="{height:g}pt"'
    if size not in svg:
        raise ValueError(f"no {size} in the SVG to give in px")
    svg = svg.replace(size, size.replace("pt", "px"), 1)
    # matplotlib quotes every family name but its own aliases, so it cannot write the CSS
    # keyword system-ui; it measures with DejaVu Sans, the browser draws with the blog's.
    svg, count = re.subn(r"font-family: [^;\"]*", FONT, svg)
    if not count:
        raise ValueError("no font-family in the SVG to replace")
    if svg.count("</style>") != 1:
        raise ValueError("not one <style> in the SVG to add the dark colours to")
    return svg.replace("</style>", f"\n{dark_css(colours)}\n</style>", 1)


def dark_css(colours: Iterable[Colour]) -> str:
    """Rules that give each light colour its dark value under prefers-color-scheme: dark;
    !important, as matplotlib writes the colours into each element's style attribute (literal
    values, not var(): Apple's CoreSVG draws var() black, inference-lab DECISIONS.md)."""
    dark: dict[str, str] = {}
    for light, night in colours:
        if dark.setdefault(light, night) != night:
            raise ValueError(f"{light} has two dark values, {dark[light]} and {night}")
    rules = [f'[style*="{part}: {light}"] {{ {part}: {night} !important; }}'
             for light, night in sorted(dark.items()) if light != night
             for part in ("fill", "stroke")]
    return "@media (prefers-color-scheme: dark) {\n" + "\n".join(rules) + "\n}"


def draw(chart: Chart, out: Path) -> str:
    """Draw the chart into out; returns why a line chart kept its legend, or ""."""
    match chart:
        case LineChart():
            stacked = StackedChart(chart.title, chart.subtitle, chart.note, chart.x_label,
                                   [chart])
            kept = replace(stacked, note=" ".join(n for n in (chart.note, chart.legend_note)
                                                  if n))
            if chart.connect:
                try:
                    draw_stacked(stacked, out, PLOT_H, direct=True)
                    return ""
                except NoRoom as reason:
                    draw_stacked(kept, out, PLOT_H, direct=False)
                    return str(reason)
            draw_stacked(kept, out, PLOT_H, direct=False)
            return "the points are not joined by lines" if chart.legend else ""
        case StackedChart():
            draw_stacked(chart, out, PANEL_H, direct=False)
            if chart.panels[0].legend:
                return "words beside the lines of one panel would not name those of the other"
        case BarChart():
            draw_bars(chart, out)
        case CellChart():
            draw_cells(chart, out)
        case TimelineChart():
            draw_timeline(chart, out)
    return ""


def draw_stacked(chart: StackedChart, out: Path, panel_h: float, direct: bool) -> None:
    """Title, subtitle, the legend unless direct, then per panel its y label and plot, the x
    label and the note, top to bottom, into out. direct names the lines beside them."""
    canvas = Canvas()
    y = heading(canvas, chart.title, chart.subtitle)
    if not direct and chart.panels[0].legend:
        y = legend(canvas, y + 28, legend_items(chart.panels[0]))
    bottom = y
    for panel in chart.panels:
        canvas.text(LEFT, y + 32, panel.y_label, "small")
        top = y + 56
        bottom = top + panel_h
        plot(canvas, panel, top, bottom, direct)
        y = bottom + 22
    canvas.text(WIDTH - RIGHT, bottom + 42, chart.x_label, "small", "end")
    finish(canvas, chart.note, bottom + 48, out)


def finish(canvas: Canvas, note: str, y: float, out: Path) -> None:
    """The note under y, then save."""
    lines = wrap(note, "small") if note else []
    if len(lines) > NOTE_LINES:
        raise ValueError(f"the note takes {len(lines)} lines, more than {NOTE_LINES}: {lines}")
    for line in lines:
        y += LINE_H
        canvas.text(LEFT, y, line, "small")
    canvas.save(out, y + 14)


def draw_bars(chart: BarChart, out: Path) -> None:
    """Title, subtitle, legend, each group's label lines and bars, the value axis under them,
    its label and the note."""
    canvas = Canvas()
    y = heading(canvas, chart.title, chart.subtitle)
    colours = [colour_of(c) for c in chart.colours or range(len(chart.series))]
    if chart.named:
        y += 8
    else:
        y = legend(canvas, y + 28, [(name, colours[i], "swatch")
                                    for i, name in enumerate(chart.series)])
    values = [v for _, group in chart.groups for v in group if v is not None]
    ticks = nice_ticks(max(values), 5)

    def x_of(value: float) -> float:
        return LEFT + value / ticks[-1] * (PLOT_W - VALUE_W)

    bands: list[tuple[float, float]] = []
    for g, (lines, group) in enumerate(chart.groups):
        y += 12
        for k, line in enumerate(lines):
            y += 20 if k == 0 else LINE_H
            canvas.text(LEFT, y, line, "base" if k == 0 else "small")
        top = y + 8
        y = top
        for s, value in enumerate(group):
            if value is None:
                continue
            canvas.rect(LEFT, y, x_of(value) - LEFT, BAR_H, colours[s])
            words = chart.value_format(value)
            if chart.named and g == 0:
                words += f"  {chart.series[s]}"
            canvas.text(x_of(value) + 6, y + BAR_H - 1, words, "small")
            y += BAR_H + BAR_GAP
        bands.append((top - 4, y + 1))
    for k, value in enumerate(ticks):
        x = x_of(value)
        for a, b in bands:
            canvas.line([x, x], [a, b], AXIS if k == 0 else GRID)
        canvas.text(x, y + 22, number_text(value), "small", "middle")
    canvas.text(WIDTH - RIGHT, y + 42, chart.x_label, "small", "end")
    finish(canvas, chart.note, y + 48, out)


def draw_cells(chart: CellChart, out: Path) -> None:
    """Title, subtitle, the panels' names, the marks' values and cells with the row ticks on
    the left and the column names under each panel, the column label left of the names, the
    colour scale and the note."""
    canvas = Canvas()
    y = heading(canvas, chart.title, chart.subtitle) + 34
    count = len(chart.panels)
    panel_w = (PLOT_W - CELL_GAP * (count - 1)) / count
    low, high = chart.low, chart.high
    if any(not low <= v <= high for _, rows in chart.panels for row in rows for v in row):
        raise ValueError(f"a cell lies outside the scale {low:g}..{high:g}")
    spread = max(high - chart.centre, chart.centre - low)
    top = y + (MARK_ROOM if chart.marks else 12)
    bottom = top
    for p, (name, rows) in enumerate(chart.panels):
        x0 = LEFT + p * (panel_w + CELL_GAP)
        cell_w = panel_w / len(chart.col_names)
        canvas.text(x0 + panel_w / 2, y, name, "base", "middle")
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                cell(canvas, (x0 + c * cell_w + 0.5, top + r * CELL_H, cell_w - 1, CELL_H),
                     value, chart.centre, spread)
        bottom = top + len(rows) * CELL_H
        for c, name in enumerate(chart.col_names):
            canvas.text(x0 + (c + 0.5) * cell_w, bottom + 18, name, "small", "middle")
    for row in chart.row_ticks:
        canvas.text(LEFT - 8, top + (row + 0.5) * CELL_H + 4, str(row), "small", "end")
    for p, r, c in chart.marks:
        x0 = LEFT + p * (panel_w + CELL_GAP)
        cell_w = panel_w / len(chart.col_names)
        mark(canvas, (x0 + c * cell_w + 0.5, top + r * CELL_H, cell_w - 1, CELL_H),
             chart.value_format(chart.panels[p][1][r][c]), y + MARK_ROOM - 14)
        if p or r not in chart.row_ticks:
            canvas.text(x0 - 6, top + (r + 0.5) * CELL_H + 4, str(r), "small", "end",
                        STRONG)
    canvas.text(LEFT - 8, top - 8, chart.row_label, "small", "end")
    canvas.text(LEFT - 8, bottom + 18, chart.col_label, "small", "end")
    y = bottom + 50
    canvas.text(LEFT, y, chart.scale_label, "small")
    steps = 60
    for k in range(steps):
        cell(canvas, (LEFT + k * SCALE_W / steps, y + 8, SCALE_W / steps + 0.5, 10),
             low + (high - low) * (k + 0.5) / steps, chart.centre, spread)
    for value in (low, chart.centre, high):
        canvas.text(LEFT + (value - low) / ((high - low) or 1) * SCALE_W, y + 36,
                    chart.value_format(value), "small", "middle")
    finish(canvas, chart.note, y + 42, out)


def draw_timeline(chart: TimelineChart, out: Path) -> None:
    """Title, subtitle, legend (the kinds that fill some pixel), the marks' texts, each row's
    label, right text and band, the marks' lines, the time axis under them (its lines broken
    around texts, as the marks' are), its label and the note."""
    canvas = Canvas()
    scale = PLOT_W / chart.end  # px per unit of time
    bands = [column_heights(intervals, scale, len(chart.kinds)) for _, intervals in chart.rows]
    drawn = {k for heights in bands for column in heights for k, h in enumerate(column) if h}
    y = heading(canvas, chart.title, chart.subtitle)
    y = legend(canvas, y + 28, [(name, colour, "swatch")
                                for k, (name, colour) in enumerate(chart.kinds) if k in drawn])
    first = y + 12
    texts: list[Box] = []
    tops: list[tuple[float, float]] = []  # per mark: x, the bottom of its text
    for x, text, anchor in mark_texts(chart.marks, scale):
        y += 24
        canvas.text(x, y, text, "small", anchor, TEXT)
        left = x - len(text) * CHAR_W["small"] if anchor == "end" else x
        texts.append((left, y - 11, left + len(text) * CHAR_W["small"], y + 3))
        tops.append((x, y + 5))
    for r, ((label, _), heights) in enumerate(zip(chart.rows, bands)):
        y += (36 if r in chart.spaced else 24)
        canvas.text(LEFT, y, label, "small")
        texts.append((LEFT, y - 11, LEFT + len(label) * CHAR_W["small"], y + 3))
        if r < len(chart.right):
            canvas.text(WIDTH - RIGHT, y, chart.right[r], "small", "end")
            width = len(chart.right[r]) * CHAR_W["small"]
            texts.append((WIDTH - RIGHT - width, y - 11, WIDTH - RIGHT, y + 3))
        y += 7
        if chart.track:
            canvas.rect(LEFT, y, PLOT_W, BAND_H, GRID)
        band(canvas, heights, y, [colour for _, colour in chart.kinds])
        y += BAND_H
    for x, top in tops:
        for a, b in open_stretches(x, top, y + 2, texts):
            canvas.line([x, x], [a, b], TEXT, 1.2, DASHES)
    for k, value in enumerate(v for v in nice_ticks(chart.end, 6) if v <= chart.end):
        x = LEFT + value * scale
        for a, b in open_stretches(x, first, y + 5, texts):
            canvas.line([x, x], [a, b], AXIS if k == 0 else GRID)
        canvas.text(x, y + 22, number_text(value), "small", "middle")
    canvas.text(WIDTH - RIGHT, y + 42, chart.x_label, "small", "end")
    finish(canvas, chart.note, y + 48, out)


def mark_texts(marks: Sequence[tuple[float, str]], scale: float
               ) -> list[tuple[float, str, str]]:
    """The marks' texts top to bottom, (x, text, anchor): each starts at its mark, or ends
    there when it would pass the right edge; of the orders, the one where the fewest lines of
    marks written higher run through a text lower down, time order first among equals."""
    placed: list[tuple[float, str, str, tuple[float, float]]] = []
    for value, text in marks:
        x = LEFT + value * scale
        width = len(text) * CHAR_W["small"]
        fits = x + width <= WIDTH - RIGHT
        placed.append((x, text, "start" if fits else "end",
                       (x, x + width) if fits else (x - width, x)))

    def crossings(order: Sequence[int]) -> int:
        return sum(1 for k, m in enumerate(order) for above in order[:k]
                   if placed[m][3][0] - 2 <= placed[above][0] <= placed[m][3][1] + 2)

    best = min(itertools.permutations(range(len(placed))), key=crossings)
    return [placed[m][:3] for m in best]


def open_stretches(x: float, top: float, bottom: float, texts: Sequence[Box]
                   ) -> list[tuple[float, float]]:
    """The stretches of a vertical line at x from top to bottom that run through no text."""
    stretches = [(top, bottom)]
    for x0, y0, x1, y1 in texts:
        if x0 - 2 <= x <= x1 + 2:
            stretches = [part for a, b in stretches
                         for part in ((a, min(b, y0 - 2)), (max(a, y1 + 2), b))
                         if part[1] > part[0]]
    return stretches


def column_heights(intervals: Sequence[tuple[int, float, float]], scale: float, kinds: int
                   ) -> list[tuple[float, ...]]:
    """Per pixel column of a band, each kind's height: its share of the column's time,
    rounded to BAND_STEP px."""
    columns = math.ceil(PLOT_W)
    shares = [[0.0] * kinds for _ in range(columns)]
    for kind, a, b in intervals:
        first, last = max(0, int(a * scale)), min(columns - 1, int(b * scale))
        for c in range(first, last + 1):
            covered = min(b * scale, c + 1) - max(a * scale, c)
            if covered > 0:
                shares[c][kind] += covered
    return [tuple(round(min(1.0, v) * BAND_H / BAND_STEP) * BAND_STEP for v in column)
            for column in shares]


def band(canvas: Canvas, heights: Sequence[tuple[float, ...]], top: float,
         colours: Sequence[Colour]) -> None:
    """One band, its kinds stacked bottom up per column; neighbouring columns with the same
    heights are drawn as one."""
    start = 0
    for c in range(1, len(heights) + 1):
        if c < len(heights) and heights[c] == heights[start]:
            continue
        bottom = top + BAND_H
        for kind, height in enumerate(heights[start]):
            if height > 0:
                bottom -= height
                canvas.rect(LEFT + start, bottom, c - start, height, colours[kind])
        start = c


def cell(canvas: Canvas, box: tuple[float, float, float, float], value: float, centre: float,
         spread: float) -> None:
    """NEUTRAL at centre, under blue (below) or orange (above) with an opacity of the distance
    from centre over spread to the power CELL_GAMMA, so small distances still show: three
    colours, each with its dark value, make every shade."""
    canvas.rect(*box, NEUTRAL)
    t = (value - centre) / spread if spread else 0.0
    if t:
        canvas.rect(*box, PALETTE[0] if t < 0 else PALETTE[1], min(1.0, abs(t) ** CELL_GAMMA))


def mark(canvas: Canvas, box: tuple[float, float, float, float], text: str,
         base: float) -> None:
    """The cell's outline, its text centred over it on the baseline base, and a line from
    under the text down to the cell; drawn as rects, which lie over the cells (lines lie
    under every rect)."""
    x, y, w, h = box
    edge = 1.5
    for part in ((x - edge, y - edge, w + 2 * edge, edge), (x - edge, y + h, w + 2 * edge, edge),
                 (x - edge, y, edge, h), (x + w, y, edge, h),
                 (x + w / 2 - 0.5, base + 5, 1, y - edge - base - 5)):
        canvas.rect(*part, STRONG)
    canvas.text(x + w / 2, base, text, "base", "middle", STRONG)


def wrap(text: str, kind: str) -> list[str]:
    """Lines of at most the plot width: whole clauses (split after "; ") first, then words."""
    width = int(PLOT_W / CHAR_W[kind])
    lines: list[str] = []
    for clause in re.split(r"(?<=;) ", text):
        if lines and len(lines[-1]) + 1 + len(clause) <= width:
            lines[-1] += " " + clause
        else:
            lines += textwrap.wrap(clause, width=width, break_on_hyphens=False)
    return lines


def heading(canvas: Canvas, title: str, subtitle: str) -> float:
    """The title line and subtitle lines; returns the last baseline."""
    titles, subtitles = wrap(title, "title"), wrap(subtitle, "small")
    if len(titles) != 1:
        raise ValueError(f"the title takes {len(titles)} lines, not one: {titles}")
    if len(subtitles) > SUBTITLE_LINES:
        raise ValueError(f"the subtitle takes {len(subtitles)} lines, more than "
                         f"{SUBTITLE_LINES}: {subtitles}")
    y = 26
    canvas.text(LEFT, y, title, "title")
    y += 6
    for line in subtitles:
        y += LINE_H
        canvas.text(LEFT, y, line, "small")
    return y


def legend(canvas: Canvas, y: float, items: Sequence[tuple[str, Colour, str]]) -> float:
    """Per item (name, colour, mark) a swatch, or a solid or dashed line sample, and the name,
    a new row when one would pass the right edge; returns the last row's baseline."""
    x = LEFT
    for name, colour, mark in items:
        sample = 14 if mark == "swatch" else 30
        width = sample + len(name) * CHAR_W["base"]
        if x > LEFT and x + width > WIDTH - RIGHT:
            x, y = LEFT, y + 24
        if mark == "swatch":
            canvas.swatches.append((x, y - 9, colour))
        else:
            canvas.line([x, x + 24], [y - 5, y - 5], colour, LINE_W,
                        DASHES if mark == "dashed" else None)
        canvas.text(x + sample, y, name, "base")
        x += width + 16
    return y


def legend_items(chart: LineChart) -> list[tuple[str, Colour, str]]:
    """A swatch per series name, in the colour of its first series, then the key's lines."""
    colours: dict[str, Colour] = {}
    for index, series in enumerate(chart.series):
        colours.setdefault(series.name, series_colour(series, index))
    return ([(name, colour, "swatch") for name, colour in colours.items()]
            + [(name, TEXT, "dashed" if dashed else "solid") for name, dashed in chart.key])


def series_colour(series: Series, index: int) -> Colour:
    return colour_of(series.colour if series.colour >= 0 else index)


def layout_colours(layouts: Sequence[str]) -> list[int]:
    """The palette index of each run's line from its layout (a key of LAYOUT_COLOURS):
    the layout's colour, REPEAT_COLOUR for a layout already drawn. A third run of a layout,
    or a second repeated layout, is an error: two lines would share a colour."""
    found: list[int] = []
    for k, layout in enumerate(layouts):
        if layout not in layouts[:k]:
            found.append(LAYOUT_COLOURS[layout])
        elif REPEAT_COLOUR in found:
            raise ValueError(f"{layout}: a second repeat; only one run may take REPEAT_COLOUR")
        else:
            found.append(REPEAT_COLOUR)
    return found


def colour_name(series: Series, index: int) -> str:
    return COLOUR_NAMES[(series.colour if series.colour >= 0 else index) % len(PALETTE)]


def colour_of(index: int) -> Colour:
    return PALETTE[index % len(PALETTE)]


def plot(canvas: Canvas, chart: LineChart, top: float, bottom: float, direct: bool) -> None:
    """Grid, ticks, reference lines, each series' line and rings, each point's label where it
    fits and, if direct, the words beside each line (label_lines)."""
    y_ticks = nice_ticks(y_high(chart), 4)
    height = bottom - top
    grid = [bottom - value / y_ticks[-1] * height for value in y_ticks]
    for k, (value, y) in enumerate(zip(y_ticks, grid)):
        canvas.line([LEFT, WIDTH - RIGHT], [y, y], AXIS if k == 0 else GRID)
        canvas.text(LEFT - 8, y + 4, chart.y_format(value), "small", "end")
    x_of, x_ticks = x_axis(chart)
    for value in x_ticks:
        canvas.line([x_of(value)] * 2, [bottom, bottom + 5], AXIS)
        canvas.text(x_of(value), bottom + 22, number_text(value), "small", "middle")
    taken: list[Box] = []
    refs: list[tuple[Point, Point]] = []
    for value, label in chart.x_refs:
        x = x_of(value)
        canvas.line([x] * 2, [top - 4, bottom], TEXT, 1.2, DASHES)
        refs.append(((x, top - 4), (x, bottom)))
        if label:
            (left, base), anchor = ref_label(x, label, top, taken)
            canvas.text(left if anchor == "start" else x - 6, base, label, "small", anchor)
    placed = [[(x_of(x), bottom - y / y_ticks[-1] * height) for x, y in series.points]
              for series in chart.series]
    for index, (series, points) in enumerate(zip(chart.series, placed, strict=True)):
        colour = series_colour(series, index)
        if chart.connect:
            canvas.line([x for x, _ in points], [y for _, y in points], colour, LINE_W,
                        DASHES if series.dashed else None)
        if chart.rings:
            canvas.rings += [(x, y, colour) for x, y in points]
    labels = [(point, text, series_colour(series, index))
              for index, (series, points) in enumerate(zip(chart.series, placed, strict=True))
              if series.labels for point, text in zip(points, series.labels, strict=True)]
    segments = [(a, b) for points in placed for a, b in zip(points, points[1:])
                if chart.connect]
    markers = [point for points in placed for point in points]
    for (x, y), anchor, text, colour in place_labels(
            labels, markers, segments, (LEFT, top - 12, WIDTH - RIGHT, bottom), taken):
        canvas.text(x, y, text, "small", anchor, colour)
    rings = [(x - 5, y - 5, x + 5, y + 5) for x, y in markers]
    for points, text in chart.groups:
        at = [(x_of(x), bottom - y / y_ticks[-1] * height) for x, y in points]
        free = Free([*segments, *refs], rings, taken, grid)
        bounds = side_of(at, [x_of(value) for value, _ in chart.x_refs],
                         (LEFT, top - 12, WIDTH - RIGHT, bottom - 2))
        for found, line in place_group(at, text, free, bounds):
            canvas.text(*found, line, "small", colour=TEXT)
    if direct:
        for (x, y), text in label_lines(chart, placed, top, bottom, taken, grid):
            canvas.text(x, y, text, "small", colour=TEXT)


def ref_label(x: float, label: str, top: float, taken: list[Box]) -> tuple[Point, str]:
    """The baseline start and anchor of a reference line's label: ending 6 px left of the line,
    else starting 6 px right of it, inside the plot and off the labels in taken, on the first
    line from the top where one fits; its box is added to taken."""
    width = len(label) * CHAR_W["small"]
    for line in range(4):
        base = top + 10 + line * SMALL_LINE_H
        for left, anchor in ((x - 6 - width, "end"), (x + 6, "start")):
            box = (left, base - 11, left + width, base + 3)
            if (LEFT <= left and left + width <= WIDTH - RIGHT
                    and not any(overlap(box, o, 2) for o in taken)):
                taken.append(box)
                return (left, base), anchor
    raise ValueError(f"no place for the label {label!r} of a reference line")


def label_lines(chart: LineChart, placed: Sequence[Sequence[Point]], top: float,
                bottom: float, taken: list[Box], grid: Sequence[float]
                ) -> list[tuple[Point, str]]:
    """[(baseline start, text)]: right of each line's last point its value (chart.end_format),
    above its first point its value (chart.start_format), then beside each line its words, one
    text for lines that coincide as drawn (chart.joint); with chart.named_end the words follow
    the value at the end instead. No box covers a line, a ring, a grid line (grid, y in px)
    or another label, and words keep NEAR px from other lines. NoRoom when one has no such
    place."""
    groups = line_groups(chart, bottom - top)
    lines = [list(zip(points, points[1:])) for points in placed]
    every = [s for line in lines for s in line]
    rings = [(x - 5, y - 5, x + 5, y + 5) for points in placed for x, y in points]
    free = Free(every, rings, taken, grid)
    out: list[tuple[Point, str]] = []
    for members in groups:
        words = f" {chart.joint([chart.series[k] for k in members])}" if chart.named_end else ""
        for fmt, at, end in ((chart.end_format, at_end, -1), (chart.start_format, at_start, 0)):
            if fmt:
                values = sorted(chart.series[k].points[end][1] for k in members)
                text = value_range([fmt(v) for v in values]) + (words if end else "")
                out.append((at(placed[members[-1]][end], text, free,
                               (LEFT, top - 14, WIDTH - 2, bottom - 2)), text))
    for members in [] if chart.named_end else groups:
        text = chart.joint([chart.series[k] for k in members])
        others = [s for k, line in enumerate(lines) if k not in members for s in line]
        box = beside(placed[members[-1]], len(text) * CHAR_W["small"], others, rings, taken,
                     grid, (LEFT, top - 14, WIDTH - RIGHT, bottom - 2))
        if box is None:
            raise NoRoom(f"no place off the data for {text!r}")
        taken.append(box)
        out.append(((box[0], box[3] - 3), text))
    return out


def value_range(texts: Sequence[str]) -> str:
    """The lowest to the highest of texts in order, e.g. "2,074–2,075 kB"; one if all match."""
    low, high = texts[0], texts[-1]
    if low == high:
        return low
    number, _, unit = low.rpartition(" ")
    return f"{number}–{high}" if number and high.endswith(f" {unit}") else f"{low}–{high}"


def line_groups(chart: LineChart, height: float) -> list[list[int]]:
    """The series' indices in groups that coincide as drawn (coinciding()), in drawing order."""
    group = list(range(len(chart.series)))
    for i, j in coinciding(chart, height):
        merged = group[j]
        group = [group[i] if g == merged else g for g in group]
    return [[k for k, g in enumerate(group) if g == key] for key in sorted(set(group))]


@dataclass(frozen=True)
class Free:
    """What a value's text keeps off: lines, rings, other texts (added to as they are placed)
    and grid lines (y in px)."""
    segments: Sequence[tuple[Point, Point]]
    rings: Sequence[Box]
    taken: list[Box]
    grid: Sequence[float]

    def place(self, places: Iterable[Point], width: float, bounds: Box,
              drop: float = 0) -> Point | None:
        """The first baseline start of places whose box, drop px taller for more lines under
        the first, is free, now taken; None if none."""
        for left, base in places:
            box = (left, base - 11, left + width, base + 3 + drop)
            if (inside(box, bounds) and not any(overlap(box, o, 2) for o in self.taken)
                    and not any(overlap(box, o, 0) for o in self.rings)
                    and off_grid(box, self.grid)
                    and not any(crosses(box, s) for s in self.segments)):
                self.taken.append(box)
                return left, base
        return None


def at_end(point: Point, text: str, free: Free, bounds: Box) -> Point:
    """The baseline start of text right of a line's last point, moved up or down by at most
    10 px, else above or below the point, ending at most over the right edge, to keep it
    free; NoRoom when no place is."""
    x, y = point
    width = len(text) * CHAR_W["small"]
    shift = min(x + width / 2, bounds[2]) - width
    found = free.place([*((x + 8, y + dy + 4) for dy in END_NUDGES), (shift, y - 10),
                        (shift, y + 22)], width, bounds)
    if found is None:
        raise NoRoom(f"no place for the value {text!r} at the end of its line")
    return found


def at_start(point: Point, text: str, free: Free, bounds: Box) -> Point:
    """The baseline start of text centred above a line's first point, at most 12 px higher
    to keep it free; NoRoom when no place is."""
    x, y = point
    width = len(text) * CHAR_W["small"]
    found = free.place([(x - width / 2, y - dy) for dy in (10, 16, 22)], width, bounds)
    if found is None:
        raise NoRoom(f"no place for the value {text!r} at the start of its line")
    return found


def place_group(points: Sequence[Point], text: str, free: Free, bounds: Box
                ) -> list[tuple[Point, str]]:
    """The baseline start and words of each line for a group of points: above, below, right
    or left of the box of its core (core()), nearest first, then at either edge of bounds,
    off the grid lines if any such place is free; in two lines (halves()) when one line fits
    nowhere; an error if two do not either: the words would lie over the data."""
    near = core(points)
    x0, x1 = min(x for x, _ in near), max(x for x, _ in near)
    y0, y1 = min(y for _, y in near), max(y for _, y in near)
    middle = (x0 + x1) / 2
    for lines in ([text], halves(text)):
        width = max(len(line) for line in lines) * CHAR_W["small"]
        drop = (len(lines) - 1) * SMALL_LINE_H
        places = [place for d in (10, 18, 26, 34, 42)
                  for left in (middle - width / 2, x0, x1 - width)
                  for place in ((left, y0 - d - drop), (left, y1 + d + 11))]
        places += [place for d in (10, 18, 26)
                   for place in ((x1 + d, (y0 + y1 - drop) / 2 + 4),
                                 (x0 - d - width, (y0 + y1 - drop) / 2 + 4))]
        places += [place for d in (10, 18, 26, 34, 42)
                   for left in (bounds[0] + 2, bounds[2] - 2 - width)
                   for place in ((left, y0 - d - drop), (left, y1 + d + 11))]
        grids: tuple[Sequence[float], Sequence[float]] = (free.grid, ())
        for grid in grids:
            found = replace(free, grid=grid).place(places, width, bounds, drop)
            if found is not None:
                left, base = found
                return [((left, base + k * SMALL_LINE_H), line) for k, line in enumerate(lines)]
    raise ValueError(f"no free place for {text!r} beside its points")


def core(points: Sequence[Point]) -> Sequence[Point]:
    """The points within CORE px of the group's median point in x and in y when they are at
    least half the group, else all: words go by most of the points, not by a few far ones."""
    xs, ys = sorted(x for x, _ in points), sorted(y for _, y in points)
    mx, my = xs[len(xs) // 2], ys[len(ys) // 2]
    near = [(x, y) for x, y in points if abs(x - mx) <= CORE and abs(y - my) <= CORE]
    return near if 2 * len(near) >= len(points) else points


def side_of(points: Sequence[Point], refs: Sequence[float], bounds: Box) -> Box:
    """bounds narrowed to the points' side of each reference line (x in px) that has them all
    on one side, 6 px off it: words do not cross to the other side of a line."""
    left, top, right, bottom = bounds
    for ref in refs:
        if all(x > ref for x, _ in points):
            left = max(left, ref + 6)
        elif all(x < ref for x, _ in points):
            right = min(right, ref - 6)
    return left, top, right, bottom


def halves(text: str) -> list[str]:
    """text in two lines, split at the space nearest its middle; one line if it has none."""
    spaces = [k for k, c in enumerate(text) if c == " "]
    if not spaces:
        return [text]
    k = min(spaces, key=lambda k: abs(k - len(text) / 2))
    return [text[:k], text[k + 1:]]


def off_grid(box: Box, grid: Sequence[float]) -> bool:
    """Whether no grid line runs through the box (1 px margin)."""
    return not any(box[1] - 1 <= y <= box[3] + 1 for y in grid)


def beside(points: Sequence[Point], width: float, others: Sequence[tuple[Point, Point]],
           rings: Sequence[Box], taken: Sequence[Box], grid: Sequence[float],
           bounds: Box) -> Box | None:
    """The box of words LINE_GAP px above or below the line through points, off every ring,
    label, line and grid line, NEAR px from other lines and nearer its own line everywhere than any
    other, whose middle lies over the line: the one that follows the line most closely (least
    mean gap), then the rightmost; None if none fits."""
    samples = [p for a, b in zip(points, points[1:]) for p in along(a, b)]
    near = [p for s in others for p in along(*s)]
    own = list(zip(points, points[1:]))
    first, last = min(x for x, _ in points), max(x for x, _ in points)
    best: tuple[float, float, Box] | None = None
    left = bounds[0]
    while left + width <= bounds[2]:
        ys = [y for x, y in samples if left <= x <= left + width]
        if ys and first <= left + width / 2 <= last:
            high, low = min(ys) - LINE_GAP, max(ys) + LINE_GAP
            for box, gaps in (((left, high - 14, left + width, high), [y - high for y in ys]),
                              ((left, low, left + width, low + 14), [low - y for y in ys])):
                score = (sum(gaps) / len(gaps), -left)
                if ((best is None or score < best[:2]) and inside(box, bounds)
                        and not any(overlap(box, o, 3) for o in taken)
                        and not any(overlap(box, o, 1) for o in rings)
                        and off_grid(box, grid)
                        and not any(crosses(box, s) for s in own)
                        and not any(crosses(grown(box, NEAR), s) for s in others)
                        and max(gaps) < distance(box, near)):
                    best = (*score, box)
        left += 4
    return best[2] if best else None


def distance(box: Box, points: Sequence[Point]) -> float:
    """The least vertical distance from the box to the points under or over it."""
    return min((box[1] - y if y < box[1] else y - box[3] for x, y in points
                if box[0] <= x <= box[2]), default=math.inf)


def along(a: Point, b: Point) -> list[Point]:
    """Points of the segment a-b every 2 px or less, both ends included."""
    steps = int(max(abs(b[0] - a[0]), abs(b[1] - a[1])) / 2) + 1
    return [(a[0] + (b[0] - a[0]) * i / steps, a[1] + (b[1] - a[1]) * i / steps)
            for i in range(steps + 1)]


def grown(box: Box, by: float) -> Box:
    return box[0] - by, box[1] - by, box[2] + by, box[3] + by


def coinciding(chart: LineChart, height: float = PLOT_H) -> list[tuple[int, int]]:
    """Pairs (i, j), i < j, of series at the same x whose every point is closer in y than
    the line width when the chart is drawn at this height: series j hides series i."""
    hi = nice_ticks(y_high(chart), 4)[-1]
    found: list[tuple[int, int]] = []
    for i, a in enumerate(chart.series):
        for j in range(i + 1, len(chart.series)):
            b = dict(chart.series[j].points)
            if (a.points and set(b) == {x for x, _ in a.points}
                    and all(abs(y - b[x]) / hi * height < LINE_W for x, y in a.points)):
                found.append((i, j))
    return found


def y_high(chart: LineChart) -> float:
    """The value the y axis reaches at least: the largest y, or y_end if that is larger."""
    return max(chart.y_end or 0.0, *(y for series in chart.series for _, y in series.points))


def x_axis(chart: LineChart) -> tuple[Callable[[float], float], list[float]]:
    """The value-to-px function of x and its ticks."""
    ticks = list(chart.x_ticks)
    if ticks and chart.x_log:
        lo = math.log2(min(ticks)) - LOG_PAD
        hi = math.log2(max(ticks)) + LOG_PAD
        return (lambda v: LEFT + (math.log2(v) - lo) / (hi - lo) * PLOT_W), ticks
    if ticks:
        return (lambda v: LEFT + (ticks.index(v) + 0.5) / len(ticks) * PLOT_W), ticks
    end = chart.x_end or max(x for series in chart.series for x, _ in series.points) * X_END
    return (lambda v: LEFT + v / end * PLOT_W), [v for v in nice_ticks(end, 6) if v <= end]


def nice_ticks(hi: float, bins: int) -> list[float]:
    """Round ticks from 0 to at least hi, in at most bins steps of 1, 2, 5 or 10 x 10^k."""
    locator = MaxNLocator(nbins=bins, steps=[1, 2, 5, 10])
    return [float(v) for v in locator.tick_values(0, hi)]


def place_labels(labels: Sequence[tuple[Point, str, Colour]], markers: Sequence[Point],
                 segments: Sequence[tuple[Point, Point]], bounds: Box,
                 taken: list[Box]) -> list[tuple[Point, str, str, Colour]]:
    """[((x, y), anchor, text, colour)] so that no label box overlaps another label, a ring
    (+-5 px) or a line, and every box lies inside bounds; the boxes are added to taken. A
    label without a free place is an error: the chart would hide a number."""
    rings = [(x - 5, y - 5, x + 5, y + 5) for x, y in markers]
    out: list[tuple[Point, str, str, Colour]] = []
    for (x, y), text, colour in labels:
        width = len(text) * CHAR_W["small"]
        for dx, dy, anchor in LABEL_PLACES:
            left = {"start": x + dx, "end": x + dx - width, "middle": x + dx - width / 2}[anchor]
            box = (left, y + dy - 11, left + width, y + dy + 3)
            if (inside(box, bounds) and not any(overlap(box, o, 2) for o in taken)
                    and not any(overlap(box, o, 0) for o in rings)
                    and not any(crosses(box, s) for s in segments)):
                taken.append(box)
                out.append(((x + dx, y + dy), anchor, text, colour))
                break
        else:
            raise ValueError(f"no free place for the label {text!r} at ({x:.0f}, {y:.0f})")
    return out


def inside(box: Box, bounds: Box) -> bool:
    return (bounds[0] <= box[0] and box[2] <= bounds[2]
            and bounds[1] <= box[1] and box[3] <= bounds[3])


def overlap(a: Box, b: Box, gap: float) -> bool:
    return not (a[2] + gap < b[0] or b[2] + gap < a[0] or a[3] + gap < b[1] or b[3] + gap < a[1])


def crosses(box: Box, segment: tuple[Point, Point]) -> bool:
    """Whether a sample of the segment every 2 px falls in the box (1 px margin)."""
    return any(box[0] - 1 <= x <= box[2] + 1 and box[1] - 1 <= y <= box[3] + 1
               for x, y in along(*segment))
