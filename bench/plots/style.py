"""Draw a chart in the blog's look as an SVG; every matplotlib call of bench/plots.

Four forms: lines (LineChart), line panels one under the other (StackedChart), horizontal bars
in groups (BarChart) and panels of coloured cells (CellChart); draw() takes any of them.

The look is that of the published beyondthegpu figures (post3/output-vs-tpot.svg) as
inference-lab's bench/plots/style.py drew them: 711 px wide, one axes covering the figure in px
from the top left (72 dpi, 1 pt = 1 px), title 18 px at weight 600, legend 15 px, subtitle,
ticks, point labels and note 14 px, lines 1.8 px, light-mode colours, the blog's font stack.
Text stays text (svg.fonttype none); the same chart gives the same bytes (no date, fixed hash
salt).

matplotlib 3.11.2 types **kwargs of its drawing calls as unknown, so each such call carries an
ignore of pyright's reportUnknownMemberType (project rule 8); they stay in this module.
"""

import logging
import math
import re
import textwrap
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from matplotlib.ticker import MaxNLocator

WIDTH, LEFT, RIGHT = 711, 64, 20
PLOT_W, PLOT_H = WIDTH - LEFT - RIGHT, 250
LINE_H = 18  # baseline to baseline of 14 px lines
NOTE_LINES = 6  # the most lines a note may take
LINE_W = 1.8  # px, as the blog's .l1-.l4
X_END = 1.03  # a linear x axis ends this far past the largest value
LOG_PAD = 0.25  # octaves a log x axis reaches past the outer ticks
FONT = "font-family: system-ui, -apple-system, 'Segoe UI', sans-serif"  # the blog's stack
BG, TEXT, STRONG, MUTED = "#fcfcfb", "#52514e", "#0b0b0b", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
PALETTE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a5cd6", "#52514e")
COLOUR_NAMES = ("blue", "orange", "green", "yellow", "purple", "grey")  # PALETTE in words
LAYOUT_COLOURS = {"tensor parallel": 0, "tensor parallel + expert parallel": 1,
                  "data parallel + expert parallel": 2, "data parallel": 3}  # PALETTE index
REPEAT_COLOUR = 4  # a second run of a layout in one chart
NEUTRAL = "#eeede8"  # the middle of a diverging cell scale
DASHES = (6, 4)  # px on, px off
PANEL_H = 150  # one panel of a StackedChart
BAR_H, BAR_GAP, VALUE_W = 12, 3, 72  # a bar, the space under it, room for its value
CELL_H, CELL_GAP, SCALE_W = 7, 24, 300  # a cell row, the space between panels, the scale bar
KINDS = {"title": (18, 600, STRONG), "base": (15, "normal", TEXT), "small": (14, "normal", MUTED)}
CHAR_W = {"title": 18 * 0.55, "small": 14 * 0.55, "base": 8.0}  # px per character, estimated
# Places tried for a point's label, (dx, dy, anchor), in this order (inference-lab tradeoff.py).
LABEL_PLACES = ((8, -8, "start"), (8, 17, "start"), (-8, -8, "end"), (-8, 17, "end"),
                (0, -12, "middle"), (0, 24, "middle"), (12, 4, "start"), (-12, 4, "end"),
                (16, -18, "start"), (-16, -18, "end"), (16, 28, "start"), (-16, 28, "end"),
                # then further up and down, for points that lie within a few px of each other
                *((dx, dy, anchor) for step in (16, 32, 48)
                  for dx, anchor in ((8, "start"), (-8, "end")) for dy in (-8 - step, 17 + step)))
ANCHORS = {"start": "left", "middle": "center", "end": "right"}

mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["DejaVu Sans", "Helvetica", "Arial"]
mpl.rcParams["svg.fonttype"] = "none"
mpl.rcParams["svg.hashsalt"] = "vllm-telemetry"
# DejaVu Sans has no weight 600: matplotlib measures with 700, warns, and writes 600.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 in px
Point = tuple[float, float]


def number_text(value: float) -> str:
    """E.g. 0.25, 512, 16,384."""
    return f"{value:,g}"


@dataclass(frozen=True)
class Series:
    """One line: its legend name, its points (x, y) and the label written at each point, or
    no labels at all; colour is a palette index (-1: the series' own), dashed its style."""
    name: str
    points: Sequence[Point]
    labels: Sequence[str]
    colour: int = -1
    dashed: bool = False


@dataclass(frozen=True)
class LineChart:
    """A line chart. x_ticks given: x is log2 (x_log) or linear between the outer ticks, with a
    tick at each of them; else linear from 0 to just past the largest x. A series without
    labels has none at its points; connect False draws the rings only. x_refs are dashed
    vertical lines with a label; key adds legend entries for line styles (name, dashed)."""
    title: str
    subtitle: str
    note: str  # paragraphs split by "\n", each starting a new line
    x_label: str
    y_label: str
    series: Sequence[Series]
    x_ticks: Sequence[float] = ()
    x_log: bool = True
    connect: bool = True
    x_refs: Sequence[tuple[float, str]] = ()
    key: Sequence[tuple[str, bool]] = ()
    y_format: Callable[[float], str] = number_text


@dataclass(frozen=True)
class StackedChart:
    """Line panels one under the other on the same x; the legend is the first panel's. Of a
    panel only y_label, series and the x settings are used."""
    title: str
    subtitle: str
    note: str
    x_label: str
    panels: Sequence[LineChart]


@dataclass(frozen=True)
class BarChart:
    """Horizontal bars in groups, a bar per series and its value at its end. A group has label
    lines (the first in the legend's size) and a value or None per series."""
    title: str
    subtitle: str
    note: str
    x_label: str
    series: Sequence[str]
    groups: Sequence[tuple[Sequence[str], Sequence[float | None]]]
    value_format: Callable[[float], str] = number_text


@dataclass(frozen=True)
class CellChart:
    """Panels of cells side by side, rows by columns each, on one diverging scale from low to
    high: centre in a neutral shade, blue below it, orange above, both full at the farther of
    low and high from centre. A value outside low..high is an error."""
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


Chart = LineChart | StackedChart | BarChart | CellChart


class Canvas:
    """What is drawn, kept until the height is known; save() renders it in drawing order."""

    def __init__(self) -> None:
        self.texts: list[tuple[float, float, str, str, str, str | None]] = []
        self.lines: list[tuple[list[float], list[float], str, float, tuple[float, float] | None]
                         ] = []
        self.rects: list[tuple[float, float, float, float, str]] = []
        self.swatches: list[tuple[float, float, str]] = []
        self.rings: list[tuple[float, float, str]] = []

    def text(self, x: float, y: float, value: str, kind: str, anchor: str = "start",
             colour: str | None = None) -> None:
        self.texts.append((x, y, value, kind, anchor, colour))

    def line(self, xs: list[float], ys: list[float], colour: str, width: float = 1,
             dashes: tuple[float, float] | None = None) -> None:
        self.lines.append((xs, ys, colour, width, dashes))

    def rect(self, x: float, y: float, width: float, height: float, colour: str) -> None:
        self.rects.append((x, y, width, height, colour))

    def save(self, path: Path, height: float) -> None:
        figure = Figure(figsize=(WIDTH / 72, height / 72), dpi=72, facecolor=BG)
        axes = figure.add_axes((0, 0, 1, 1))  # pyright: ignore[reportUnknownMemberType]
        axes.set_xlim(0, WIDTH)
        axes.set_ylim(height, 0)
        axes.set_axis_off()
        for xs, ys, colour, width, dashes in self.lines:
            axes.plot(  # pyright: ignore[reportUnknownMemberType]
                xs, ys, color=colour, linewidth=width, solid_capstyle="butt",
                solid_joinstyle="round", dashes=dashes or (None, None))
        for x, y, w, h, colour in self.rects:
            axes.add_patch(Rectangle((x, y), w, h, linewidth=0, facecolor=colour))
        for x, y, colour in self.swatches:
            axes.add_patch(FancyBboxPatch((x, y), 10, 10, boxstyle="round,pad=0,rounding_size=2",
                                          linewidth=0, facecolor=colour))
        for x, y, colour in self.rings:
            axes.add_patch(Circle((x, y), 3, fill=False, edgecolor=colour, linewidth=3))
        for x, y, value, kind, anchor, colour in self.texts:
            size, weight, default = KINDS[kind]
            axes.text(  # pyright: ignore[reportUnknownMemberType]
                x, y, value, fontsize=size, fontweight=weight, color=colour or default,
                va="baseline", ha=ANCHORS[anchor])
        stream = StringIO()
        figure.savefig(  # pyright: ignore[reportUnknownMemberType]
            stream, format="svg", metadata={"Date": None})
        # Keep the backend's viewBox; give the size in CSS px, as the blog's figures do.
        size = f'width="{WIDTH}pt" height="{height:g}pt"'
        svg = stream.getvalue()
        if size not in svg:
            raise ValueError(f"no {size} in the SVG to give in px")
        svg = svg.replace(size, size.replace("pt", "px"), 1)
        # matplotlib quotes every family name but its own aliases, so it cannot write the CSS
        # keyword system-ui; it measures with DejaVu Sans, the browser draws with the blog's.
        svg, count = re.subn(r"font-family: [^;\"]*", FONT, svg)
        if not count:
            raise ValueError("no font-family in the SVG to replace")
        path.write_text(svg, encoding="utf-8")


def draw(chart: Chart, out: Path) -> None:
    match chart:
        case LineChart():
            draw_stacked(StackedChart(chart.title, chart.subtitle, chart.note, chart.x_label,
                                      [chart]), out, PLOT_H)
        case StackedChart():
            draw_stacked(chart, out, PANEL_H)
        case BarChart():
            draw_bars(chart, out)
        case CellChart():
            draw_cells(chart, out)


def draw_stacked(chart: StackedChart, out: Path, panel_h: float) -> None:
    """Title, subtitle, legend, then per panel its y label and plot, the x label and the note,
    top to bottom, into out."""
    canvas = Canvas()
    y = heading(canvas, chart.title, chart.subtitle)
    y = legend(canvas, y + 28, legend_items(chart.panels[0]))
    bottom = y
    for panel in chart.panels:
        canvas.text(LEFT, y + 32, panel.y_label, "small")
        top = y + 56
        bottom = top + panel_h
        plot(canvas, panel, top, bottom)
        y = bottom + 22
    canvas.text(WIDTH - RIGHT, bottom + 42, chart.x_label, "small", "end")
    finish(canvas, chart.note, bottom + 48, out)


def finish(canvas: Canvas, note: str, y: float, out: Path) -> None:
    """The note under y, then save."""
    lines = [line for paragraph in note.split("\n")
             for line in textwrap.wrap(paragraph, width=int(PLOT_W / CHAR_W["small"]))]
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
    y = legend(canvas, y + 28, [(name, colour_of(i), "swatch")
                                for i, name in enumerate(chart.series)])
    values = [v for _, group in chart.groups for v in group if v is not None]
    ticks = nice_ticks(max(values), 5)

    def x_of(value: float) -> float:
        return LEFT + value / ticks[-1] * (PLOT_W - VALUE_W)

    bands: list[tuple[float, float]] = []
    for lines, group in chart.groups:
        y += 12
        for k, line in enumerate(lines):
            y += 20 if k == 0 else LINE_H
            canvas.text(LEFT, y, line, "base" if k == 0 else "small")
        top = y + 8
        y = top
        for s, value in enumerate(group):
            if value is None:
                continue
            canvas.rect(LEFT, y, x_of(value) - LEFT, BAR_H, colour_of(s))
            canvas.text(x_of(value) + 6, y + BAR_H - 1, chart.value_format(value), "small")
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
    """Title, subtitle, the panels' names and cells with the row ticks on the left and the
    column names under each panel, the column label, the colour scale and the note."""
    canvas = Canvas()
    y = heading(canvas, chart.title, chart.subtitle) + 34
    count = len(chart.panels)
    panel_w = (PLOT_W - CELL_GAP * (count - 1)) / count
    low, high = chart.low, chart.high
    if any(not low <= v <= high for _, rows in chart.panels for row in rows for v in row):
        raise ValueError(f"a cell lies outside the scale {low:g}..{high:g}")
    spread = max(high - chart.centre, chart.centre - low)
    top = y + 12
    bottom = top
    for p, (name, rows) in enumerate(chart.panels):
        x0 = LEFT + p * (panel_w + CELL_GAP)
        cell_w = panel_w / len(chart.col_names)
        canvas.text(x0 + panel_w / 2, y, name, "base", "middle")
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                canvas.rect(x0 + c * cell_w + 0.5, top + r * CELL_H, cell_w - 1, CELL_H,
                            shade(value, chart.centre, spread))
        bottom = top + len(rows) * CELL_H
        for c, name in enumerate(chart.col_names):
            canvas.text(x0 + (c + 0.5) * cell_w, bottom + 18, name, "small", "middle")
    for row in chart.row_ticks:
        canvas.text(LEFT - 8, top + (row + 0.5) * CELL_H + 4, str(row), "small", "end")
    canvas.text(LEFT - 8, top - 8, chart.row_label, "small", "end")
    canvas.text(WIDTH - RIGHT, bottom + 40, chart.col_label, "small", "end")
    y = bottom + 66
    canvas.text(LEFT, y, chart.scale_label, "small")
    steps = 60
    for k in range(steps):
        canvas.rect(LEFT + k * SCALE_W / steps, y + 8, SCALE_W / steps + 0.5, 10,
                    shade(low + (high - low) * (k + 0.5) / steps, chart.centre, spread))
    for value in (low, chart.centre, high):
        canvas.text(LEFT + (value - low) / ((high - low) or 1) * SCALE_W, y + 36,
                    f"{value:.3g}", "small", "middle")
    finish(canvas, chart.note, y + 42, out)


def shade(value: float, centre: float, spread: float) -> str:
    """NEUTRAL at centre, full blue at centre - spread, full orange at centre + spread."""
    t = (value - centre) / spread if spread else 0.0
    return mix(NEUTRAL, PALETTE[0] if t < 0 else PALETTE[1], abs(t))


def mix(a: str, b: str, t: float) -> str:
    t = min(1.0, max(0.0, t))
    channels = [round(int(a[i:i + 2], 16) * (1 - t) + int(b[i:i + 2], 16) * t)
                for i in (1, 3, 5)]
    return "#" + "".join(f"{c:02x}" for c in channels)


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
    """Title and subtitle lines; returns the last baseline."""
    y = 4
    for line in wrap(title, "title"):
        y += 22
        canvas.text(LEFT, y, line, "title")
    y += 6
    for line in wrap(subtitle, "small"):
        y += LINE_H
        canvas.text(LEFT, y, line, "small")
    return y


def legend(canvas: Canvas, y: float, items: Sequence[tuple[str, str, str]]) -> float:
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


def legend_items(chart: LineChart) -> list[tuple[str, str, str]]:
    """A swatch per series name, in the colour of its first series, then the key's lines."""
    colours: dict[str, str] = {}
    for index, series in enumerate(chart.series):
        colours.setdefault(series.name, series_colour(series, index))
    return ([(name, colour, "swatch") for name, colour in colours.items()]
            + [(name, TEXT, "dashed" if dashed else "solid") for name, dashed in chart.key])


def series_colour(series: Series, index: int) -> str:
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


def colour_of(index: int) -> str:
    return PALETTE[index % len(PALETTE)]


def plot(canvas: Canvas, chart: LineChart, top: float, bottom: float) -> None:
    """Grid, ticks, reference lines, each series' line and rings, and each point's label
    where it fits."""
    y_ticks = nice_ticks(max(y for series in chart.series for _, y in series.points), 4)
    height = bottom - top
    for k, value in enumerate(y_ticks):
        y = bottom - value / y_ticks[-1] * height
        canvas.line([LEFT, WIDTH - RIGHT], [y, y], AXIS if k == 0 else GRID)
        canvas.text(LEFT - 8, y + 4, chart.y_format(value), "small", "end")
    x_of, x_ticks = x_axis(chart)
    for value in x_ticks:
        canvas.line([x_of(value)] * 2, [bottom, bottom + 5], AXIS)
        canvas.text(x_of(value), bottom + 22, number_text(value), "small", "middle")
    for value, label in chart.x_refs:
        canvas.line([x_of(value)] * 2, [top - 4, bottom], TEXT, 1.2, DASHES)
        canvas.text(x_of(value) - 6, top + 10, label, "small", "end")
    placed = [[(x_of(x), bottom - y / y_ticks[-1] * height) for x, y in series.points]
              for series in chart.series]
    for index, (series, points) in enumerate(zip(chart.series, placed, strict=True)):
        colour = series_colour(series, index)
        if chart.connect:
            canvas.line([x for x, _ in points], [y for _, y in points], colour, LINE_W,
                        DASHES if series.dashed else None)
        canvas.rings += [(x, y, colour) for x, y in points]
    labels = [(point, text, series_colour(series, index))
              for index, (series, points) in enumerate(zip(chart.series, placed, strict=True))
              if series.labels for point, text in zip(points, series.labels, strict=True)]
    segments = [(a, b) for points in placed for a, b in zip(points, points[1:])
                if chart.connect]
    markers = [point for points in placed for point in points]
    for (x, y), anchor, text, colour in place_labels(labels, markers, segments,
                                                     (LEFT, top - 12, WIDTH - RIGHT, bottom)):
        canvas.text(x, y, text, "small", anchor, colour)


def coinciding(chart: LineChart, height: float = PLOT_H) -> list[tuple[int, int]]:
    """Pairs (i, j), i < j, of series at the same x whose every point is closer in y than
    the line width when the chart is drawn at this height: series j hides series i."""
    hi = nice_ticks(max(y for series in chart.series for _, y in series.points), 4)[-1]
    found: list[tuple[int, int]] = []
    for i, a in enumerate(chart.series):
        for j in range(i + 1, len(chart.series)):
            b = dict(chart.series[j].points)
            if (a.points and set(b) == {x for x, _ in a.points}
                    and all(abs(y - b[x]) / hi * height < LINE_W for x, y in a.points)):
                found.append((i, j))
    return found


def x_axis(chart: LineChart) -> tuple[Callable[[float], float], list[float]]:
    """The value-to-px function of x and its ticks."""
    if chart.x_ticks and chart.x_log:
        lo = math.log2(min(chart.x_ticks)) - LOG_PAD
        hi = math.log2(max(chart.x_ticks)) + LOG_PAD
        return (lambda v: LEFT + (math.log2(v) - lo) / (hi - lo) * PLOT_W), list(chart.x_ticks)
    if chart.x_ticks:
        first, last = min(chart.x_ticks), max(chart.x_ticks)
        pad = (last - first) / (len(chart.x_ticks) - 1) / 2 if len(chart.x_ticks) > 1 else 1.0
        return ((lambda v: LEFT + (v - first + pad) / (last - first + 2 * pad) * PLOT_W),
                list(chart.x_ticks))
    end = max(x for series in chart.series for x, _ in series.points) * X_END
    ticks = [value for value in nice_ticks(end, 6) if value <= end]
    return (lambda v: LEFT + v / end * PLOT_W), ticks


def nice_ticks(hi: float, bins: int) -> list[float]:
    """Round ticks from 0 to at least hi, in at most bins steps of 1, 2, 5 or 10 x 10^k."""
    locator = MaxNLocator(nbins=bins, steps=[1, 2, 5, 10])
    return [float(v) for v in locator.tick_values(0, hi)]


def place_labels(labels: Sequence[tuple[Point, str, str]], markers: Sequence[Point],
                 segments: Sequence[tuple[Point, Point]],
                 bounds: Box) -> list[tuple[Point, str, str, str]]:
    """[((x, y), anchor, text, colour)] so that no label box overlaps another label, a ring
    (+-5 px) or a line, and every box lies inside bounds. A label without a free place is an
    error: the chart would hide a number."""
    rings = [(x - 5, y - 5, x + 5, y + 5) for x, y in markers]
    placed: list[Box] = []
    out: list[tuple[Point, str, str, str]] = []
    for (x, y), text, colour in labels:
        width = len(text) * CHAR_W["small"]
        for dx, dy, anchor in LABEL_PLACES:
            left = {"start": x + dx, "end": x + dx - width, "middle": x + dx - width / 2}[anchor]
            box = (left, y + dy - 11, left + width, y + dy + 3)
            if (inside(box, bounds) and not any(overlap(box, o, 2) for o in placed)
                    and not any(overlap(box, o, 0) for o in rings)
                    and not any(crosses(box, s) for s in segments)):
                placed.append(box)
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
    (xa, ya), (xb, yb) = segment
    steps = int(max(abs(xb - xa), abs(yb - ya)) / 2) + 1
    return any(box[0] - 1 <= xa + (xb - xa) * i / steps <= box[2] + 1
               and box[1] - 1 <= ya + (yb - ya) * i / steps <= box[3] + 1
               for i in range(steps + 1))
