"""Draw a line chart in the blog's look as an SVG; every matplotlib call of bench/plots.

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
from matplotlib.patches import Circle, FancyBboxPatch
from matplotlib.ticker import MaxNLocator

WIDTH, LEFT, RIGHT = 711, 64, 20
PLOT_W, PLOT_H = WIDTH - LEFT - RIGHT, 250
LINE_H = 18  # baseline to baseline of 14 px lines
NOTE_LINES = 4  # the most lines a note may take
LINE_W = 1.8  # px, as the blog's .l1-.l4
X_END = 1.03  # a linear x axis ends this far past the largest value
LOG_PAD = 0.25  # octaves a log x axis reaches past the outer ticks
FONT = "font-family: system-ui, -apple-system, 'Segoe UI', sans-serif"  # the blog's stack
BG, TEXT, STRONG, MUTED = "#fcfcfb", "#52514e", "#0b0b0b", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
PALETTE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a5cd6", "#52514e")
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


@dataclass(frozen=True)
class Series:
    """One line: its legend name, its points (x, y) and the label written at each point, or
    no labels at all."""
    name: str
    points: Sequence[Point]
    labels: Sequence[str]


@dataclass(frozen=True)
class LineChart:
    """A line chart. x_ticks given: x is log2 with a tick at each of them; else linear from 0
    to just past the largest x. A series without labels has none at its points."""
    title: str
    subtitle: str
    note: str  # paragraphs split by "\n", each starting a new line
    x_label: str
    y_label: str
    series: Sequence[Series]
    x_ticks: Sequence[float] = ()


class Canvas:
    """What is drawn, kept until the height is known; save() renders it in drawing order."""

    def __init__(self) -> None:
        self.texts: list[tuple[float, float, str, str, str, str | None]] = []
        self.lines: list[tuple[list[float], list[float], str, float, float]] = []
        self.swatches: list[tuple[float, float, str]] = []
        self.rings: list[tuple[float, float, str]] = []

    def text(self, x: float, y: float, value: str, kind: str, anchor: str = "start",
             colour: str | None = None) -> None:
        self.texts.append((x, y, value, kind, anchor, colour))

    def line(self, xs: list[float], ys: list[float], colour: str, width: float = 1,
             alpha: float = 1) -> None:
        self.lines.append((xs, ys, colour, width, alpha))

    def save(self, path: Path, height: float) -> None:
        figure = Figure(figsize=(WIDTH / 72, height / 72), dpi=72, facecolor=BG)
        axes = figure.add_axes((0, 0, 1, 1))  # pyright: ignore[reportUnknownMemberType]
        axes.set_xlim(0, WIDTH)
        axes.set_ylim(height, 0)
        axes.set_axis_off()
        for xs, ys, colour, width, alpha in self.lines:
            axes.plot(  # pyright: ignore[reportUnknownMemberType]
                xs, ys, color=colour, linewidth=width, alpha=alpha, solid_capstyle="butt",
                solid_joinstyle="round")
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
        svg = stream.getvalue().replace(f'width="{WIDTH}pt" height="{height:g}pt"',
                                        f'width="{WIDTH}px" height="{height:g}px"', 1)
        # matplotlib quotes every family name but its own aliases, so it cannot write the CSS
        # keyword system-ui; it measures with DejaVu Sans, the browser draws with the blog's.
        svg, count = re.subn(r"font-family: [^;\"]*", FONT, svg)
        if not count:
            raise ValueError("no font-family in the SVG to replace")
        path.write_text(svg, encoding="utf-8")


def draw_lines(chart: LineChart, out: Path) -> None:
    """Title, subtitle, legend, y label, plot, x label and note, top to bottom, into out."""
    canvas = Canvas()
    y = heading(canvas, chart.title, chart.subtitle)
    y = legend(canvas, y + 28, [series.name for series in chart.series])
    canvas.text(LEFT, y + 32, chart.y_label, "small")
    top = y + 56
    bottom = top + PLOT_H
    plot(canvas, chart, top, bottom)
    canvas.text(WIDTH - RIGHT, bottom + 42, chart.x_label, "small", "end")
    y = bottom + 48
    note = [line for paragraph in chart.note.split("\n")
            for line in textwrap.wrap(paragraph, width=int(PLOT_W / CHAR_W["small"]))]
    if len(note) > NOTE_LINES:
        raise ValueError(f"the note takes {len(note)} lines, more than {NOTE_LINES}: {note}")
    for line in note:
        y += LINE_H
        canvas.text(LEFT, y, line, "small")
    canvas.save(out, y + 14)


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


def legend(canvas: Canvas, y: float, names: Sequence[str]) -> float:
    """A swatch and a name per series, a new row when one would pass the right edge; returns
    the last row's baseline."""
    x = LEFT
    for index, name in enumerate(names):
        width = 14 + len(name) * CHAR_W["base"]
        if x > LEFT and x + width > WIDTH - RIGHT:
            x, y = LEFT, y + 24
        canvas.swatches.append((x, y - 9, colour_of(index)))
        canvas.text(x + 14, y, name, "base")
        x += width + 16
    return y


def colour_of(index: int) -> str:
    return PALETTE[index % len(PALETTE)]


def plot(canvas: Canvas, chart: LineChart, top: float, bottom: float) -> None:
    """Grid, ticks, each series' line and rings, and each point's label where it fits."""
    y_ticks = nice_ticks(max(y for series in chart.series for _, y in series.points), 4)
    for k, value in enumerate(y_ticks):
        y = bottom - value / y_ticks[-1] * PLOT_H
        canvas.line([LEFT, WIDTH - RIGHT], [y, y], AXIS if k == 0 else GRID)
        canvas.text(LEFT - 8, y + 4, f"{value:g}", "small", "end")
    x_of, x_ticks = x_axis(chart)
    for value in x_ticks:
        canvas.line([x_of(value)] * 2, [bottom, bottom + 5], AXIS)
        canvas.text(x_of(value), bottom + 22, f"{value:g}", "small", "middle")
    placed = [[(x_of(x), bottom - y / y_ticks[-1] * PLOT_H) for x, y in series.points]
              for series in chart.series]
    for index, points in enumerate(placed):
        canvas.line([x for x, _ in points], [y for _, y in points], colour_of(index), LINE_W)
        canvas.rings += [(x, y, colour_of(index)) for x, y in points]
    labels = [(point, text, colour_of(index))
              for index, (series, points) in enumerate(zip(chart.series, placed, strict=True))
              if series.labels for point, text in zip(points, series.labels, strict=True)]
    segments = [(a, b) for points in placed for a, b in zip(points, points[1:])]
    markers = [point for points in placed for point in points]
    for (x, y), anchor, text, colour in place_labels(labels, markers, segments,
                                                     (LEFT, top - 12, WIDTH - RIGHT, bottom)):
        canvas.text(x, y, text, "small", anchor, colour)


def x_axis(chart: LineChart) -> tuple[Callable[[float], float], list[float]]:
    """The value-to-px function of x and its ticks."""
    if chart.x_ticks:
        lo = math.log2(min(chart.x_ticks)) - LOG_PAD
        hi = math.log2(max(chart.x_ticks)) + LOG_PAD
        return (lambda v: LEFT + (math.log2(v) - lo) / (hi - lo) * PLOT_W), list(chart.x_ticks)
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
