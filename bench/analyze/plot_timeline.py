"""Draw one SVG timeline per level: request bars per worker, server queues, KV usage, preemptions.

Per level with a load phase in metrics/phases.csv, from the start of that load phase to the
end of the level's idle phase (or of the load phase when there is none), on wall seconds
since the load start:
  requests     one lane per worker of metrics/requests.csv; a request is a bar from t_send to
               t_first_content (light) and on to t_end (dark), or grey to t_end without a first
               content; warm-up requests are drawn faded. Request times are on the client's
               monotonic clock and are moved to wall time with the anchors of the
               requests.csv header: wall = t - monotonic_anchor + wall_anchor_unix
  server       vllm:num_requests_running and vllm:num_requests_waiting, summed over engines
  kv           vllm:kv_cache_usage_perc, the highest engine
  preemptions  a red band over every interval between two /metrics samples in which
               vllm:num_preemptions_total (summed over engines) rose, labelled with the rise;
               the counter says neither which request nor when inside the interval
Writes summary/timeline/c<level>.svg. Stdlib only; the same files give the same bytes.

Usage: python3 bench/analyze/plot_timeline.py --run-dir DIR [--out DIR]
"""

from pathlib import Path
from xml.sax.saxutils import escape

from runfiles import (Phase, Samples, Series, arguments, find, grouped, inside, last_at,
                      no_data, read_header, read_long, read_phases, read_rows)

RUNNING, WAITING = "vllm:num_requests_running", "vllm:num_requests_waiting"
KV, PREEMPT = "vllm:kv_cache_usage_perc", "vllm:num_preemptions_total"
WIDTH, LEFT, RIGHT, PANEL, GAP = 1200, 80, 20, 150, 40
STEPS = (1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1200, 1800, 3600)


class Axis:
    """Maps wall time in [start, end] to x pixels."""

    def __init__(self, start: float, end: float) -> None:
        self.start, self.span = start, max(end - start, 1e-9)

    def x(self, t: float) -> float:
        return LEFT + (t - self.start) / self.span * (WIDTH - LEFT - RIGHT)


def windows(phases: list[Phase]) -> dict[str, tuple[float, float]]:
    found: dict[str, tuple[float, float]] = {}
    for i, phase in enumerate(phases):
        if phase.name == "load":
            after = phases[i + 1] if i + 1 < len(phases) else None
            idle = after if after and after.name == "idle" and after.level == phase.level else None
            found[phase.level] = (phase.start, idle.end if idle else phase.end)
    return found


def text(x: float, y: float, content: str, anchor: str = "start", size: int = 11) -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}">'
            f"{escape(content)}</text>")


def time_ticks(axis: Axis, top: float, bottom: float) -> list[str]:
    step = next((s for s in STEPS if axis.span / s <= 12), STEPS[-1])
    parts: list[str] = []
    for i in range(int(axis.span // step) + 1):
        x = axis.x(axis.start + i * step)
        parts += [f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}" y2="{bottom:.1f}" '
                  'stroke="#ddd"/>', text(x, bottom + 14, f"{i * step} s", "middle")]
    return parts


def lanes(axis: Axis, top: float, requests: list[dict[str, str]], offset: float,
          lane: float) -> list[str]:
    workers = sorted({r["worker"] for r in requests}, key=lambda w: int(w) if w.isdigit() else 0)
    row = {w: i for i, w in enumerate(workers)}
    parts: list[str] = []
    for r in requests:
        if not r["t_send"] or not r["t_end"]:
            continue
        y = top + row[r["worker"]] * lane
        send, end = float(r["t_send"]) + offset, float(r["t_end"]) + offset
        first = float(r["t_first_content"]) + offset if r["t_first_content"] else None
        fade = ' opacity="0.35"' if r["warmup"] != "0" else ""
        pieces = [(send, first, "#9ecae1"), (first, end, "#3182bd")] if first else [
            (send, end, "#999")]
        for a, b, color in pieces:
            parts.append(f'<rect x="{axis.x(a):.2f}" y="{y:.2f}" '
                         f'width="{max(axis.x(b) - axis.x(a), 0.5):.2f}" '
                         f'height="{max(lane - 0.3, 0.5):.2f}" fill="{color}"{fade}/>')
    return [text(LEFT - 6, top + 10, f"{len(workers)} workers", "end")] + parts


def line(axis: Axis, top: float, samples: Samples, high: float, color: str) -> str:
    points = " ".join(f"{axis.x(t):.1f},{top + PANEL - v / high * PANEL:.1f}"
                      for t, v in samples)
    return f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.2"/>'


def panel(axis: Axis, top: float, title: str, series: list[tuple[str, Samples, str]],
          high: float) -> list[str]:
    parts = [f'<rect x="{LEFT}" y="{top}" width="{WIDTH - LEFT - RIGHT}" height="{PANEL}" '
             'fill="none" stroke="#999"/>', text(LEFT - 6, top + 10, f"{high:g}", "end"),
             text(LEFT - 6, top + PANEL, "0", "end"), text(LEFT, top - 6, title)]
    for i, (name, samples, color) in enumerate(series):
        parts += [line(axis, top, samples, high, color),
                  text(WIDTH - RIGHT - 120 * (i + 1), top - 6, name)]
        parts.append(f'<rect x="{WIDTH - RIGHT - 120 * (i + 1) - 14}" y="{top - 15}" '
                     f'width="10" height="10" fill="{color}"/>')
    return parts


def preemption_bands(axis: Axis, preempt: Samples, top: float, bottom: float) -> list[str]:
    parts: list[str] = []
    window = inside(preempt, axis.start, axis.start + axis.span)
    before = last_at(preempt, axis.start)
    points = ([(axis.start, before)] if before is not None else []) + window
    bands = [(a, b, vb - va) for (a, va), (b, vb) in zip(points, points[1:]) if vb > va]
    for i, (a, b, rise) in enumerate(bands):
        parts += [f'<rect x="{axis.x(a):.2f}" y="{top:.1f}" '
                  f'width="{max(axis.x(b) - axis.x(a), 1):.2f}" '
                  f'height="{bottom - top:.1f}" fill="#e6550d" opacity="0.18"/>',
                  text(axis.x(b), top - 18 + 9 * (i % 3), f"+{rise:g}", "middle", 9)]
    return parts


def svg(level: str, axis: Axis, requests: list[dict[str, str]], offset: float,
        series: Series) -> str:
    workers = len({r["worker"] for r in requests}) or 1
    lane = max(0.8, min(6.0, 600 / workers))
    top = 64.0
    lanes_bottom = top + workers * lane
    server_top = lanes_bottom + GAP
    kv_top = server_top + PANEL + GAP
    bottom = kv_top + PANEL
    running = grouped(series, RUNNING, ()).get((), [])
    waiting = grouped(series, WAITING, ()).get((), [])
    kv_max: dict[float, float] = {}
    for samples in grouped(series, KV, ("engine",)).values():
        for t, v in samples:
            kv_max[t] = max(v, kv_max.get(t, v))
    end = axis.start + axis.span
    running, waiting = inside(running, axis.start, end), inside(waiting, axis.start, end)
    kv = inside(sorted(kv_max.items()), axis.start, end)
    high = max([v for _, v in running + waiting] + [1.0])
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" '
             f'height="{bottom + 30:.0f}" font-family="sans-serif">',
             '<rect width="100%" height="100%" fill="white"/>',
             text(LEFT, 20, f"level {level}: requests per worker, server, KV cache", size=13)]
    parts += time_ticks(axis, top, bottom)
    parts += lanes(axis, top, requests, offset, lane)
    parts += panel(axis, server_top, "server (sum over engines)",
                   [("running", running, "#3182bd"), ("waiting", waiting, "#e6550d")], high)
    parts += panel(axis, kv_top, "kv_cache_usage_perc (max over engines)",
                   [("kv", kv, "#31a354")], 1.0)
    parts += preemption_bands(axis, grouped(series, PREEMPT, ()).get((), []), top, bottom)
    return "\n".join(parts + ["</svg>"]) + "\n"


def main() -> None:
    run_dir, out = arguments("One SVG timeline per level.", "timeline")
    requests_path, metrics = find(run_dir, "metrics/requests.csv"), find(run_dir,
                                                                          "metrics/metrics.csv")
    phases = read_phases(run_dir)
    levels = windows(phases)
    if requests_path is None or metrics is None or not levels:
        no_data("needs metrics/requests.csv, metrics/metrics.csv and a load phase")
        return
    header = read_header(requests_path)
    offset = float(header["wall_anchor_unix"]) - float(header["monotonic_anchor"])
    requests = read_rows(requests_path)
    series = read_long(metrics, lambda m: m in (RUNNING, WAITING, KV, PREEMPT))
    out.mkdir(parents=True, exist_ok=True)
    for level, (start, end) in levels.items():
        mine = [r for r in requests if r["level"] == level]
        path: Path = out / f"c{level}.svg"
        with path.open("x") as handle:
            handle.write(svg(level, Axis(start, end), mine, offset, series))
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
