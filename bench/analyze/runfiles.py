"""Read one run's files for the analyses: plain or gzip CSV, headers, long tables, phases.

Every sampler writes a long table, `wall_ts, metric, labels, value`, under '# key: value'
lines; any CSV of a run may be gzip-compressed after the run as `<name>.csv.gz`. Times are
Unix wall seconds. A counter's change over a phase is taken over counter_windows, which use
the samplers' edge ticks. The steady window of a level is summarize.py's: from the first send
of its steady requests to its last dispatch. An analysis that finds nothing to compute writes
no file and prints one line "nema podataka: <reason>" into its log.
"""

import argparse
import bisect
import csv
import gzip
import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from summarize import last_dispatch, steady_requests

Samples = list[tuple[float, float]]
Series = dict[tuple[str, str], Samples]  # (metric, labels text) -> sorted (wall_ts, value)
LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')
EDGE = "sampler.edge"


@dataclass(frozen=True)
class Phase:
    name: str
    level: str
    start: float
    end: float

    @property
    def key(self) -> str:
        return f"{self.name}/{self.level}"


def find(run_dir: Path, name: str) -> Path | None:
    """<run>/<name> or <run>/<name>.gz, whichever exists."""
    for path in (run_dir / name, run_dir / f"{name}.gz"):
        if path.is_file():
            return path
    return None


def open_text(path: Path, newline: str = "") -> TextIO:
    """Lines end at any of \r, \n, \r\n by default; newline="\n" ends them at \n only."""
    if path.suffix == ".gz":
        return gzip.open(path, "rt", newline=newline)
    return path.open(newline=newline)


def data_lines(handle: TextIO) -> Iterator[str]:
    return (line for line in handle if not line.startswith("#"))


def read_header(path: Path) -> dict[str, str]:
    """The leading '# key: value' lines."""
    header: dict[str, str] = {}
    with open_text(path) as handle:
        for line in handle:
            if not line.startswith("# "):
                break
            key, _, value = line[2:].rstrip("\n").partition(": ")
            header[key] = value
    return header


def read_rows(path: Path) -> list[dict[str, str]]:
    with open_text(path) as handle:
        return list(csv.DictReader(data_lines(handle)))


def labels(text: str) -> dict[str, str]:
    return dict(LABEL.findall(text))


def number(text: str) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def read_long(path: Path, keep: Callable[[str], bool],
              parse: Callable[[str, str], float | None] = lambda _, text: number(text)
              ) -> Series:
    """The samples of the metrics `keep` accepts; `parse(metric, text)` turns a value into a
    number (default: finite floats), and a value it gives None for is left out."""
    series: Series = {}
    with open_text(path) as handle:
        for row in csv.reader(data_lines(handle)):
            if len(row) != 4 or row[0] == "wall_ts" or not keep(row[1]):
                continue
            value = parse(row[1], row[3])
            if value is not None:
                series.setdefault((row[1], row[2]), []).append((float(row[0]), value))
    for samples in series.values():
        samples.sort()
    return series


def grouped(series: Series, metric: str, names: Sequence[str]) -> dict[tuple[str, ...], Samples]:
    """One metric per value of the labels `names`, summed over its other label sets at each
    wall_ts."""
    acc: dict[tuple[str, ...], dict[float, float]] = {}
    for (name, text), samples in series.items():
        if name != metric:
            continue
        found = labels(text)
        sums = acc.setdefault(tuple(found.get(n, "") for n in names), {})
        for t, v in samples:
            sums[t] = sums.get(t, 0.0) + v
    return {key: sorted(sums.items()) for key, sums in acc.items()}


def last_at(samples: Samples, t: float) -> float | None:
    """The value of the last sample at or before t."""
    index = bisect.bisect_right(samples, (t, math.inf)) - 1
    return samples[index][1] if index >= 0 else None


def change(samples: Samples, a: float, b: float) -> float | None:
    """A counter's last value at or before b minus its last value at or before a."""
    start, end = last_at(samples, a), last_at(samples, b)
    return None if start is None or end is None else end - start


def inside(samples: Samples, a: float, b: float) -> Samples:
    return [(t, v) for t, v in samples if a <= t <= b]


def phase_edges(series: Series) -> dict[str, float]:
    """Per phase key, when the sampler saw it end: its sampler.edge row, written just after the
    extra tick taken at that moment. Read `EDGE` into the series to have it."""
    edges: dict[str, float] = {}
    for (metric, text), samples in series.items():
        found = labels(text)
        if metric == EDGE and "level" in found:
            edges.setdefault(f"{found['phase']}/{found['level']}", samples[0][0])
    return edges


def counter_windows(phases: Sequence[Phase], edges: Mapping[str, float]) -> list[Phase]:
    """The phases with the bounds a counter's change is taken over. Each starts where the
    previous one ended. A load or calibration phase ends at its edge tick, so the tail of its
    work stays in it; an idle phase ends at the next phase's start, so the head of the next
    load stays out of it. A phase without an edge row ends at its own end."""
    windows: list[Phase] = []
    for index, phase in enumerate(phases):
        start = windows[-1].end if windows else phase.start
        following = phases[index + 1] if index + 1 < len(phases) else None
        if phase.name == "idle" and following is not None:
            end = following.start
        elif phase.key in edges:
            end = edges[phase.key]
        else:
            print(f"no sampler.edge for {phase.key}; its window ends at the phase end")
            end = phase.end
        windows.append(Phase(phase.name, phase.level, start, max(start, end)))
    return windows


def read_phases(run_dir: Path) -> list[Phase]:
    path = find(run_dir, "metrics/phases.csv")
    if path is None:
        return []
    return [Phase(r["phase"], r["level"], float(r["wall_start_unix"]), float(r["wall_end_unix"]))
            for r in read_rows(path)]


def interrupted_load(run_dir: Path, phases: Sequence[Phase], end: float) -> Phase | None:
    """The load phase a stopped run left open: the last level of metrics/requests.csv without
    a load row in metrics/phases.csv, from its first send to `end`."""
    path = find(run_dir, "metrics/requests.csv")
    if path is None:
        return None
    closed = {p.level for p in phases if p.name == "load"}
    sends: dict[str, list[float]] = {}
    for r in read_rows(path):
        if r["level"] not in closed and r["t_send"]:
            sends.setdefault(r["level"], []).append(float(r["t_send"]))
    if not sends:
        return None
    header = read_header(path)
    level, times = list(sends.items())[-1]
    start = min(times) + float(header["wall_anchor_unix"]) - float(header["monotonic_anchor"])
    if (phases and start < phases[-1].end) or end <= start:
        return None
    return Phase("load", level, start, end)


def steady_windows(run_dir: Path) -> dict[str, tuple[float, float]]:
    """Per level, summarize.py's steady window on the wall clock; empty without requests.csv."""
    path = find(run_dir, "metrics/requests.csv")
    if path is None:
        return {}
    header, requests = read_header(path), read_rows(path)
    offset = float(header["wall_anchor_unix"]) - float(header["monotonic_anchor"])
    windows: dict[str, tuple[float, float]] = {}
    for level in dict.fromkeys(r["level"] for r in requests):
        steady = steady_requests(requests, level)
        if steady:
            start = min(float(r["t_send"]) for r in steady)
            end = last_dispatch([r for r in requests if r["level"] == level])
            windows[level] = (start + offset, end + offset)
    return windows


def server_argv(run_dir: Path) -> list[str]:
    path = find(run_dir, "config/server_argv.txt")
    return path.read_text().split("\n") if path else []


def flag(argv: Sequence[str], *names: str) -> str | None:
    """The value after the first of `names` in argv."""
    for index, item in enumerate(argv[:-1]):
        if item in names:
            return argv[index + 1]
    return None


def fmt(value: float | None, digits: int = 4) -> str:
    if value is None:
        return ""
    return f"{value:.0f}" if value == int(value) else f"{value:.{digits}f}"


def arguments(description: str, default: str) -> tuple[Path, Path]:
    """--run-dir and --out (default <run>/summary/<default>)."""
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    run_dir: Path = args.run_dir
    out: Path | None = args.out
    return run_dir, out or run_dir / "summary" / default


def no_data(reason: str) -> None:
    print(f"nema podataka: {reason}")


def write_table(out: Path, comments: Sequence[str], fields: Sequence[str],
                rows: Sequence[Sequence[str]]) -> None:
    """Write '# ' comment lines, then the table; an existing file is never overwritten."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", newline="") as handle:
        handle.writelines(f"# {line}\n" for line in comments)
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(rows)
    print(f"wrote {out}: {len(rows)} rows")
