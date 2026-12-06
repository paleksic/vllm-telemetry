"""Draw one chart of a kind over the summaries of the given runs into one SVG.

Kinds:
  by-level  one column of summary/summary.csv against the load level (--column)
  tradeoff  agg_tok_s against tpot_p50_ms, one point per level
A run is given as DIR or DIR=LABEL; without a label it is the run folder's name. The chart
reads only <run>/summary/; it writes nothing but --out.

Usage: python3 bench/plots/make_charts.py --kind KIND --runs DIR[=LABEL] ... --out FILE.svg
       [--column NAME]
"""

import argparse
import csv
import sys
from pathlib import Path

import by_level
import style
import tradeoff

KINDS = ("by-level", "tradeoff")
SUMMARY = "summary/summary.csv"


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw one chart over the summaries of runs",
                                     allow_abbrev=False)
    parser.add_argument("--kind", required=True, choices=KINDS)
    parser.add_argument("--runs", required=True, nargs="+", metavar="DIR[=LABEL]")
    parser.add_argument("--out", required=True, type=Path, help="the SVG file to write")
    parser.add_argument("--column", help="by-level: the summary.csv column to draw")
    return parser.parse_args()


def run_label(arg: str) -> tuple[Path, str]:
    """DIR=LABEL or DIR, whose label is then the folder's name."""
    path, _, label = arg.partition("=")
    return Path(path), label or Path(path).name


def read_summary(run_dir: Path) -> list[dict[str, str]]:
    path = run_dir / SUMMARY
    if not path.is_file():
        sys.exit(f"{run_dir}: no {SUMMARY}")
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    args = parse()
    kind: str = args.kind
    column: str | None = args.column
    out: Path = args.out
    if (kind == "by-level") != (column is not None):
        sys.exit("--column is required for by-level and only for it")
    given = [run_label(arg) for arg in args.runs]
    labels = [label for _, label in given]
    if len(set(labels)) != len(labels):
        sys.exit(f"two runs share a label: {', '.join(labels)}; give DIR=LABEL")
    runs = {label: read_summary(path) for path, label in given}
    for label, rows in runs.items():
        needed = [column] if column else [tradeoff.X, tradeoff.Y]
        missing = [name for name in needed if rows and name not in rows[0]]
        if missing or not rows:
            sys.exit(f"{label}: {SUMMARY} has no rows or no column {', '.join(missing)}")
    if out.exists():
        sys.exit(f"{out} exists; not overwritten")
    chart = by_level.chart(runs, column) if column else tradeoff.chart(runs)
    style.draw(chart, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
