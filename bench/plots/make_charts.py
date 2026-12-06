"""Draw one chart of a kind over the summaries of the given runs: an SVG and its CSV.

Kinds:
  by-level  one quantity of summary/summary.csv against the number of clients (--column)
  tradeoff  output (agg_tok_s) against time per output token (tpot_p50_ms), a point per level
A run is DIR or DIR=LABEL. Without a label its legend name is said in words from the run's
config/server_argv.txt (tensor, data and expert parallel, EPLB, speculative decoding); settings
in which the runs also differ are named in the chart's note. The chart reads only summary/ and
config/server_argv.txt of each run. It writes --out and, beside it, the same name with .csv:
the values drawn as summary.csv writes them; neither is ever overwritten.

Usage: python3 bench/plots/make_charts.py --kind KIND --runs DIR[=LABEL] ... --out FILE.svg
       [--column NAME]
"""

import argparse
import csv
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import by_level
import style
import tradeoff

KINDS = ("by-level", "tradeoff")
SUMMARY, ARGV = "summary/summary.csv", "config/server_argv.txt"
ALIASES = {"-tp": "--tensor-parallel-size", "-dp": "--data-parallel-size",
           "-pp": "--pipeline-parallel-size"}
NAMED = {"--tensor-parallel-size", "--data-parallel-size", "--pipeline-parallel-size",
         "--enable-expert-parallel", "--enable-eplb", "--eplb-config", "--speculative-config"}
NOT_SETTINGS = {"--host", "--port", "--served-model-name"}
PROFILER = "--profiler-config"  # its sub-options name the run's own folder; only on or off counts


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw one chart over the summaries of runs",
                                     allow_abbrev=False)
    parser.add_argument("--kind", required=True, choices=KINDS)
    parser.add_argument("--runs", required=True, nargs="+", metavar="DIR[=LABEL]")
    parser.add_argument("--out", required=True, type=Path, help="the SVG file to write")
    parser.add_argument("--column", choices=sorted(by_level.WORDS),
                        help="by-level: the summary.csv column to draw")
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        sys.exit(f"no {path}")
    with path.open(newline="") as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


def server_argv(run_dir: Path) -> tuple[str, dict[str, str]]:
    """The model and {flag: value} of `vllm serve`; a flag without a value is "on"."""
    path = run_dir / ARGV
    if not path.is_file():
        sys.exit(f"no {path}")
    tokens = path.read_text().split("\n")
    model = tokens[2] if len(tokens) > 2 and tokens[1] == "serve" else "?"
    flags: dict[str, str] = {}
    for index, token in enumerate(tokens[3:], start=3):
        if not token.startswith("-"):
            continue
        name, _, value = token.partition("=")
        following = tokens[index + 1] if index + 1 < len(tokens) else ""
        if not value:
            value = following if following and not following.startswith("-") else "on"
        if name.startswith(PROFILER):
            name, value = PROFILER, "on"
        flags[ALIASES.get(name, name)] = value
    return model, flags


def layout_name(flags: Mapping[str, str]) -> str:
    """The server's layout in words, e.g. "tensor parallel + expert parallel, 4 GPUs"."""
    tp, dp, pp = (int(flags.get(f"--{kind}-parallel-size", "1"))
                  for kind in ("tensor", "data", "pipeline"))
    ep = " + expert parallel" if "--enable-expert-parallel" in flags else ""
    if dp > 1 and tp > 1:
        name = f"data parallel ×{dp} of tensor parallel ×{tp}{ep}"
    elif dp > 1:
        name = f"data parallel ×{dp}{ep}"
    elif tp > 1:
        name = f"tensor parallel{ep}, {tp} GPUs"
    else:
        name = "one GPU"
    if pp > 1:
        name += f", pipeline parallel ×{pp}"
    if "--enable-eplb" in flags:
        name += ", EPLB"
    if "--speculative-config" in flags:
        method = str(json.loads(flags["--speculative-config"]).get("method", "?"))
        name += ", MTP" if method == "mtp" else f", speculative decoding ({method})"
    return name


def differences(names: Sequence[str], flags: Sequence[Mapping[str, str]]) -> str:
    """The settings, other than those in the names, that are not the same in every run;
    settings that split the runs the same way are named together."""
    keys = sorted({key for f in flags for key in f} - NAMED - NOT_SETTINGS)
    split: dict[tuple[int, ...], list[str]] = {}  # per run, the first run with its value
    for key in keys:
        values = tuple(f.get(key, "not set") for f in flags)
        if len(set(values)) > 1:
            split.setdefault(tuple(values.index(v) for v in values), []).append(key)
    parts = [", ".join(group_text(names, flags, together, run) for run in sorted(set(by)))
             for by, together in split.items()]
    return f"The configurations also differ in: {'; '.join(parts)}." if parts else ""


def group_text(names: Sequence[str], flags: Sequence[Mapping[str, str]], keys: Sequence[str],
               first: int) -> str:
    """"--a 1 and --b 2 (names)" for the runs whose values equal those of run `first`."""
    values = [flags[first].get(key, "not set") for key in keys]
    same = [n for n, f in zip(names, flags, strict=True)
            if [f.get(key, "not set") for key in keys] == values]
    settings = " and ".join(setting_text(key, value) for key, value in zip(keys, values))
    return f"{settings} ({'; '.join(same)})"


def setting_text(key: str, value: str) -> str:
    if key == PROFILER:
        return "torch profiler " + ("set" if value == "on" else "not set")
    return f"{key} {'set' if value == 'on' else value}"


def write_csv(rows: Sequence[Mapping[str, str]], path: Path) -> None:
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse()
    kind: str = args.kind
    column: str | None = args.column
    out: Path = args.out
    if (kind == "by-level") != (column is not None):
        sys.exit("--column is required for by-level and only for it")
    given = [(Path(path), label) for path, _, label in (a.partition("=") for a in args.runs)]
    argv = [server_argv(path) for path, _ in given]
    names = [label or layout_name(flags) for (_, label), (_, flags) in zip(given, argv)]
    if len(set(names)) != len(names):
        sys.exit(f"two runs have one name: {'; '.join(names)}; give DIR=LABEL")
    runs = {name: read_rows(path / SUMMARY) for name, (path, _) in zip(names, given)}
    models = {model for model, _ in argv}
    context = f"model {models.pop()}" if len(models) == 1 else "models differ between the runs"
    note = differences(names, [flags for _, flags in argv])
    if out.exists() or out.with_suffix(".csv").exists():
        sys.exit(f"{out} or its .csv exists; not overwritten")
    if column:
        chart, rows = by_level.chart(runs, column, context, note)
    else:
        chart, rows = tradeoff.chart(runs, context, note)
    style.draw_lines(chart, out)
    write_csv(rows, out.with_suffix(".csv"))
    print(f"wrote {out} and {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
