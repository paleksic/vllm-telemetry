"""Draw one chart of a kind over the summaries of the given runs: an SVG and its CSV.

Kinds:
  by-level  one quantity of summary/summary.csv against the number of clients (--column)
  tradeoff  output (agg_tok_s) against time per output token (tpot_p50_ms), a point per level
A run is DIR or DIR=LABEL. Without a label its legend name is said in words from the run's
config/server_argv.txt (tensor, data and expert parallel, GPUs, EPLB, speculative decoding),
plus, when they differ between the runs, the routing simulation of config/server_env.txt and
the prompt set and token lengths of [load] in config/<name>.toml. When the runs' scheduler
limits differ, the note says so in one sentence; every setting that differs (flag, the
environment the harness set, [load] key), the profiler included, is a column of the CSV. The
chart reads only summary/ and config/ of each run. It writes --out and, beside it, the same
name with .csv: the values drawn as summary.csv writes them; neither is ever overwritten.

Usage: python3 bench/plots/make_charts.py --kind KIND --runs DIR[=LABEL] ... --out FILE.svg
       [--column NAME]
"""

import argparse
import csv
import json
import sys
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import by_level
import style
import tradeoff

KINDS = ("by-level", "tradeoff")
SUMMARY, ARGV, ENV = "summary/summary.csv", "config/server_argv.txt", "config/server_env.txt"
ROUTING_SIM = "env:VLLM_MOE_ROUTING_SIMULATION_STRATEGY"
PROMPTS, MAX_TOKENS = "load:prompt_set", "load:max_tokens"
PROMPT_TOKENS = "load:target_prompt_tokens"
WORDED = {ROUTING_SIM, PROMPTS, PROMPT_TOKENS, MAX_TOKENS}
ALIASES = {"-tp": "--tensor-parallel-size", "-dp": "--data-parallel-size",
           "-pp": "--pipeline-parallel-size"}
NAMED = {"--tensor-parallel-size", "--data-parallel-size", "--pipeline-parallel-size",
         "--enable-expert-parallel", "--enable-eplb", "--eplb-config", "--speculative-config"}
NOT_SETTINGS = {"--host", "--port", "--served-model-name"}
PROFILER = "--profiler-config"  # its sub-options name the run's own folder; only on or off counts
SCHEDULER = ("--max-num-seqs", "--max-num-batched-tokens")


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


def harness_settings(run_dir: Path) -> dict[str, str]:
    """The environment the harness set for the server (the lines of server_env.txt before
    "server sees:"/"server gets:"), as env:<KEY>, and the [load] table, as load:<key>."""
    found: dict[str, str] = {}
    path = run_dir / ENV
    for line in path.read_text().splitlines() if path.is_file() else []:
        if line.startswith("server "):
            break
        key, _, value = line.partition("=")
        found[f"env:{key}"] = value
    for toml in sorted((run_dir / "config").glob("*.toml"))[:1]:
        found |= {f"load:{key}": text(value) for key, value in load_table(toml).items()}
    return found


def load_table(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        load: Any = tomllib.load(handle).get("load", {})
    return dict(load)


def text(value: object) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def worded(settings: Mapping[str, str], keys: Sequence[str]) -> str:
    """Words for the worded settings among `keys`, the ones that differ between the runs."""
    words: list[str] = []
    if ROUTING_SIM in keys and ROUTING_SIM in settings:
        words.append(f"routing {settings[ROUTING_SIM].replace('_', ' ')}")
    if PROMPTS in keys and PROMPTS in settings:
        words.append(f"prompts {settings[PROMPTS]}")
    if (PROMPT_TOKENS in keys or MAX_TOKENS in keys) and MAX_TOKENS in settings:
        words.append(f"{settings.get(PROMPT_TOKENS, '?')}/{settings[MAX_TOKENS]} tokens")
    return "".join(f", {word}" for word in words)


def sizes(flags: Mapping[str, str]) -> tuple[int, int, int]:
    """Tensor, data and pipeline parallel sizes; 1 when not set."""
    tp, dp, pp = (int(flags.get(f"--{kind}-parallel-size", "1"))
                  for kind in ("tensor", "data", "pipeline"))
    return tp, dp, pp


def layout_name(flags: Mapping[str, str]) -> str:
    """The server's layout in words, e.g. "tensor parallel + expert parallel, 4 GPUs"."""
    tp, dp, pp = sizes(flags)
    ep = " + expert parallel" if "--enable-expert-parallel" in flags else ""
    if dp > 1 and tp > 1:
        name = f"data parallel ×{dp} of tensor parallel ×{tp}{ep}"
    elif dp > 1:
        name = f"data parallel ×{dp}{ep}"
    elif tp > 1:
        name = f"tensor parallel{ep}"
    else:
        name = "one GPU"
    if pp > 1:
        name += f", pipeline parallel ×{pp}"
    if tp * dp * pp > 1:
        name += f", {tp * dp * pp} GPUs"
    if "--enable-eplb" in flags:
        name += ", EPLB"
    if "--speculative-config" in flags:
        method = str(json.loads(flags["--speculative-config"]).get("method", "?"))
        name += ", MTP" if method == "mtp" else f", speculative decoding ({method})"
    return name


def differing(flags: Sequence[Mapping[str, str]]) -> list[str]:
    """The settings, other than those the names say, that are not the same in every run."""
    keys = sorted({key for f in flags for key in f} - NAMED - NOT_SETTINGS)
    return [key for key in keys if len({f.get(key, "not set") for f in flags}) > 1]


def note_text(flags: Sequence[Mapping[str, str]]) -> str:
    """The note's sentence on settings that differ: the scheduler's limits in words; any other
    setting (the profiler aside) only as a pointer to the CSV, which lists them all."""
    keys = differing(flags)
    other = [key for key in keys if key not in SCHEDULER and key not in WORDED
             and key != PROFILER]
    sentence = schedule_text(flags) if any(key in SCHEDULER for key in keys) else ""
    if other:
        sentence += " The runs also differ in other settings, listed in the CSV."
    return sentence.strip()


def schedule_text(flags: Sequence[Mapping[str, str]]) -> str:
    """E.g. "Data-parallel servers schedule up to 256 requests and 2,048 tokens per step on
    each GPU; tensor-parallel servers up to 512 and 8,192." In vLLM f31448d every data-parallel
    rank is its own engine process with the one config (v1/engine/utils.py:281-313), and each
    engine builds its own Scheduler (v1/engine/core.py:194-215), which takes both limits from
    that config (v1/core/sched/scheduler.py:148, 156-160); with tp=1 a rank is one GPU."""
    limits: dict[str, set[tuple[str, str]]] = {}
    for f in flags:
        limits.setdefault(server_kind(f), set()).add(
            (f.get("--max-num-seqs", ""), f.get("--max-num-batched-tokens", "")))
    if any(len(pairs) != 1 or "" in next(iter(pairs)) for pairs in limits.values()):
        return "The runs also differ in how many requests and tokens one step may schedule."
    parts: list[str] = []
    for kind, pairs in limits.items():
        seqs, tokens = (int(value) for value in next(iter(pairs)))
        parts.append(f"{kind} servers up to {seqs:,} and {tokens:,}{where(kind)}" if parts else
                     f"{kind.capitalize()} servers schedule up to {seqs:,} requests and "
                     f"{tokens:,} tokens per step{where(kind)}")
    return "; ".join(parts) + "."


def server_kind(flags: Mapping[str, str]) -> str:
    tp, dp, _ = sizes(flags)
    return "data-parallel" if dp > 1 else "tensor-parallel" if tp > 1 else "one-GPU"


def where(kind: str) -> str:
    """Where a data-parallel server's limit applies: on each rank, here one rank per GPU."""
    return " on each GPU" if kind == "data-parallel" else ""


def settings_columns(flags: Mapping[str, str], keys: Sequence[str]) -> dict[str, str]:
    """The differing settings of one run, for its rows of the CSV."""
    return {key: flags.get(key, "not set") for key in keys}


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
    flags = [{**f, **harness_settings(path)} for (path, _), (_, f) in zip(given, argv)]
    keys = differing(flags)
    names = [label or layout_name(f) + worded(f, keys) for (_, label), f in zip(given, flags)]
    if len(set(names)) != len(names):
        sys.exit(f"two runs have one name: {'; '.join(names)}; give DIR=LABEL")
    runs = {name: read_rows(path / SUMMARY) for name, (path, _) in zip(names, given)}
    models = {model for model, _ in argv}
    context = f"model {models.pop()}" if len(models) == 1 else "models differ between the runs"
    note = note_text(flags)
    if out.exists() or out.with_suffix(".csv").exists():
        sys.exit(f"{out} or its .csv exists; not overwritten")
    if column:
        chart, rows = by_level.chart(runs, column, context, note)
    else:
        chart, rows = tradeoff.chart(runs, context, note)
    settings = {name: settings_columns(f, keys) for name, f in zip(names, flags)}
    rows = [{**row, **settings[row["series"]]} for row in rows]
    style.draw_lines(chart, out)
    write_csv(rows, out.with_suffix(".csv"))
    print(f"wrote {out} and {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
