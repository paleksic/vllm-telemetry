"""Draw one chart of a kind over the summaries of the given runs: an SVG and its CSV.

Kinds, each from one CSV of the runs' summary/:
  by-level     one quantity of summary.csv against the number of clients (--column)
  level-bars   the same as horizontal bars, a group per level every run has (--column)
  tradeoff     output (agg_tok_s) against time per output token (tpot_p50_ms) of summary.csv
  nvlink       NVLink kB per token against the number of clients, nvlink_bytes_per_token.csv
               (--gpu 0, 1, ... or all; --direction tx, rx or both, the default)
  step-tokens  each profiled step's time against the most tokens on one rank,
               profiler_pairs.csv, with max_cudagraph_capture_size of server_config.csv
  step-ranks   one profiled step on every rank, profiler_steps.csv (--pair; one run)
  step-timeline  one profiled step over time on every GPU, profiler_timeline.csv and the
               GPUs' tokens and time with no kernel from profiler_steps.csv (--pair; one run)
  step-gap     the typical late gap of one profiled step on the GPU with the most,
               profiler_steps.csv (--pair; one run)
  kv-phase     KV pages per running request and preemptions per tenth of one load phase,
               server_phases.csv (--level); with --over time, KV cache usage and preemptions
               since the first send over time, first_wave.csv
  first-wave   one level's first wave over time: first requests with a first token and the
               requests waiting on the server, first_wave.csv (--level; one run)
  ep-share     share of expert selections per GPU (expert-parallel rank) and layer, routing.csv
               (--part prompt or gen); a panel per run, named by its prompt set or LABEL
--title replaces the kind's title, e.g. with what the chart shows.
A run is DIR or DIR=LABEL. Without a label its legend name is said in words from the run's
config/server_argv.txt (tensor, data and expert parallel, GPUs, EPLB, speculative decoding),
plus, when they differ between the runs, the routing simulation of config/server_env.txt and
the prompt set and token lengths of [load] in config/<name>.toml. A run's line has its
layout's colour, style.LAYOUT_COLOURS, whatever the order of --runs: data parallel above 1 is
data parallel, any other server tensor parallel, each with or without expert parallel; a
second run of a layout in one chart has style.REPEAT_COLOUR. The chart reads only summary/
and config/ of each run. It writes --out and, beside it, the same name with .csv: the values
drawn as summary.csv writes them, under "# " lines with the notes on method (what a point
is, the denominator, how the runs' scheduler limits differ) that the image leaves out; every
setting that differs (flag, the environment the harness set, [load] key), the profiler
included, is a column. Neither file is ever overwritten. A line chart that keeps its legend
says why.

Usage: python3 bench/plots/make_charts.py --kind KIND --runs DIR[=LABEL] ... --out FILE.svg
       [--title TEXT] [--column NAME | --gpu GPU [--direction tx|rx|both] | --pair N | --level C |
        --part PART] [--over tenth|time]
"""

import argparse
import csv
import json
import math
import sys
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import by_level
import ep_share
import first_wave
import kv_phase
import nvlink
import step_ranks
import step_timeline
import step_tokens
import style
import tradeoff

FILES = {"by-level": "summary.csv", "level-bars": "summary.csv", "tradeoff": "summary.csv",
         "nvlink": "nvlink_bytes_per_token.csv", "step-tokens": "profiler_pairs.csv",
         "step-ranks": "profiler_steps.csv", "step-timeline": "profiler_timeline.csv",
         "step-gap": "profiler_steps.csv",
         "kv-phase": "server_phases.csv", "first-wave": "first_wave.csv",
         "ep-share": "routing.csv"}
OPTIONS = {"by-level": "column", "level-bars": "column", "nvlink": "gpu", "step-ranks": "pair",
           "step-timeline": "pair", "step-gap": "pair", "kv-phase": "level", "first-wave": "level",
           "ep-share": "part"}  # the option each kind needs; no other
TIME_FILE = "first_wave.csv"  # kv-phase --over time
STEPS = "summary/profiler_steps.csv"  # step-timeline's tokens and time with no kernel
CONFIG = "summary/server_config.csv"
ARGV, ENV = "config/server_argv.txt", "config/server_env.txt"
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
    parser.add_argument("--kind", required=True, choices=sorted(FILES))
    parser.add_argument("--runs", required=True, nargs="+", metavar="DIR[=LABEL]")
    parser.add_argument("--out", required=True, type=Path, help="the SVG file to write")
    parser.add_argument("--title", help="the chart's title instead of the kind's")
    parser.add_argument("--column", choices=sorted(by_level.WORDS),
                        help="by-level, level-bars: the summary.csv column to draw")
    parser.add_argument("--gpu", help="nvlink: a GPU index or all")
    parser.add_argument("--direction", choices=sorted(nvlink.DIRECTIONS),
                        help="nvlink: tx (sent), rx (received) or both; default both")
    parser.add_argument("--pair", help="step-ranks, step-timeline, step-gap: the pair")
    parser.add_argument("--level", help="kv-phase, first-wave: the level of the load phase")
    parser.add_argument("--part", choices=sorted(ep_share.PARTS), help="ep-share: the part")
    parser.add_argument("--over", choices=("tenth", "time"),
                        help="kv-phase: per tenth of the load phase (default) or over time")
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


def colour_layout(flags: Mapping[str, str]) -> str:
    """The key of style.LAYOUT_COLOURS for the server, e.g. "data parallel + expert parallel"."""
    ep = " + expert parallel" if "--enable-expert-parallel" in flags else ""
    return ("data parallel" if sizes(flags)[1] > 1 else "tensor parallel") + ep


def differing(flags: Sequence[Mapping[str, str]]) -> list[str]:
    """The settings, other than those the names say, that are not the same in every run."""
    keys = sorted({key for f in flags for key in f} - NAMED - NOT_SETTINGS)
    return [key for key in keys if len({f.get(key, "not set") for f in flags}) > 1]


def note_text(flags: Sequence[Mapping[str, str]]) -> str:
    """The CSV's sentence on settings that differ: the scheduler's limits in words; any other
    setting (the profiler aside) only as a pointer to the CSV, which lists them all."""
    keys = differing(flags)
    other = [key for key in keys if key not in SCHEDULER and key not in WORDED
             and key != PROFILER]
    sentence = schedule_text(flags) if any(key in SCHEDULER for key in keys) else ""
    if other:
        sentence += " The runs also differ in other settings, each a column of this file."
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


def write_csv(rows: Sequence[Mapping[str, str]], notes: Sequence[str], path: Path) -> None:
    """The notes as "# " lines, then the rows."""
    with path.open("x", newline="") as handle:
        handle.writelines(f"# {note}\n" for note in notes)
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def capture_size(run_dir: Path) -> str:
    """max_cudagraph_capture_size as server_config.csv writes it; "" without one."""
    rows = read_rows(run_dir / CONFIG)
    return next((r["value"] for r in rows if r["quantity"] == "max_cudagraph_capture_size"), "")


def colours(names: Sequence[str], flags: Sequence[Mapping[str, str]]) -> dict[str, int]:
    """Each run's line colour by its layout, for the kinds that draw a line per run."""
    try:
        found = style.layout_colours([colour_layout(f) for f in flags])
    except ValueError as error:
        sys.exit(str(error))
    return dict(zip(names, found, strict=True))


def draw(kind: str, args: argparse.Namespace, given: Sequence[tuple[Path, str]],
         runs: Mapping[str, Sequence[Mapping[str, str]]], flags: Sequence[Mapping[str, str]],
         context: str) -> tuple[style.Chart, list[dict[str, str]]]:
    """The chart of the kind and its CSV rows."""
    names = list(runs)
    match kind:
        case "by-level":
            return by_level.chart(runs, colours(names, flags), args.column, context)
        case "level-bars":
            return by_level.bar_chart(runs, colours(names, flags), args.column, context)
        case "tradeoff":
            return tradeoff.chart(runs, colours(names, flags), context)
        case "nvlink":
            data_parallel = any(sizes(f)[1] > 1 for f in flags)
            return nvlink.chart(runs, colours(names, flags), args.gpu, args.direction or "both",
                                data_parallel, context)
        case "step-tokens":
            limits = {name: capture_size(path) for name, (path, _) in zip(names, given)}
            gpus = {name: math.prod(sizes(f)) for name, f in zip(names, flags)}
            return step_tokens.chart(runs, colours(names, flags), limits, gpus, context)
        case "step-ranks":
            if len(runs) != 1:
                sys.exit("step-ranks draws one run")
            chart, rows = step_ranks.chart(runs[names[0]], names[0], args.pair, sizes(flags[0]),
                                           context)
            return chart, [{"series": names[0], **row} for row in rows]
        case "step-timeline" | "step-gap":
            if len(runs) != 1:
                sys.exit(f"{kind} draws one run")
            chart, rows = (step_timeline.chart(runs[names[0]], read_rows(given[0][0] / STEPS),
                                               args.pair, context) if kind == "step-timeline"
                           else step_timeline.gap_chart(runs[names[0]], args.pair, context))
            return chart, [{"series": names[0], **row} for row in rows]
        case "kv-phase" if args.over == "time":
            return kv_phase.time_chart(runs, colours(names, flags), args.level, context)
        case "kv-phase":
            return kv_phase.chart(runs, colours(names, flags), args.level, context)
        case "first-wave":
            if len(runs) != 1:
                sys.exit("first-wave draws one run")
            return first_wave.chart(runs[names[0]], names[0], args.level,
                                    colours(names, flags)[names[0]], context)
        case _:
            panels = {name: label or f.get(PROMPTS, name)
                      for name, (_, label), f in zip(names, given, flags)}
            return ep_share.chart(runs, panels, args.part, context)


def main() -> None:
    args = parse()
    kind: str = args.kind
    out: Path = args.out
    for option in set(OPTIONS.values()):
        if (OPTIONS.get(kind) == option) != (getattr(args, option) is not None):
            sys.exit(f"--{option} is required for {kind}" if OPTIONS.get(kind) == option
                     else f"--{option} is not an option of {kind}")
    if args.direction is not None and kind != "nvlink":
        sys.exit(f"--direction is not an option of {kind}")
    if args.over is not None and kind != "kv-phase":
        sys.exit(f"--over is not an option of {kind}")
    given = [(Path(path), label) for path, _, label in (a.partition("=") for a in args.runs)]
    argv = [server_argv(path) for path, _ in given]
    flags = [{**f, **harness_settings(path)} for (path, _), (_, f) in zip(given, argv)]
    keys = differing(flags)
    names = [label or layout_name(f) + worded(f, keys) for (_, label), f in zip(given, flags)]
    if len(set(names)) != len(names):
        sys.exit(f"two runs have one name: {'; '.join(names)}; give DIR=LABEL")
    file = TIME_FILE if args.over == "time" else FILES[kind]
    runs = {name: read_rows(path / "summary" / file)
            for name, (path, _) in zip(names, given)}
    models = {model for model, _ in argv}
    context = f"model {models.pop()}" if len(models) == 1 else "models differ between the runs"
    if out.exists() or out.with_suffix(".csv").exists():
        sys.exit(f"{out} or its .csv exists; not overwritten")
    chart, rows = draw(kind, args, given, runs, flags, context)
    if args.title:
        chart = replace(chart, title=args.title)
    settings = {name: settings_columns(f, keys) for name, f in zip(names, flags)}
    rows = [{**row, **settings[row["series"]]} for row in rows]
    kept = style.draw(chart, out)
    notes = [*chart.method, *(sentence for sentence in (note_text(flags),) if sentence)]
    write_csv(rows, notes, out.with_suffix(".csv"))
    print(f"wrote {out} and {out.with_suffix('.csv')}")
    if kept:
        print(f"kept the legend: {kept}")


if __name__ == "__main__":
    main()
