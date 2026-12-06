"""Count the engine steps that scheduled few tokens, per level and engine, from /metrics.

vllm:iteration_tokens_total is the histogram of the tokens one engine step scheduled; it is
kept in every server mode, while per-step log lines need --enable-logging-iteration-details
and one API server. Per level and engine, between the first and the last /metrics sample
inside the level's steady window (runfiles.py):
  steps            change of vllm:iteration_tokens_total_count
  steps_le_<edge>  change of the bucket le=<edge>: steps that scheduled at most <edge> tokens,
                   for every edge the server exports
  share_le_128     steps_le_128 / steps; "not applicable under PP" when the server runs with
                   a pipeline-parallel size above 1, where a step carries only the requests
                   whose turn it is
Per engine and in sum, at the last sample of the run (level "run"):
  identity_difference  iteration_tokens_total_sum - (prompt_tokens_total +
                   generation_tokens_total); 0 means every scheduled token is counted once as
                   a prompt or a generated token. With prefix caching or preemptions the two
                   sides need not agree, and the row is only a record.
The server's --max-num-batched-tokens, --max-num-seqs and pipeline-parallel size stand beside
them, from config/server_argv.txt ("not set" if absent).

Usage: python3 bench/analyze/starved_steps.py --run-dir DIR [--out FILE]
"""

import math
from collections.abc import Mapping

from runfiles import (Samples, Series, arguments, change, find, flag, fmt, grouped, inside,
                      last_at, no_data, read_long, server_argv, steady_windows, write_table)

HIST = "vllm:iteration_tokens_total"
PROMPT, GENERATION = "vllm:prompt_tokens_total", "vllm:generation_tokens_total"
NOT_UNDER_PP = "not applicable under PP"
FIELDS = ("level", "engine", "stat", "value")


def edge_name(le: str) -> str:
    return le if le == "+Inf" else fmt(float(le))


def edge_order(le: str) -> float:
    return math.inf if le == "+Inf" else float(le)


def level_rows(level: str, window: tuple[float, float], counts: Mapping[str, Samples],
               buckets: Mapping[str, Mapping[str, Samples]], pp: int) -> list[list[str]]:
    """The rows of one level: per engine, the steps between the first and last sample in
    the window."""
    rows: list[list[str]] = []
    for engine, samples in sorted(counts.items()):
        polls = [t for t, _ in inside(samples, *window)]
        if len(polls) < 2:
            rows.append([level, engine, "samples_in_window", str(len(polls))])
            continue
        t0, t1 = polls[0], polls[-1]
        steps = change(samples, t0, t1)
        rows += [[level, engine, "first_sample_unix", f"{t0:.3f}"],
                 [level, engine, "last_sample_unix", f"{t1:.3f}"],
                 [level, engine, "steps", fmt(steps)]]
        engine_buckets = buckets.get(engine, {})
        for le in sorted(engine_buckets, key=edge_order):
            value = change(engine_buckets[le], t0, t1)
            rows.append([level, engine, f"steps_le_{edge_name(le)}", fmt(value)])
        le_128 = change(engine_buckets["128.0"], t0, t1) if "128.0" in engine_buckets else None
        share = fmt(le_128 / steps) if le_128 is not None and steps else ""
        rows.append([level, engine, "share_le_128", NOT_UNDER_PP if pp > 1 else share])
    return rows


def identity_rows(series: Series) -> list[list[str]]:
    """Per engine and in sum: the identity at each series' last sample."""
    def last(metric: str) -> dict[str, float]:
        found: dict[str, float] = {}
        for (engine,), samples in grouped(series, metric, ("engine",)).items():
            value = last_at(samples, math.inf)
            if value is not None:
                found[engine] = value
        return found

    scheduled, prompt, generated = last(HIST + "_sum"), last(PROMPT), last(GENERATION)
    rows: list[list[str]] = []
    for engine in sorted(scheduled.keys() & prompt.keys() & generated.keys()):
        rows.append(["run", engine, "identity_difference",
                     fmt(scheduled[engine] - prompt[engine] - generated[engine])])
    if rows:
        total = sum(scheduled.values()) - sum(prompt.values()) - sum(generated.values())
        rows.append(["run", "sum", "identity_difference", fmt(total)])
    return rows


def server_rows(argv: list[str]) -> tuple[list[list[str]], int]:
    pp = flag(argv, "--pipeline-parallel-size", "-pp") or "1"
    rows = [["run", "", "max_num_batched_tokens", flag(argv, "--max-num-batched-tokens") or
             "not set"],
            ["run", "", "max_num_seqs", flag(argv, "--max-num-seqs") or "not set"],
            ["run", "", "pipeline_parallel_size", pp]]
    return rows, int(pp)


def main() -> None:
    run_dir, out = arguments("Engine steps with few scheduled tokens.", "starved_steps.csv")
    path = find(run_dir, "metrics/metrics.csv")
    if path is None:
        no_data("no metrics/metrics.csv")
        return
    series = read_long(path, lambda m: m.startswith(HIST) or m in (PROMPT, GENERATION))
    counts = {e: s for (e,), s in grouped(series, HIST + "_count", ("engine",)).items()}
    if not counts:
        no_data(f"no {HIST}_count in {path.name}")
        return
    buckets: dict[str, dict[str, Samples]] = {}
    for (engine, le), samples in grouped(series, HIST + "_bucket", ("engine", "le")).items():
        buckets.setdefault(engine, {})[le] = samples
    rows, pp = server_rows(server_argv(run_dir))
    for level, window in steady_windows(run_dir).items():
        rows += level_rows(level, window, counts, buckets, pp)
    rows += identity_rows(series)
    write_table(out, [f"source: bench/analyze/starved_steps.py; {path.name}, "
                      "metrics/requests.csv (steady window), config/server_argv.txt",
                      f"steps and steps_le_<edge>: change of {HIST}_count and _bucket between "
                      "the first and last /metrics sample in the level's steady window"],
                FIELDS, rows)


if __name__ == "__main__":
    main()
