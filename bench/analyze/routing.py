"""Count how often the router chose each expert, per layer, in a routing run's measured requests.

Reads metrics/routing.csv (warmup 0) and metrics/routing/<request_id>.npy.gz, the array the
server returned per request: logical expert ids, shape (positions, layer visits, k). In vLLM
f31448d (docs/training/rollout_artifacts/routed_experts.md:47-49) row i is position
routed_experts_prompt_start + i of prompt + output tokens, the last sampled token has no row,
and the rows of a dense layer are 0. bench/run/load.py sends no routed_experts_prompt_start
(default 0), so rows below prompt_tokens are part "prompt" and the rest part "gen". The pod
ran f247de72, where this order is unverified. num_experts is text_config.num_experts of
config/model_config.json; whether a layer is dense is not checked here.
Per part and layer, over the choices of all measured requests:
  max_over_mean    the most chosen expert's count / the mean count per expert
  zero_experts     experts never chosen
  top<k>_share     share of the choices that went to the k most chosen experts
and per part, over layers, their median, min and max (layer "median", "min", "max").
Per part, over every (request, layer): concentration = share of the request's choices in
that layer that went to its k most chosen experts (1 would mean the same k experts for every
token), and distinct = experts the request chose there; median, p10, p90 (nearest rank), max
of concentration and median, min, max of distinct (layer "requests").
Per part, the choices that went to the experts of each expert-parallel rank: ep_rank<k>_share
per layer and over all layers (layer "all"), and the largest share of one rank in one layer
(layer "max": value, layer, rank). ep_rank_max_over_mean is the busiest rank's choices over the
mean rank's: per layer, over all layers summed (layer "all"), and the median, min and max of the
per-layer values. The busiest rank of a layer need not be the busiest over all layers.
top_expert is the id of the most chosen expert in a layer. The ranks and the placement are read
from the "Expert placement strategy" line of logs/server.log; only "linear" is mapped (vLLM
f31448d, fused_moe/expert_map_manager.py:66-79: rank k holds a run of consecutive ids).
zero_rows counts (position, layer) rows whose choices are all expert 0, the mark of a dense
layer. This is a reconstruction from the router's choices; how long a GPU waited is not
measured. No verdict.

Usage: python3 bench/analyze/routing.py --run-dir DIR [--out FILE]
"""

import gzip
import io
import json
import re
import statistics
from pathlib import Path

import numpy as np

from runfiles import arguments, find, fmt, no_data, open_text, read_rows, write_table
from summarize import percentile

FIELDS = ("part", "layer", "stat", "value")
PARTS = ("prompt", "gen")
PLACEMENT = re.compile(r"\[EP Rank \d+/(\d+)\].*Expert placement strategy: (\w+)\. "
                       r"Local/global number of experts: \d+/(\d+)")


def ep_ranks(run_dir: Path, experts: int) -> tuple[np.ndarray | None, str]:
    """The expert-parallel rank of every expert id, or None and why not."""
    path = find(run_dir, "logs/server.log")
    match = None
    if path is not None:
        with open_text(path) as handle:
            match = next((m for m in map(PLACEMENT.search, handle) if m), None)
    if match is None:
        return None, "no expert placement line in logs/server.log"
    ranks, strategy, total = int(match[1]), match[2], int(match[3])
    if strategy != "linear" or total != experts:
        return None, f"placement {strategy} of {total} experts is not mapped"
    base, extra = divmod(experts, ranks)
    sizes = [base + (1 if k < extra else 0) for k in range(ranks)]
    return np.repeat(np.arange(ranks), sizes), f"linear, {ranks} ranks"


def rank_rows(part: str, counts: np.ndarray, rank_of: np.ndarray) -> list[list[str]]:
    ranks = int(rank_of.max()) + 1
    per_rank = np.stack([counts[:, rank_of == k].sum(axis=1) for k in range(ranks)], axis=1)
    used = per_rank.sum(axis=1) > 0
    shares = per_rank[used] / per_rank[used].sum(axis=1, keepdims=True)
    layers = np.flatnonzero(used)
    rows = [[part, str(layer), f"ep_rank{k}_share", fmt(float(share[k]), 6)]
            for layer, share in zip(layers.tolist(), shares) for k in range(ranks)]
    total = per_rank.sum(axis=0) / per_rank.sum()
    rows += [[part, "all", f"ep_rank{k}_share", fmt(float(total[k]), 6)] for k in range(ranks)]
    row, rank = divmod(int(shares.argmax()), ranks)
    rows += [[part, "max", "ep_rank_share", fmt(float(shares[row, rank]), 6)],
             [part, "max", "ep_rank_share_layer", str(int(layers[row]))],
             [part, "max", "ep_rank_share_rank", str(rank)]]
    busiest = (shares.max(axis=1) * ranks).tolist()
    rows += [[part, str(layer), "ep_rank_max_over_mean", fmt(value, 6)]
             for layer, value in zip(layers.tolist(), busiest)]
    rows += [[part, "all", "ep_rank_max_over_mean", fmt(float(total.max() * ranks), 6)]]
    rows += [[part, name, "ep_rank_max_over_mean", fmt(f(busiest), 6)] for name, f in
             (("median", statistics.median), ("min", min), ("max", max))]
    return rows


def per_layer_counts(choices: np.ndarray, experts: int) -> np.ndarray:
    """(positions, layers, k) expert ids -> (layers, experts) counts."""
    layers = choices.shape[1]
    offsets = np.arange(layers, dtype=np.int64)[None, :, None] * experts
    flat = (choices.astype(np.int64) + offsets).ravel()
    return np.bincount(flat, minlength=layers * experts).reshape(layers, experts)


def layer_rows(part: str, counts: np.ndarray, k: int) -> list[list[str]]:
    stats: dict[str, list[float]] = {"max_over_mean": [], "zero_experts": [],
                                     f"top{k}_share": []}
    rows: list[list[str]] = []
    for layer, row in enumerate(counts.tolist()):
        total = sum(row)
        if not total:
            continue
        values = {"max_over_mean": max(row) / (total / len(row)),
                  "zero_experts": float(sum(1 for c in row if c == 0)),
                  f"top{k}_share": sum(sorted(row, reverse=True)[:k]) / total}
        for stat, value in values.items():
            stats[stat].append(value)
            rows.append([part, str(layer), stat, fmt(value, 6)])
    for stat, values in stats.items():
        if values:
            rows += [[part, name, stat, fmt(f(values), 6)] for name, f in
                     (("median", statistics.median), ("min", min), ("max", max))]
    rows += [[part, str(layer), "top_expert", str(int(row.argmax()))]
             for layer, row in enumerate(counts) if row.any()]
    return rows


def request_rows(part: str, shares: list[float], distinct: list[float]) -> list[list[str]]:
    if not shares:
        return []
    stats = [("pairs", float(len(shares))), ("concentration_median", statistics.median(shares)),
             ("concentration_p10", percentile(shares, 0.10)),
             ("concentration_p90", percentile(shares, 0.90)),
             ("concentration_max", max(shares)), ("distinct_median", statistics.median(distinct)),
             ("distinct_min", min(distinct)), ("distinct_max", max(distinct))]
    return [[part, "requests", stat, fmt(value, 6)] for stat, value in stats]


def main() -> None:
    run_dir, out = arguments("Expert choice counts per layer.", "routing.csv")
    table, config = find(run_dir, "metrics/routing.csv"), find(run_dir, "config/model_config.json")
    if table is None or config is None:
        no_data("needs metrics/routing.csv and config/model_config.json")
        return
    experts = int(json.loads(config.read_text())["text_config"]["num_experts"])
    measured = [r for r in read_rows(table) if r["warmup"] == "0"]
    totals: dict[str, np.ndarray] = {}
    shares: dict[str, list[float]] = {p: [] for p in PARTS}
    distinct: dict[str, list[float]] = {p: [] for p in PARTS}
    positions = {p: 0 for p in PARTS}
    zero_rows = {p: 0 for p in PARTS}
    k = 0
    for r in measured:
        path = run_dir / "metrics" / "routing" / f"{r['request_id']}.npy.gz"
        choices = np.load(io.BytesIO(gzip.decompress(path.read_bytes())), allow_pickle=False)
        k = int(choices.shape[2])
        prompt = int(r["prompt_tokens"])
        for part, rows in zip(PARTS, (choices[:prompt], choices[prompt:])):
            if not len(rows):
                continue
            positions[part] += len(rows)
            zero_rows[part] += int((rows == 0).all(axis=2).sum())
            counts = per_layer_counts(rows, experts)
            totals[part] = totals[part] + counts if part in totals else counts
            top = np.sort(counts, axis=1)[:, -k:].sum(axis=1) / (len(rows) * k)
            shares[part] += top.tolist()
            distinct[part] += (counts > 0).sum(axis=1).astype(float).tolist()
    if not totals:
        no_data(f"no measured request with routed experts in {table.name}")
        return
    rows = [["all", "", "requests", str(len(measured))], ["all", "", "num_experts", str(experts)]]
    rank_of, placement = ep_ranks(run_dir, experts)
    rows.append(["all", "", "ep_placement", placement])
    rows += [[part, "", "positions", str(positions[part])] for part in PARTS]
    rows += [[part, "", "zero_rows", str(zero_rows[part])] for part in PARTS]
    for part in PARTS:
        if part in totals:
            rows += layer_rows(part, totals[part], k)
            if rank_of is not None:
                rows += rank_rows(part, totals[part], rank_of)
        rows += request_rows(part, shares[part], distinct[part])
    write_table(out, ["source: bench/analyze/routing.py; metrics/routing.csv (warmup 0), "
                      "metrics/routing/*.npy.gz, config/model_config.json, logs/server.log",
                      "prompt = rows below prompt_tokens, gen = the rest; position order "
                      "checked in vLLM f31448d, unverified for the pod's f247de72"],
                FIELDS, rows)


if __name__ == "__main__":
    main()
