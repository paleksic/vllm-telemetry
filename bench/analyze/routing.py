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
of concentration and median, min, max of distinct (layer "requests"). No verdict.

Usage: python3 bench/analyze/routing.py --run-dir DIR [--out FILE]
"""

import gzip
import io
import json
import statistics

import numpy as np

from runfiles import arguments, find, fmt, no_data, read_rows, write_table

FIELDS = ("part", "layer", "stat", "value")
PARTS = ("prompt", "gen")


def nearest_rank(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1) + 0.5))]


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
    return rows


def request_rows(part: str, shares: list[float], distinct: list[float]) -> list[list[str]]:
    if not shares:
        return []
    stats = [("pairs", float(len(shares))), ("concentration_median", statistics.median(shares)),
             ("concentration_p10", nearest_rank(shares, 0.10)),
             ("concentration_p90", nearest_rank(shares, 0.90)),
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
            counts = per_layer_counts(rows, experts)
            totals[part] = totals[part] + counts if part in totals else counts
            top = np.sort(counts, axis=1)[:, -k:].sum(axis=1) / (len(rows) * k)
            shares[part] += top.tolist()
            distinct[part] += (counts > 0).sum(axis=1).astype(float).tolist()
    if not totals:
        no_data(f"no measured request with routed experts in {table.name}")
        return
    rows = [["all", "", "requests", str(len(measured))], ["all", "", "num_experts", str(experts)]]
    rows += [[part, "", "positions", str(positions[part])] for part in PARTS]
    for part in PARTS:
        if part in totals:
            rows += layer_rows(part, totals[part], k)
        rows += request_rows(part, shares[part], distinct[part])
    write_table(out, ["source: bench/analyze/routing.py; metrics/routing.csv (warmup 0), "
                      "metrics/routing/*.npy.gz, config/model_config.json",
                      "prompt = rows below prompt_tokens, gen = the rest; position order "
                      "checked in vLLM f31448d, unverified for the pod's f247de72"],
                FIELDS, rows)


if __name__ == "__main__":
    main()
