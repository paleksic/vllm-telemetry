"""Measure how long each load worker takes between finishing one request and sending the next.

In a closed loop each worker holds one request; while it is between two, the server has one
fewer than C. Per level, over the measured requests (warmup 0) of metrics/requests.csv, per
worker in seq order: turnaround = t_send of a request minus t_end of the worker's previous
one, in milliseconds (both on the client's monotonic clock). Rows: pairs, min_ms,
median_ms, p95_ms (nearest rank: the sorted value at index round(0.95 x (pairs - 1))),
max_ms, pairs_gt_1ms, pairs_gt_10ms. No verdict.

Usage: python3 bench/analyze/client_turnaround.py --run-dir DIR [--out FILE]
"""

import statistics

from runfiles import arguments, find, fmt, no_data, read_rows, write_table

FIELDS = ("level", "stat", "value", "n")


def nearest_rank(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1) + 0.5))]


def turnarounds(requests: list[dict[str, str]]) -> dict[str, list[float]]:
    """Per level, the turnaround of every pair of consecutive requests of a worker, in ms."""
    by_worker: dict[tuple[str, str], list[dict[str, str]]] = {}
    for r in requests:
        if r["warmup"] == "0" and r["t_send"]:
            by_worker.setdefault((r["level"], r["worker"]), []).append(r)
    found: dict[str, list[float]] = {}
    for (level, _), chain in by_worker.items():
        chain.sort(key=lambda r: int(r["seq"]))
        gaps = found.setdefault(level, [])
        gaps += [(float(b["t_send"]) - float(a["t_end"])) * 1000
                 for a, b in zip(chain, chain[1:]) if a["t_end"]]
    return found


def main() -> None:
    run_dir, out = arguments("Worker turnaround between requests.", "client_turnaround.csv")
    path = find(run_dir, "metrics/requests.csv")
    if path is None:
        no_data("no metrics/requests.csv")
        return
    rows: list[list[str]] = []
    for level, gaps in turnarounds(read_rows(path)).items():
        if not gaps:
            continue
        n = str(len(gaps))
        stats = [("pairs", float(len(gaps))), ("min_ms", min(gaps)),
                 ("median_ms", statistics.median(gaps)), ("p95_ms", nearest_rank(gaps, 0.95)),
                 ("max_ms", max(gaps)), ("pairs_gt_1ms", float(sum(1 for g in gaps if g > 1))),
                 ("pairs_gt_10ms", float(sum(1 for g in gaps if g > 10)))]
        rows += [[level, stat, fmt(value, 6), n] for stat, value in stats]
    if not rows:
        no_data(f"no worker made two measured requests in {path.name}")
        return
    write_table(out, ["source: bench/analyze/client_turnaround.py; metrics/requests.csv "
                      "(warmup 0)", "turnaround = t_send of a request - t_end of the same "
                      "worker's previous request, ms"], FIELDS, rows)


if __name__ == "__main__":
    main()
