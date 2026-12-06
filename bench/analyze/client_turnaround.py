"""Measure how long each load worker takes between finishing one request and sending the next.

In a closed loop each worker holds one request; while it is between two, the server has one
fewer than C. Per level, over the measured requests (warmup 0) of metrics/requests.csv, per
worker in seq order: turnaround = t_send of a request minus t_end of the worker's previous
one, in milliseconds (both on the client's monotonic clock). Rows: pairs, min_ms,
median_ms, p95_ms (nearest rank: the sorted value at index round(0.95 x (pairs - 1))),
max_ms, pairs_gt_1ms, pairs_gt_10ms.
Per level also the tail of a request: t_end - t_last_content, in milliseconds, over the measured
requests with http_status 200, no error and both times. Rows: tail_requests, tail_median_ms,
tail_p99_ms (nearest rank as above), tail_max_ms, tail_gt_10ms. No verdict.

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


def tails(requests: list[dict[str, str]]) -> dict[str, list[float]]:
    """Per level, t_end - t_last_content of every successful measured request, in ms."""
    found: dict[str, list[float]] = {}
    for r in requests:
        if (r["warmup"] == "0" and r["http_status"] == "200" and not r["error"]
                and r["t_last_content"] and r["t_end"]):
            found.setdefault(r["level"], []).append(
                (float(r["t_end"]) - float(r["t_last_content"])) * 1000)
    return found


def gap_rows(level: str, gaps: list[float]) -> list[list[str]]:
    n = str(len(gaps))
    stats = [("pairs", float(len(gaps))), ("min_ms", min(gaps)),
             ("median_ms", statistics.median(gaps)), ("p95_ms", nearest_rank(gaps, 0.95)),
             ("max_ms", max(gaps)), ("pairs_gt_1ms", float(sum(1 for g in gaps if g > 1))),
             ("pairs_gt_10ms", float(sum(1 for g in gaps if g > 10)))]
    return [[level, stat, fmt(value, 6), n] for stat, value in stats]


def tail_rows(level: str, tail: list[float]) -> list[list[str]]:
    n = str(len(tail))
    stats = [("tail_requests", float(len(tail))), ("tail_median_ms", statistics.median(tail)),
             ("tail_p99_ms", nearest_rank(tail, 0.99)), ("tail_max_ms", max(tail)),
             ("tail_gt_10ms", float(sum(1 for t in tail if t > 10)))]
    return [[level, stat, fmt(value, 6), n] for stat, value in stats]


def main() -> None:
    run_dir, out = arguments("Worker turnaround between requests.", "client_turnaround.csv")
    path = find(run_dir, "metrics/requests.csv")
    if path is None:
        no_data("no metrics/requests.csv")
        return
    requests = read_rows(path)
    gaps, tail = turnarounds(requests), tails(requests)
    rows: list[list[str]] = []
    for level in dict.fromkeys(r["level"] for r in requests):
        if gaps.get(level):
            rows += gap_rows(level, gaps[level])
        if tail.get(level):
            rows += tail_rows(level, tail[level])
    if not rows:
        no_data(f"no measured request with both times in {path.name}")
        return
    write_table(out, ["source: bench/analyze/client_turnaround.py; metrics/requests.csv "
                      "(warmup 0)", "turnaround = t_send of a request - t_end of the same "
                      "worker's previous request, ms; tail = t_end - t_last_content, ms"],
                FIELDS, rows)


if __name__ == "__main__":
    main()
