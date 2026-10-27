"""Say whether one run's numbers are valid: five checks, VALID or INVALID plus the reasons.

1. every request in calibration.csv and requests.csv has http_status 200 and no error;
2. every measured request (warmup 0) has finish_reason length and completion_tokens equal
   to the max_tokens the client asked for;
3. prompt_tokens is the same for every request and equals the target the client asked for;
4. per level, the client kept C requests in flight: the time-weighted mean over the steady
   window is at least (1 - --max-client-shortfall) x C (the mean is reported either way);
5. metrics.csv covers the run: first sample before the first phase, last after the last.

What the client asked for is read from the requests.csv header ('# request: max_tokens=...',
'# target_prompt_tokens: ...'). Exit code 0 for VALID, 1 for INVALID.

Usage: python3 bench/analyze/validate.py --requests R --calibration C --phases P
           --metrics M --out O [--max-client-shortfall 0.01]
"""

import argparse
import csv
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

Row = Mapping[str, str]

MIN_WINDOW_S = 10.0


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


def read_header(path: Path) -> dict[str, str]:
    """The leading '# key: value' lines of requests.csv."""
    header: dict[str, str] = {}
    with path.open() as handle:
        for line in handle:
            if not line.startswith("# "):
                break
            key, _, value = line[2:].rstrip("\n").partition(": ")
            header[key] = value
    return header


def check_http(name: str, rows: Sequence[Row]) -> list[str]:
    bad = [r for r in rows if r["http_status"] != "200" or r["error"]]
    if not bad:
        return []
    first = bad[0]
    return [f"FAIL: {name}: {len(bad)} of {len(rows)} requests without http_status 200 and "
            f"empty error, first {first['request_id']} status {first['http_status']} "
            f"error '{first['error']}'"]


def check_finish(rows: Sequence[Row], max_tokens: int) -> list[str]:
    measured = [r for r in rows if r["warmup"] == "0"]
    bad = [r for r in measured
           if r["finish_reason"] != "length" or r["completion_tokens"] != str(max_tokens)]
    if not bad:
        return []
    first = bad[0]
    return [f"FAIL: {len(bad)} of {len(measured)} measured requests do not end by length at "
            f"max_tokens={max_tokens}, first {first['request_id']} finish_reason "
            f"{first['finish_reason']} completion_tokens {first['completion_tokens']}"]


def check_prompt(rows: Sequence[Row], target: int) -> list[str]:
    seen = sorted({r["prompt_tokens"] for r in rows})
    if seen == [str(target)]:
        return []
    return [f"FAIL: prompt_tokens is {', '.join(seen)} in requests.csv, target {target}"]


def mean_in_flight(rows: Sequence[Row]) -> float | None:
    """Time-weighted requests in flight over the steady window of one level; None if empty.

    The window runs from the end of the first round (the latest end among every worker's
    first request) to the last send; if shorter than MIN_WINDOW_S, from the first send.
    """
    sent = [(float(r["t_send"]), float(r["t_end"]), r["worker"]) for r in rows
            if r["t_send"] and r["t_end"]]
    last_send = max(t_send for t_send, _, _ in sent)
    first_round: dict[str, float] = {}
    for _, t_end, worker in sorted(sent):
        first_round.setdefault(worker, t_end)
    start = max(first_round.values())
    if last_send - start < MIN_WINDOW_S:
        start = min(t_send for t_send, _, _ in sent)
    if last_send <= start:
        return None
    inside = sum(max(0.0, min(t_end, last_send) - max(t_send, start)) for t_send, t_end, _ in sent)
    return inside / (last_send - start)


def check_client_load(requests: Sequence[Row],
                      max_shortfall: float) -> tuple[list[str], list[str]]:
    """FAIL lines and NOTE lines, one NOTE per level."""
    fails: list[str] = []
    notes: list[str] = []
    for level in dict.fromkeys(r["level"] for r in requests):
        mean = mean_in_flight([r for r in requests if r["level"] == level])
        if mean is None:
            continue
        shortfall = 1 - mean / int(level)
        text = f"C={level}: client held {mean:.2f} requests in flight, shortfall {shortfall:.4f}"
        notes.append(f"NOTE: {text}")
        if shortfall > max_shortfall:
            fails.append(f"FAIL: {text}, above {max_shortfall}")
    return fails, notes


def check_metrics_cover(metrics: Path, phases: Sequence[Row]) -> list[str]:
    with metrics.open(newline="") as handle:
        stamps = [float(row["wall_ts"]) for row in csv.DictReader(handle)
                  if not row["metric"].startswith("sampler.")]  # the sampler's own rows
    first_phase = min(float(p["wall_start_unix"]) for p in phases)
    last_phase = max(float(p["wall_end_unix"]) for p in phases)
    fails: list[str] = []
    if not stamps or min(stamps) >= first_phase:
        fails.append("FAIL: first metrics sample is not before the start of the first phase")
    if not stamps or max(stamps) <= last_phase:
        fails.append("FAIL: last metrics sample is not after the end of the last phase")
    return fails


def main() -> None:
    parser = argparse.ArgumentParser(description="Are one run's numbers valid?")
    for name in ("requests", "calibration", "phases", "metrics", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--max-client-shortfall", type=float, default=0.01)
    args = parser.parse_args()

    header = read_header(args.requests)
    found = re.search(r"max_tokens=(\d+)", header.get("request", ""))
    if not found:
        sys.exit("requests.csv header has no '# request: max_tokens=...' line")
    requests = read_rows(args.requests)
    calibration = read_rows(args.calibration)
    phases = read_rows(args.phases)

    fails = check_http("calibration.csv", calibration) + check_http("requests.csv", requests)
    fails += check_finish(requests, int(found.group(1)))
    fails += check_prompt(requests, int(header["target_prompt_tokens"]))
    load_fails, notes = check_client_load(requests, args.max_client_shortfall)
    fails += load_fails + check_metrics_cover(args.metrics, phases)

    lines = ["INVALID" if fails else "VALID", *fails, *notes]
    text = "\n".join(lines) + "\n"
    with args.out.open("x") as handle:
        handle.write(text)
    sys.stdout.write(text)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
