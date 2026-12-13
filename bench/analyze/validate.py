"""Say whether one run's numbers are valid: eleven checks, VALID or INVALID plus the reasons.

1. every request in calibration.csv and requests.csv has http_status 200 and no error;
2. every measured request (warmup 0) has finish_reason length and completion_tokens equal
   to the max_tokens the client asked for; when the client asked with ignore_eos=false, a
   request may instead have finish_reason stop and from 1 to max_tokens completion_tokens;
3. prompt_tokens is the same for every request and equals the target the client asked for;
   when the header has prompt_tokens_max (whole questions in a band), every prompt_tokens
   is instead from the target to prompt_tokens_max;
4. per level, the client kept C requests in flight: the time-weighted mean over the steady
   window (from the first send with seq >= C, the same sent-after-the-first-round rule as
   summarize.py's steady set, to the last send) is at least (1 - --max-client-shortfall) x C
   (the mean is reported either way);
5. metrics.csv covers the run: first sample before the first phase, last after the last;
6. every successful measured request has t_first_content and t_last_content, two different
   ones when it has more than one token, and no reasoning chunk: thinking is off, so one
   means the chat template did not obey;
7. every load phase holds at least two /metrics samples and every level's idle phase one;
8. every metric summarize.py uses is a finite number in every sample;
9. every level has at least max(MIN_STEADY, C) requests in summarize.py's steady set, and as
   many in its sent set;
10. no level of summary.csv has an empty agg_tok_s, kv_cache_usage_perc_peak,
    num_requests_running_peak, num_requests_waiting_peak or num_preemptions_delta, nor an
    empty tpot_p50_ms or tpot_p50_ms_sent when max_tokens is above 1;
11. no sampler tick failed inside a load phase of metrics.csv, where the peaks are taken.

What the client asked for is read from the requests.csv header ('# request: max_tokens=...
ignore_eos=...', '# target_prompt_tokens: ...', and '# prompt_tokens_max: ...' when present).
The files are
read from metrics/ and config/ of a run directory, or from its top for an old flat run, plain
or gzip-compressed as <name>.gz. Exit code 0 for VALID, 1 for INVALID.

Usage: python3 bench/analyze/validate.py --run-dir DIR --summary S --out O
           [--max-client-shortfall 0.01]
"""

import argparse
import bisect
import csv
import math
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from summarize import (GAUGES, GENERATED, MIN_STEADY, PREEMPTIONS, open_text, read_rows,
                       run_file, sent_requests, steady_requests)

Row = Mapping[str, str]

MIN_WINDOW_S = 10.0
SUMMARIZED = (*GAUGES, PREEMPTIONS, GENERATED)
REQUIRED_IN_SUMMARY = ("agg_tok_s", "kv_cache_usage_perc_peak", "num_requests_running_peak",
                       "num_requests_waiting_peak", "num_preemptions_delta")


def read_header(path: Path) -> dict[str, str]:
    """The leading '# key: value' lines of requests.csv."""
    header: dict[str, str] = {}
    with open_text(path) as handle:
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


def stopped_early(row: Row, max_tokens: int) -> bool:
    """The model ended the answer itself, within max_tokens."""
    tokens = row["completion_tokens"]
    return row["finish_reason"] == "stop" and tokens.isdigit() and 0 < int(tokens) <= max_tokens


def check_finish(rows: Sequence[Row], max_tokens: int, may_stop: bool) -> list[str]:
    measured = [r for r in rows if r["warmup"] == "0"]
    bad = [r for r in measured
           if (r["finish_reason"] != "length" or r["completion_tokens"] != str(max_tokens))
           and not (may_stop and stopped_early(r, max_tokens))]
    if not bad:
        return []
    first = bad[0]
    return [f"FAIL: {len(bad)} of {len(measured)} measured requests do not end by length at "
            f"max_tokens={max_tokens}{' or by stop within it' if may_stop else ''}, "
            f"first {first['request_id']} finish_reason "
            f"{first['finish_reason']} completion_tokens {first['completion_tokens']}"]


def succeeded(rows: Sequence[Row]) -> list[Row]:
    """The measured requests with http_status 200 and no error."""
    return [r for r in rows
            if r["warmup"] == "0" and r["http_status"] == "200" and not r["error"]]


def check_content(rows: Sequence[Row]) -> list[str]:
    measured = succeeded(rows)
    bad = [r for r in measured if not r["t_first_content"] or not r["t_last_content"]
           or int(r["reasoning_chunks"] or 0) > 0]
    if not bad:
        return []
    first = bad[0]
    return [f"FAIL: {len(bad)} of {len(measured)} successful measured requests lack content "
            f"times or have reasoning chunks, first {first['request_id']} t_first_content "
            f"'{first['t_first_content']}' t_last_content '{first['t_last_content']}' "
            f"reasoning_chunks {first['reasoning_chunks']}"]


def check_content_spread(rows: Sequence[Row]) -> list[str]:
    measured = succeeded(rows)
    bad = [r for r in measured
           if int(r["completion_tokens"] or 0) > 1 and r["t_first_content"]
           and r["t_first_content"] == r["t_last_content"]]
    if not bad:
        return []
    first = bad[0]
    return [f"FAIL: {len(bad)} of {len(measured)} successful measured requests have more than "
            f"one token but one content time, first {first['request_id']} completion_tokens "
            f"{first['completion_tokens']}"]


def check_prompt(rows: Sequence[Row], target: int) -> list[str]:
    seen = sorted({r["prompt_tokens"] for r in rows})
    if seen == [str(target)]:
        return []
    return [f"FAIL: prompt_tokens is {', '.join(seen)} in requests.csv, target {target}"]


def check_prompt_band(rows: Sequence[Row], least: int, most: int) -> list[str]:
    outside = [r for r in rows if not (r["prompt_tokens"].isdigit()
                                       and least <= int(r["prompt_tokens"]) <= most)]
    if not outside:
        return []
    return [f"FAIL: {len(outside)} requests have prompt_tokens outside {least}-{most}, first "
            f"{outside[0]['request_id']} with {outside[0]['prompt_tokens'] or 'none'}"]


def expected_per_level(header: dict[str, str]) -> dict[str, tuple[int, int]] | None:
    """level -> (warm-up, measured) rows the client planned, from the requests.csv header."""
    try:
        levels = header["levels"].split(",")
        warmup = int(header["warmup_per_level"].split()[0])
        per_client = header.get("measured_per_client", "").strip()
        per_level = header.get("measured_per_level", "").strip()
    except (KeyError, ValueError, IndexError):
        return None
    if per_client:
        return {level: (warmup, int(level) * int(per_client)) for level in levels}
    if per_level:
        return {level: (warmup, int(per_level)) for level in levels}
    return None


def check_counts(rows: Sequence[Row], header: dict[str, str]) -> list[str]:
    """Every planned request is in requests.csv, once."""
    expected = expected_per_level(header)
    if expected is None:
        return ["FAIL: requests.csv header does not say how many requests each level plans"]
    fails: list[str] = []
    for level, (warmup, measured) in expected.items():
        found = [row["warmup"] for row in rows if row["level"] == level]
        got = (found.count("1"), found.count("0"))
        if got != (warmup, measured):
            fails.append(f"FAIL: C={level}: {got[0]} warm-up and {got[1]} measured requests, "
                         f"planned {warmup} and {measured}")
    ids = [row["request_id"] for row in rows]
    if len(set(ids)) != len(ids):
        fails.append(f"FAIL: requests.csv has {len(ids) - len(set(ids))} repeated request_id")
    return fails


def mean_in_flight(rows: Sequence[Row], level: int) -> float | None:
    """Time-weighted requests in flight over the steady window of one level; None if empty.

    The window runs from the first send after the first round (seq >= C, as in summarize.py's
    steady set) to the last send; if shorter than MIN_WINDOW_S, or if no request comes after the
    first round, from the first send.
    """
    sent = [(float(r["t_send"]), float(r["t_end"]), int(r["seq"])) for r in rows
            if r["t_send"] and r["t_end"]]
    last_send = max(t_send for t_send, _, _ in sent)
    first_send = min(t_send for t_send, _, _ in sent)
    start = min((t_send for t_send, _, seq in sent if seq >= level), default=first_send)
    if last_send - start < MIN_WINDOW_S:
        start = first_send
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
        mean = mean_in_flight([r for r in requests if r["level"] == level], int(level))
        if mean is None:
            continue
        shortfall = 1 - mean / int(level)
        text = f"C={level}: client held {mean:.2f} requests in flight, shortfall {shortfall:.4f}"
        notes.append(f"NOTE: {text}")
        if shortfall > max_shortfall:
            fails.append(f"FAIL: {text}, above {max_shortfall}")
    return fails, notes


def is_finite(value: str) -> bool:
    try:
        return math.isfinite(float(value))
    except ValueError:
        return False


def read_metrics(path: Path) -> tuple[list[float], list[str], list[tuple[float, str]]]:
    """The sorted times of the /metrics polls (not the sampler's own sampler.* rows), each
    sample of a metric summarize.py uses whose value is not a finite number, and the
    sampler.tick_failed rows as (time, error)."""
    polls: set[float] = set()
    not_finite: list[str] = []
    failed_ticks: list[tuple[float, str]] = []
    with open_text(path) as handle:
        for row in csv.DictReader(line for line in handle if not line.startswith("#")):
            if row["metric"] == "sampler.tick_failed":
                failed_ticks.append((float(row["wall_ts"]), row["value"]))
            if row["metric"].startswith("sampler."):
                continue
            polls.add(float(row["wall_ts"]))
            if row["metric"] in SUMMARIZED and not is_finite(row["value"]):
                not_finite.append(f"{row['wall_ts']} {row['metric']}{{{row['labels']}}} "
                                  f"{row['value']}")
    return sorted(polls), not_finite, failed_ticks


def check_metrics_cover(polls: Sequence[float], phases: Sequence[Row]) -> list[str]:
    first_phase = min(float(p["wall_start_unix"]) for p in phases)
    last_phase = max(float(p["wall_end_unix"]) for p in phases)
    fails: list[str] = []
    if not polls or polls[0] >= first_phase:
        fails.append("FAIL: first metrics sample is not before the start of the first phase")
    if not polls or polls[-1] <= last_phase:
        fails.append("FAIL: last metrics sample is not after the end of the last phase")
    return fails


def polls_in(polls: Sequence[float], phase: Row) -> int:
    return (bisect.bisect_right(polls, float(phase["wall_end_unix"]))
            - bisect.bisect_left(polls, float(phase["wall_start_unix"])))


def check_phase_samples(polls: Sequence[float], phases: Sequence[Row]) -> list[str]:
    fails: list[str] = []
    for load in (p for p in phases if p["phase"] == "load"):
        level = load["level"]
        idle = next((p for p in phases if p["phase"] == "idle" and p["level"] == level), None)
        inside = polls_in(polls, load)
        if inside < 2:
            fails.append(f"FAIL: C={level}: {inside} /metrics samples in the load phase, "
                         "fewer than 2")
        if idle is None or polls_in(polls, idle) == 0:
            fails.append(f"FAIL: C={level}: no /metrics sample in the idle phase")
    return fails


def check_finite(not_finite: Sequence[str]) -> list[str]:
    if not not_finite:
        return []
    return [f"FAIL: {len(not_finite)} samples of metrics summarize.py uses are not finite "
            f"numbers, first {not_finite[0]}"]


def check_steady(requests: Sequence[Row]) -> list[str]:
    """Every level needs MIN_STEADY, and at least C, requests in the steady set and in the
    sent set: with a small --per-client only the fastest few of the last round may be left."""
    fails: list[str] = []
    for level in dict.fromkeys(r["level"] for r in requests):
        needed = max(MIN_STEADY, int(level))
        for name, chosen in (("steady", steady_requests), ("sent", sent_requests)):
            found = len(chosen(requests, level))
            if found < needed:
                fails.append(f"FAIL: C={level}: {found} requests in the {name} set, "
                             f"fewer than {needed}")
    return fails


def check_summary(summary: Sequence[Row], max_tokens: int) -> list[str]:
    """A level of summary.csv has a value in every column that is a number of the run."""
    required = (*REQUIRED_IN_SUMMARY,
                *(("tpot_p50_ms", "tpot_p50_ms_sent") if max_tokens > 1 else ()))
    fails: list[str] = []
    for row in summary:
        empty = [column for column in required if not row.get(column)]
        if empty:
            fails.append(f"FAIL: C={row['level']}: summary.csv has no value in {', '.join(empty)}")
    return fails


def check_tick_failures(failed_ticks: Sequence[tuple[float, str]],
                        phases: Sequence[Row]) -> list[str]:
    """A tick that failed inside a load phase leaves gaps, so the peaks rest on rarer samples."""
    fails: list[str] = []
    for load in (p for p in phases if p["phase"] == "load"):
        inside = [error for t, error in failed_ticks
                  if float(load["wall_start_unix"]) <= t <= float(load["wall_end_unix"])]
        if inside:
            fails.append(f"FAIL: C={load['level']}: {len(inside)} sampler ticks failed in the "
                         f"load phase, first: {inside[0]}")
    return fails


def main() -> None:
    parser = argparse.ArgumentParser(description="Are one run's numbers valid?",
                                     allow_abbrev=False)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--summary", required=True, type=Path,
                        help="the summary.csv summarize.py wrote for this run")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-client-shortfall", type=float, default=0.01)
    args = parser.parse_args()

    run_dir: Path = args.run_dir
    header = read_header(run_file(run_dir, "requests.csv", "metrics"))
    found = re.search(r"max_tokens=(\d+)", header.get("request", ""))
    if not found:
        sys.exit("requests.csv header has no '# request: max_tokens=...' line")
    requests = read_rows(run_file(run_dir, "requests.csv", "metrics"))
    calibration = read_rows(run_file(run_dir, "calibration.csv", "config"))
    phases = read_rows(run_file(run_dir, "phases.csv", "metrics"))

    fails = check_http("calibration.csv", calibration) + check_http("requests.csv", requests)
    fails += check_counts(requests, header)
    may_stop = "ignore_eos=false" in header["request"]
    fails += check_finish(requests, int(found.group(1)), may_stop) + check_content(requests)
    fails += check_content_spread(requests)
    target = int(header["target_prompt_tokens"])
    if "prompt_tokens_max" in header:
        fails += check_prompt_band(requests, target, int(header["prompt_tokens_max"]))
    else:
        fails += check_prompt(requests, target)
    load_fails, notes = check_client_load(requests, args.max_client_shortfall)
    polls, not_finite, failed_ticks = read_metrics(run_file(run_dir, "metrics.csv", "metrics"))
    fails += load_fails + check_metrics_cover(polls, phases)
    fails += check_phase_samples(polls, phases) + check_finite(not_finite)
    fails += check_steady(requests) + check_summary(read_rows(args.summary), int(found.group(1)))
    fails += check_tick_failures(failed_ticks, phases)

    lines = ["INVALID" if fails else "VALID", *fails, *notes]
    text = "\n".join(lines) + "\n"
    with args.out.open("x") as handle:
        handle.write(text)
    sys.stdout.write(text)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
