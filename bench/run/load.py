"""Closed-loop streaming load against vLLM's OpenAI API: C clients, one request in flight each.

For every level C of --levels, C client threads (at most 32 per process, so a wave of
finished requests does not queue for one interpreter) take requests from a shared counter,
send them one at a time and never idle between them. The first --warmup requests of a level
are warm-up, then C x --per-client measured ones follow; --idle-s of rest ends the level.
The parent starts every process together, and is the only one writing results.

Before the first level a calibration sets the filler words after the fixed-width request id
so that the server reports prompt_tokens == --target-prompt-tokens. Output:
  metrics/requests.csv  one row per request, with the clock anchors in the '# key: value' header
  metrics/phases.csv    wall-clock start and end of every load and idle phase
  config/calibration.csv  every calibration request

Usage: python3 bench/run/load.py --model M --run-dir DIR --levels 4,16,64 --per-client 4
"""

import argparse
import csv
import http.client
import json
import multiprocessing
import queue
import sys
import threading
import time
import urllib.parse
from collections.abc import Sequence
from dataclasses import dataclass
from multiprocessing.process import BaseProcess
from multiprocessing.queues import Queue
from multiprocessing.sharedctypes import Synchronized
from multiprocessing.synchronize import Barrier, Event
from pathlib import Path
from typing import IO, Any

THREADS_PER_PROCESS = 32
START_TIMEOUT_S = 120
CALIBRATION_FIRST_ID = 900000
CALIBRATION_CHECK_IDS = (0, 500000, 899999)
CALIBRATION_MAX_STEPS = 12
FILLER = ("river stone garden window paper candle forest bridge morning silver "
          "harbor lantern meadow pencil valley thunder orchard compass blanket mirror").split()

REQUEST_FIELDS = [
    "request_id", "level", "worker", "warmup", "t_send", "t_first_content", "t_last_content",
    "t_end", "ttft_ms", "prompt_tokens", "completion_tokens", "finish_reason", "http_status",
    "error"]
PHASE_FIELDS = ["phase", "level", "wall_start_unix", "wall_end_unix"]
CALIBRATION_FIELDS = [
    "step", "purpose", "request_id", "filler_words", "t_send", "t_end", "prompt_tokens",
    "completion_tokens", "finish_reason", "http_status", "error"]


type CsvRow = dict[str, str | int | None]


@dataclass(frozen=True)
class Server:
    host: str
    port: int | None
    path: str
    model: str
    timeout_s: float


@dataclass(frozen=True)
class LevelPlan:
    """What a client process needs to send the requests of one level."""
    server: Server
    level: int
    max_tokens: int
    filler_words: int
    first_number: int
    total: int
    warmup: int


@dataclass
class Result:
    t_send: float = 0.0
    t_first_content: float | None = None
    t_last_content: float | None = None
    t_end: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None
    http_status: int | None = None
    error: str = ""


class CsvFile:
    """A CSV written row by row and flushed, with optional '# key: value' header lines."""

    def __init__(self, path: Path, fields: list[str], header: dict[str, str] | None = None):
        self.handle: IO[str] = path.open("x", newline="")
        for key, value in (header or {}).items():
            self.handle.write(f"# {key}: {value}\n")
        self.writer = csv.DictWriter(self.handle, fieldnames=fields)
        self.writer.writeheader()
        self.handle.flush()

    def write(self, row: CsvRow) -> None:
        self.writer.writerow(row)
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


def request_id(number: int) -> str:
    return f"REQ-{number:06d}"


def make_prompt(rid: str, filler_words: int) -> str:
    words = [FILLER[i % len(FILLER)] for i in range(filler_words)]
    return " ".join([rid] + words)


def stream_chat(server: Server, prompt: str, max_tokens: int) -> Result:
    """One streaming chat request. Never raises: a failure goes into Result.error.

    Tokens come from the server's usage chunk; stream chunks only give timestamps.
    """
    body = {"model": server.model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "ignore_eos": True, "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    result = Result()
    errors: list[str] = []
    connection = http.client.HTTPConnection(server.host, server.port, timeout=server.timeout_s)
    try:
        result.t_send = time.monotonic()
        connection.request("POST", server.path + "/v1/chat/completions", json.dumps(body),
                           {"Content-Type": "application/json", "Accept": "text/event-stream"})
        response = connection.getresponse()
        result.http_status = response.status
        if response.status != 200:
            text = response.read()[:300].decode(errors="replace")
            errors.append(f"HTTP {response.status}: {text}")
        else:
            read_stream(response, result, errors)
    except Exception as exc:  # recorded per request; the level goes on
        errors.append(f"{type(exc).__name__}: {exc}")
    finally:
        connection.close()
    result.t_end = time.monotonic()
    result.error = "; ".join(errors)
    return result


def read_stream(response: http.client.HTTPResponse, result: Result, errors: list[str]) -> None:
    while True:
        raw = response.readline()
        now = time.monotonic()
        if not raw:
            errors.append("stream ended without data: [DONE]")
            return
        line = raw.decode(errors="replace").strip()
        if not line.startswith("data: "):
            continue
        data = line.removeprefix("data: ")
        if data == "[DONE]":
            break
        event: dict[str, Any] = json.loads(data)
        if event.get("error"):
            errors.append(f"stream error event: {json.dumps(event['error'])[:300]}")
        usage = event.get("usage")
        if usage:
            result.prompt_tokens = usage.get("prompt_tokens")
            result.completion_tokens = usage.get("completion_tokens")
        choices: list[dict[str, Any]] = event.get("choices") or []
        for choice in choices:
            delta: dict[str, Any] = choice.get("delta") or {}
            content = delta.get("content")
            if isinstance(content, str) and content:
                if result.t_first_content is None:
                    result.t_first_content = now
                result.t_last_content = now
            if choice.get("finish_reason") is not None:
                result.finish_reason = choice["finish_reason"]
    if result.completion_tokens is None:
        errors.append("no usage chunk in stream")


def format_time(timestamp: float | None) -> str | None:
    return None if timestamp is None else f"{timestamp:.6f}"


def result_fields(result: Result) -> CsvRow:
    return {
        "t_send": format_time(result.t_send),
        "t_end": format_time(result.t_end),
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "finish_reason": result.finish_reason,
        "http_status": result.http_status,
        "error": result.error,
    }


def request_row(level: int, worker: int, rid: str, warmup: bool, result: Result) -> CsvRow:
    first_content = result.t_first_content
    ttft_ms = None if first_content is None else (first_content - result.t_send) * 1000
    return {
        "request_id": rid,
        "level": level,
        "worker": worker,
        "warmup": int(warmup),
        "t_first_content": format_time(first_content),
        "t_last_content": format_time(result.t_last_content),
        "ttft_ms": None if ttft_ms is None else f"{ttft_ms:.3f}",
        **result_fields(result),
    }


def probe(server: Server, log: CsvFile, step: int, purpose: str, number: int, words: int) -> int:
    """Send and log one calibration request, then return its prompt token count."""
    rid = request_id(number)
    result = stream_chat(server, make_prompt(rid, words), max_tokens=1)
    log.write({
        "step": step,
        "purpose": purpose,
        "request_id": rid,
        "filler_words": words,
        **result_fields(result),
    })
    if result.error or result.prompt_tokens is None:
        sys.exit(f"calibration request {rid} failed: {result.error or 'no prompt_tokens'}")
    return result.prompt_tokens


def calibrate(server: Server, target: int, log: CsvFile) -> int:
    """The filler word count that makes the server report `target` prompt tokens."""
    seen: dict[int, int] = {}
    words = 0
    step = 0
    while True:
        seen[words] = probe(server, log, step, "search", CALIBRATION_FIRST_ID + step, words)
        step += 1
        if seen[words] == target:
            break
        words += target - seen[words]
        if words < 0 or words in seen or step >= CALIBRATION_MAX_STEPS:
            sys.exit(f"calibration cannot reach {target} prompt tokens; "
                     f"filler words -> prompt tokens: {seen}")
    for number in CALIBRATION_CHECK_IDS:
        if probe(server, log, step, "id_check", number, words) != target:
            sys.exit(f"{request_id(number)} gives another prompt_tokens than {target}")
        step += 1
    return words


def client_process(plan: LevelPlan, first_worker: int, threads: int,
                   counter: "Synchronized[int]", rows: "Queue[CsvRow]",
                   ready: Barrier, go: Event) -> None:
    """One client process: `threads` workers, started together on `go`, until the level is sent."""
    start = threading.Event()

    def worker(worker_id: int) -> None:
        start.wait()
        while True:
            with counter.get_lock():
                seq = counter.value
                counter.value = seq + 1
            if seq >= plan.total:
                return
            rid = request_id(plan.first_number + seq)
            result = stream_chat(plan.server, make_prompt(rid, plan.filler_words), plan.max_tokens)
            rows.put(request_row(plan.level, worker_id, rid, seq < plan.warmup, result))

    workers = [threading.Thread(target=worker, args=(first_worker + i,)) for i in range(threads)]
    for thread in workers:
        thread.start()
    ready.wait()
    go.wait()
    start.set()
    for thread in workers:
        thread.join()


def run_level(plan: LevelPlan, requests: CsvFile) -> tuple[float, float]:
    """Send one level; returns the monotonic start and end of its load phase."""
    ctx = multiprocessing.get_context("spawn")
    counter = ctx.Value("q", 0)
    rows: Queue[CsvRow] = ctx.Queue()
    first_workers = range(0, plan.level, THREADS_PER_PROCESS)
    ready, go = ctx.Barrier(len(first_workers) + 1), ctx.Event()
    procs = [
        ctx.Process(
            target=client_process,
            args=(plan, first, min(THREADS_PER_PROCESS, plan.level - first),
                  counter, rows, ready, go),
        )
        for first in first_workers
    ]
    for proc in procs:
        proc.start()
    try:
        ready.wait(START_TIMEOUT_S)
        start = time.monotonic()
        go.set()
        for _ in range(plan.total):
            requests.write(next_row(rows, procs))
    finally:
        for proc in procs:
            proc.terminate()
    end = time.monotonic()
    return start, end


def next_row(rows: "Queue[CsvRow]", procs: Sequence[BaseProcess]) -> CsvRow:
    while True:
        try:
            return rows.get(timeout=1)
        except queue.Empty:
            dead = [p for p in procs if p.exitcode not in (None, 0)]
            if dead:
                sys.exit(f"client process exited with {dead[0].exitcode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop streaming load, one run.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True, help="served model name")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--levels", default="1,2,4,8,16", help="concurrency levels, comma list")
    parser.add_argument("--warmup", type=int, default=2, help="warm-up requests per level")
    parser.add_argument("--per-client", type=int, required=True,
                        help="measured requests per client")
    parser.add_argument("--idle-s", type=float, default=10.0, help="rest after each level")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--target-prompt-tokens", type=int, default=512)
    parser.add_argument("--timeout-s", type=float, default=600.0,
                        help="per-request socket timeout")
    args = parser.parse_args()

    base_url: str = args.base_url
    url = urllib.parse.urlsplit(base_url)
    if url.hostname is None:
        sys.exit(f"--base-url {base_url} has no host")
    server = Server(url.hostname, url.port, url.path.rstrip("/"), args.model, args.timeout_s)
    for folder in ("metrics", "config"):
        (args.run_dir / folder).mkdir(parents=True, exist_ok=True)

    calibration = CsvFile(args.run_dir / "config/calibration.csv", CALIBRATION_FIELDS)
    filler_words = calibrate(server, args.target_prompt_tokens, calibration)
    calibration.close()

    wall_anchor, mono_anchor = time.time(), time.monotonic()
    header = {"wall_anchor_unix": f"{wall_anchor:.6f}", "monotonic_anchor": f"{mono_anchor:.6f}",
              "target_prompt_tokens": str(args.target_prompt_tokens),
              "request": f"max_tokens={args.max_tokens} ignore_eos=true temperature=0 "
                         "chat_template_kwargs.enable_thinking=false stream=true"}
    requests = CsvFile(args.run_dir / "metrics/requests.csv", REQUEST_FIELDS, header)
    phases = CsvFile(args.run_dir / "metrics/phases.csv", PHASE_FIELDS)

    def phase(name: str, level: int, start: float, end: float) -> None:
        phases.write({"phase": name, "level": str(level),
                      "wall_start_unix": f"{wall_anchor + start - mono_anchor:.6f}",
                      "wall_end_unix": f"{wall_anchor + end - mono_anchor:.6f}"})

    next_number = 1
    for level in (int(c) for c in args.levels.split(",")):
        total = args.warmup + level * args.per_client
        plan = LevelPlan(
            server=server,
            level=level,
            max_tokens=args.max_tokens,
            filler_words=filler_words,
            first_number=next_number,
            total=total,
            warmup=args.warmup,
        )
        next_number += total
        start, end = run_level(plan, requests)
        phase("load", level, start, end)
        time.sleep(args.idle_s)
        phase("idle", level, end, time.monotonic())
    requests.close()
    phases.close()


if __name__ == "__main__":
    main()
