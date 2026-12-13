"""Closed-loop load against vLLM's OpenAI API: C clients, one request in flight each.

For every level C of --levels, C client threads (at most 32 per process, so a wave of
finished requests does not queue for one interpreter) take requests from a shared counter,
send them one at a time and never idle between them. The first --warmup requests of a level
are warm-up, then C x --per-client measured ones follow; --idle-s of rest ends the level.
The parent starts every process together, and is the only one writing results.

A prompt is the fixed-width request id and then the text of --prompt-set. Before the first
level a calibration makes the server report prompt_tokens == --target-prompt-tokens: for
filler it sets the number of filler words; for ultrachat, magicoder, wildchat and editpack it
cuts the rows of --dataset-file with the server's tokenizer, one row per request in file order
(a row that cannot land on the target is skipped), and checks three prompts from the rows after
those. A row's text is the whole conversation (every turn, answers included) or, with
--prompt-part question, only its question: the first user turn of ultrachat and wildchat, the
problem of magicoder, and for editpack the instruction, a request for the complete file and the
file before the change. A question is never cut: it is used whole when its prompt lands between
--target-prompt-tokens and --prompt-tokens-max, and a question seen before is skipped.
wildchat keeps only English conversations that are neither toxic nor redacted.
One clock anchor (bench/clock.py, given by run.py or taken before the calibration) is in the
'# key: value' header of every CSV.

--mode stream (default) sends streaming requests and times them. --mode routing sends the same
requests with stream false, times none of them and saves which experts every token went to; the
server needs --enable-return-routed-experts. The calibration is the same in both.
Every answer runs to --max-tokens (ignore_eos). With --stop-at-eos a streamed answer of the
levels instead ends at the model's end of sequence, or at --max-tokens. With --answer-hash
requests.csv gets one more column, answer_sha256: the fingerprint of the answer's text, to
compare the same request between two runs. Output, and the program that reads it:
  metrics/requests.csv          stream: one row per request, with its times
                                (summarize.py, validate.py)
  metrics/routing.csv           routing: one row per request, with the shape of its array and
                                an error when the array is not whole (then not saved) or the
                                answer is not the planned request (for a later analysis of
                                expert load)
  metrics/routing/<id>.npy.gz   routing: the routed experts of one request (the same analysis)
  metrics/phases.csv            start and end of the calibration and of every idle and load phase
                                (sample.py, summarize.py, validate.py)
  metrics/client_processes.csv  one row per client process and level, with its start offset
                                (no program)
  config/calibration.csv        every calibration request (validate.py)
  config/prompts.jsonl          a dataset prompt set: request_id, row, prompt of every request
                                (no program)
  logs/load.pid                 the pid of this process (run.py)
With --profile the server's profiler runs from before the first level to after the last load.

A level ends the run with an error when C requests in a row fail. Request numbers start at
--first-number: a second load on the same server needs numbers the first did not use, because
the same number is the same prompt, and a server with prefix caching answers it from cache.

Usage: python3 bench/run/load.py --model M --run-dir DIR --levels 4,16,64 --per-client 4
           [--prompt-set ultrachat|magicoder|wildchat|editpack --dataset-file PATH [PATH ...]
            [--prompt-part question --prompt-tokens-max N]] [--stop-at-eos] [--answer-hash]
ultrachat, wildchat and editpack read parquet with pyarrow, from the data group that uv sync
installs.
"""

import argparse
import ast
import base64
import csv
import gzip
import hashlib
import http.client
import json
import math
import multiprocessing
import os
import queue
import re
import socket
import statistics
import sys
import threading
import time
import urllib.parse
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from multiprocessing.process import BaseProcess
from multiprocessing.queues import Queue
from multiprocessing.sharedctypes import Synchronized
from multiprocessing.synchronize import Barrier, Event
from pathlib import Path
from typing import IO, Any, NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clock import Clock, add_anchor_arguments, clock_from  # noqa: E402

THREADS_PER_PROCESS = 32
START_TIMEOUT_S = 120
CALIBRATION_FIRST_ID = 900000
CALIBRATION_CHECK_IDS = (0, 500000, 899999)
CALIBRATION_MAX_STEPS = 12
CUT_MAX_STEPS = 5
CALIBRATION_CHECKS = 3
QUESTION_CHARS_PER_TOKEN_MAX = 8  # a question longer than this x the band is not tokenized
# /tokenize must see what the chat request renders, so both take these
CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}
PROMPT_PARTS = ("conversation", "question")
EDIT_REQUEST = "Return the complete file after the change."
FILLER = ("river stone garden window paper candle forest bridge morning silver "
          "harbor lantern meadow pencil valley thunder orchard compass blanket mirror").split()

REQUEST_FIELDS = [
    "level", "worker", "seq", "request_id", "warmup", "t_send", "t_first_content",
    "t_last_content", "t_end", "ttft_ms", "e2e_ms", "prompt_tokens", "completion_tokens",
    "finish_reason", "http_status", "reasoning_chunks", "error", "content_chunks",
    "max_gap_ms", "median_gap_ms"]
ANSWER_HASH = "answer_sha256"
ANSWER_HASH_METHOD = "sha256 of the content chunks of the stream, joined, as UTF-8"
PHASE_FIELDS = [
    "phase", "level", "t_start", "t_end", "wall_start_unix", "wall_end_unix",
    "wall_start_utc", "wall_end_utc"]
PROCESS_FIELDS = [
    "level", "process", "pid", "workers", "first_worker", "last_worker", "t_ready", "t_go",
    "t_go_seen", "go_offset_ms", "exitcode"]
TOKEN_COUNT_METHOD = ("server usage.prompt_tokens / usage.completion_tokens via "
                      "stream_options.include_usage; stream chunks are never counted as tokens")
ROUTED_COUNT_METHOD = "server usage.prompt_tokens / usage.completion_tokens of the response"
ROUTING_FIELDS = [
    "level", "request_id", "warmup", "prompt_tokens", "completion_tokens", "finish_reason",
    "http_status", "error", "shape", "dtype", "shape_ok"]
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
    first_number: int
    prompts: Sequence[str]  # one per request, in the order of their numbers
    warmup: int
    routing: bool
    stop_at_eos: bool
    answer_hash: bool


@dataclass
class Result:
    t_send: float = 0.0
    t_end: float = 0.0
    content_times: list[float] = field(default_factory=list[float])
    content: list[str] = field(default_factory=list[str])  # the text of every content chunk
    reasoning_chunks: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None
    http_status: int | None = None
    error: str = ""
    routed_experts: str | None = None  # base64 .npy, only without streaming

    @property
    def t_first_content(self) -> float | None:
        return self.content_times[0] if self.content_times else None

    @property
    def t_last_content(self) -> float | None:
        return self.content_times[-1] if self.content_times else None

    @property
    def answer_sha256(self) -> str:
        return hashlib.sha256("".join(self.content).encode()).hexdigest()

    @property
    def gaps_ms(self) -> list[float]:
        """The spacing of consecutive content chunks."""
        return [(b - a) * 1000 for a, b in zip(self.content_times, self.content_times[1:])]


@dataclass(frozen=True)
class PromptRule:
    """How a row becomes a prompt: its part and the prompt_tokens the server must report."""
    part: str  # conversation (cut to low) or question (whole, from low to high)
    low: int
    high: int

    def fits(self, count: int) -> bool:
        return self.low <= count <= self.high

    def wanted(self) -> str:
        return str(self.low) if self.low == self.high else f"{self.low}-{self.high}"


class RowPrompt(NamedTuple):
    request_id: str
    row: int
    prompt: str


class ProcessReport(NamedTuple):
    """What a client process tells the parent about its start."""
    process: int
    pid: int
    workers: int
    first_worker: int
    t_ready: float
    t_go_seen: float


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


class Phases:
    """phases.csv: when each phase started and ended, on the monotonic and the wall clock."""

    def __init__(self, log: CsvFile, clock: Clock) -> None:
        self.log = log
        self.clock = clock

    def record(self, phase: str, level: int | None, start: float, end: float) -> None:
        self.log.write({
            "phase": phase,
            "level": level,
            "t_start": format_time(start),
            "t_end": format_time(end),
            "wall_start_unix": f"{self.clock.wall(start):.6f}",
            "wall_end_unix": f"{self.clock.wall(end):.6f}",
            "wall_start_utc": self.clock.utc(start),
            "wall_end_utc": self.clock.utc(end),
        })

    def rest(self, level: int | None, idle_s: float) -> None:
        start = time.monotonic()
        time.sleep(idle_s)
        self.record("idle", level, start, time.monotonic())


def request_id(number: int) -> str:
    return f"REQ-{number:06d}"


def make_prompt(rid: str, filler_words: int) -> str:
    words = [FILLER[i % len(FILLER)] for i in range(filler_words)]
    return " ".join([rid] + words)


type Turns = list[dict[str, str]]


def ultrachat_rows(path: Path) -> Iterator[Turns]:
    """Every conversation of the parquet file, as its turns."""
    import pyarrow.parquet as parquet  # the data group; filler runs without it

    for batch in parquet.ParquetFile(path).iter_batches(columns=["messages"]):
        conversations: list[Turns] = batch.column("messages").to_pylist()
        yield from conversations


def wildchat_rows(path: Path) -> Iterator[Turns]:
    """Every English conversation of the parquet file that is neither toxic nor redacted."""
    import pyarrow.parquet as parquet  # the data group; filler runs without it

    columns = ["conversation", "language", "toxic", "redacted"]
    for batch in parquet.ParquetFile(path).iter_batches(columns=columns):
        values = [batch.column(name).to_pylist() for name in columns]
        for turns, language, toxic, redacted in zip(*values):
            if language == "English" and toxic is False and redacted is False:
                yield turns


def magicoder_rows(path: Path) -> Iterator[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def whole_conversation(turns: Turns) -> str:
    return "\n\n".join(turn["content"] for turn in turns)


def first_question(turns: Turns) -> str:
    """The first user turn; empty when the conversation does not start with one."""
    return turns[0]["content"] if turns and turns[0]["role"] == "user" else ""


def ultrachat_texts(path: Path, question: bool) -> Iterator[str]:
    """Every conversation of the parquet file: the contents of all its turns, or its question."""
    text = first_question if question else whole_conversation
    return map(text, ultrachat_rows(path))


def wildchat_texts(path: Path, question: bool) -> Iterator[str]:
    """As ultrachat_texts, over the conversations wildchat_rows keeps."""
    text = first_question if question else whole_conversation
    return map(text, wildchat_rows(path))


def magicoder_texts(path: Path, question: bool) -> Iterator[str]:
    """Every line of the jsonl file: its problem and its solution, or its problem."""
    for row in magicoder_rows(path):
        yield row["problem"] if question else f"{row['problem']}\n\n{row['solution']}"


def editpack_rows(path: Path) -> Iterator[tuple[str, str, str]]:
    """Every commit of the parquet file: its instruction, the file before and the file after."""
    import pyarrow.parquet as parquet  # the data group; filler runs without it

    columns = ["instruction", "old_contents", "new_contents"]
    for batch in parquet.ParquetFile(path).iter_batches(columns=columns):
        values = [batch.column(name).to_pylist() for name in columns]
        yield from zip(*values)


def editpack_texts(path: Path, question: bool) -> Iterator[str]:
    """Every commit of the parquet file: the instruction, the request for the complete file and
    the file before the change, and after them the file after the change, or only the former."""
    for instruction, before, after in editpack_rows(path):
        task = f"{instruction}\n\n{EDIT_REQUEST}\n\n{before}"
        yield task if question else f"{task}\n\n{after}"


DATASET_TEXTS = {"ultrachat": ultrachat_texts, "magicoder": magicoder_texts,
                 "wildchat": wildchat_texts, "editpack": editpack_texts}


def dataset_texts(prompt_set: str, paths: Sequence[Path], question: bool) -> Iterator[str]:
    """The texts of every file in order. With `question` a question seen before comes back
    empty, so it is skipped like a row that does not fit and row numbers count every row."""
    seen: set[str] = set()
    for path in paths:
        for text in DATASET_TEXTS[prompt_set](path, question):
            if not question:
                yield text
            elif text in seen:
                yield ""
            else:
                seen.add(text)
                yield text


def chat_messages(prompt: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": prompt}]


def chat_body(server: Server, prompt: str, max_tokens: int, stream: bool,
              ignore_eos: bool = True) -> dict[str, Any]:
    """The chat request of both modes; only streaming asks for the usage chunk."""
    return {"model": server.model, "messages": chat_messages(prompt), "max_tokens": max_tokens,
            "temperature": 0, "ignore_eos": ignore_eos, "stream": stream,
            **({"stream_options": {"include_usage": True}} if stream else {}),
            "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
            # with ignore_eos the model goes on after <|im_end|>; each token must come as content
            "skip_special_tokens": False}


def stream_chat(server: Server, prompt: str, max_tokens: int,
                ignore_eos: bool = True) -> Result:
    """One streaming chat request. Never raises: a failure goes into Result.error.

    Tokens come from the server's usage chunk; stream chunks only give timestamps. The request
    ends with an error once server.timeout_s has passed since the send.
    """
    body = chat_body(server, prompt, max_tokens, stream=True, ignore_eos=ignore_eos)
    result = Result()
    errors: list[str] = []
    connection = http.client.HTTPConnection(server.host, server.port, timeout=server.timeout_s)
    try:
        result.t_send = time.monotonic()
        connection.request("POST", server.path + "/v1/chat/completions", json.dumps(body),
                           {"Content-Type": "application/json", "Accept": "text/event-stream"})
        sock: socket.socket = connection.sock
        response = connection.getresponse()
        result.http_status = response.status
        if response.status != 200:
            text = response.read()[:300].decode(errors="replace")
            result.t_end = time.monotonic()
            errors.append(f"HTTP {response.status}: {text}")
        else:
            deadline = result.t_send + server.timeout_s
            read_stream(sse_events(response, sock, deadline), result, errors)
    except Exception as exc:  # recorded per request; the level goes on
        result.t_end = time.monotonic()
        errors.append(f"{type(exc).__name__}: {exc}")
    finally:
        connection.close()
    result.error = "; ".join(errors)
    return result


def time_left(deadline: float) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("the request ran past --timeout-s")
    return left


def sse_events(response: http.client.HTTPResponse, sock: socket.socket,
               deadline: float) -> Iterator[tuple[float, str]]:
    """(time of its last data line, data) of every event of a server-sent event stream.

    A field runs to the first colon and one space after it is dropped; data lines join with
    newlines until a blank line; a line that starts with a colon is a comment.
    """
    data: list[str] = []
    at = 0.0
    while True:
        sock.settimeout(time_left(deadline))
        try:
            raw = response.readline()
        except TimeoutError:  # the socket waits only for what is left of the deadline
            raise TimeoutError("the request ran past --timeout-s") from None
        if not raw:
            return
        line = raw.decode(errors="replace").rstrip("\r\n")
        if not line:
            if data:
                yield at, "\n".join(data)
            data = []
        elif not line.startswith(":"):
            name, _, value = line.partition(":")
            if name == "data":
                data.append(value.removeprefix(" "))
                at = time.monotonic()


def read_stream(events: Iterator[tuple[float, str]], result: Result, errors: list[str]) -> None:
    """Read the events; t_end is the time of `data: [DONE]`, or of the end of the stream."""
    for now, data in events:
        if data == "[DONE]":
            result.t_end = now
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
            if delta.get("content"):
                result.content_times.append(now)
                result.content.append(delta["content"])
            if delta.get("reasoning_content") or delta.get("reasoning"):
                result.reasoning_chunks += 1
            if choice.get("finish_reason") is not None:
                result.finish_reason = choice["finish_reason"]
    else:
        result.t_end = time.monotonic()
        errors.append("stream ended without data: [DONE]")
        return
    if result.completion_tokens is None:
        errors.append("no usage chunk in stream")


def routed_chat(server: Server, prompt: str, max_tokens: int) -> Result:
    """One chat request without streaming. Never raises: a failure goes into Result.error."""
    body = chat_body(server, prompt, max_tokens, stream=False)
    result = Result()
    connection = http.client.HTTPConnection(server.host, server.port, timeout=server.timeout_s)
    try:
        connection.request("POST", server.path + "/v1/chat/completions", json.dumps(body),
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        result.http_status = response.status
        answer = response.read()
        if response.status != 200:
            result.error = f"HTTP {response.status}: {answer[:300].decode(errors='replace')}"
        else:
            read_answer(json.loads(answer), result)
    except Exception as exc:  # recorded per request; the level goes on
        result.error = f"{type(exc).__name__}: {exc}"
    finally:
        connection.close()
    return result


def read_answer(answer: dict[str, Any], result: Result) -> None:
    usage: dict[str, int] = answer["usage"]
    result.prompt_tokens = usage["prompt_tokens"]
    result.completion_tokens = usage["completion_tokens"]
    choice: dict[str, Any] = answer["choices"][0]
    result.finish_reason = choice.get("finish_reason")
    result.routed_experts = choice.get("routed_experts")


def format_time(timestamp: float | None) -> str | None:
    return None if timestamp is None else f"{timestamp:.6f}"


def format_ms(milliseconds: float | None) -> str | None:
    return None if milliseconds is None else f"{milliseconds:.3f}"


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


def request_row(level: int, worker: int, seq: int, rid: str, warmup: bool,
                result: Result) -> CsvRow:
    first_content = result.t_first_content
    gaps = result.gaps_ms
    return {
        "level": level,
        "worker": worker,
        "seq": seq,
        "request_id": rid,
        "warmup": int(warmup),
        "t_first_content": format_time(first_content),
        "t_last_content": format_time(result.t_last_content),
        "ttft_ms": format_ms(None if first_content is None
                             else (first_content - result.t_send) * 1000),
        "e2e_ms": format_ms((result.t_end - result.t_send) * 1000),
        "reasoning_chunks": result.reasoning_chunks,
        "content_chunks": len(result.content_times),
        "max_gap_ms": format_ms(max(gaps)) if gaps else None,
        "median_gap_ms": format_ms(statistics.median(gaps)) if gaps else None,
        **result_fields(result),
    }


def routing_row(level: int, rid: str, warmup: bool, result: Result) -> CsvRow:
    """What a client sends the parent in routing mode; RoutingLog takes routed_experts out."""
    return {
        "level": level,
        "request_id": rid,
        "warmup": int(warmup),
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "finish_reason": result.finish_reason,
        "http_status": result.http_status,
        "error": result.error,
        "routed_experts": result.routed_experts,
    }


def npy_header(data: bytes) -> tuple[Any, int]:
    """The header of .npy bytes, as written, and where the array's data starts."""
    if len(data) < 12 or data[:6] != b"\x93NUMPY" or data[6] not in (1, 2, 3):
        raise ValueError("not .npy bytes")
    start = 10 if data[6] == 1 else 12  # the header length takes 2 bytes in version 1, else 4
    end = start + int.from_bytes(data[8:start], "little")
    if end > len(data):
        raise ValueError("the .npy header is cut short")
    text = data[start:end].decode("utf-8" if data[6] == 3 else "latin1")
    try:
        return ast.literal_eval(text), end
    except (SyntaxError, TypeError) as error:
        raise ValueError(f"the .npy header does not parse: {error}") from error


def whole_array(data: bytes) -> tuple[tuple[int, int, int], str]:
    """Shape and dtype of .npy bytes that hold a whole routed-experts array, else ValueError.

    Whole: three dimensions, an integer dtype, and prod(shape) x itemsize bytes of data.
    """
    header, start = npy_header(data)
    match header:
        case {"shape": (int(tokens), int(layers), int(experts)), "descr": str(dtype)}:
            shape = (tokens, layers, experts)
        case _:
            raise ValueError(f"not a three-dimensional array: header {header}")
    integer = re.fullmatch(r"[<>|=]?[iu]([1248])", dtype)
    if integer is None:
        raise ValueError(f"dtype {dtype} is not an integer type")
    needed = math.prod(shape) * int(integer[1])
    if len(data) - start != needed:
        raise ValueError(f"{len(data) - start} bytes of data, shape {shape} of {dtype} "
                         f"needs {needed}")
    return shape, dtype


def save_routed(path: Path, encoded: str, tokens: int) -> CsvRow:
    """Write a whole base64 .npy array gzip-compressed; returns its columns of routing.csv.

    The last sampled token was never forwarded, so the array has `tokens` - 1 rows.
    """
    data = base64.b64decode(encoded, validate=True)
    shape, dtype = whole_array(data)  # before the file: a broken array leaves none
    with path.open("xb") as handle:
        handle.write(gzip.compress(data))
    return {"shape": "x".join(str(size) for size in shape), "dtype": dtype,
            "shape_ok": int(shape[0] == tokens - 1)}


def unplanned(row: CsvRow, max_tokens: int, rule: PromptRule) -> str:
    """How the answer differs from the planned request; empty when it does not.

    With ignore_eos every request runs to max_tokens.
    """
    planned = {"finish_reason": "length", "completion_tokens": max_tokens}
    wrong = [f"{name} {row[name]} (planned {value})"
             for name, value in planned.items() if row[name] != value]
    prompt_tokens = row["prompt_tokens"]
    if not (isinstance(prompt_tokens, int) and rule.fits(prompt_tokens)):
        wrong.append(f"prompt_tokens {prompt_tokens} (planned {rule.wanted()})")
    return f"not the planned request: {', '.join(wrong)}" if wrong else ""


class RoutingLog:
    """metrics/routing.csv and one file in metrics/routing/ for every whole array."""

    def __init__(self, metrics: Path, header: dict[str, str], max_tokens: int,
                 rule: PromptRule) -> None:
        self.max_tokens = max_tokens
        self.rule = rule
        self.arrays = metrics / "routing"
        self.arrays.mkdir()
        self.log = CsvFile(metrics / "routing.csv", ROUTING_FIELDS, header)

    def write(self, row: CsvRow) -> None:
        encoded = row.pop("routed_experts")
        rid = str(row["request_id"])
        missing = encoded is None and not row["error"]
        if missing:
            row["error"] = "no routed_experts in the response"
        elif encoded is not None:
            faults = [self.save(rid, str(encoded), row),
                      unplanned(row, self.max_tokens, self.rule)]
            row["error"] = "; ".join(fault for fault in faults if fault)
        self.log.write(row)
        if missing:
            sys.exit(f"{rid}: the response has no routed_experts; the server must run with "
                     "--enable-return-routed-experts")

    def save(self, rid: str, encoded: str, row: CsvRow) -> str:
        """Save the array and add its columns to the row; why not, or empty when saved."""
        tokens = int(row["prompt_tokens"] or 0) + int(row["completion_tokens"] or 0)
        try:
            row.update(save_routed(self.arrays / f"{rid}.npy.gz", encoded, tokens))
        except (OSError, ValueError) as error:
            return f"routed_experts not saved: {type(error).__name__}: {error}"
        return ""

    def close(self) -> None:
        self.log.close()


def probe(server: Server, log: CsvFile, step: int, purpose: str, rid: str, prompt: str,
          filler_words: int | None = None) -> int:
    """Send and log one calibration request, then return its prompt token count."""
    result = stream_chat(server, prompt, max_tokens=1)
    log.write({
        "step": step,
        "purpose": purpose,
        "request_id": rid,
        "filler_words": filler_words,
        **result_fields(result),
    })
    if result.error or result.prompt_tokens is None:
        sys.exit(f"calibration request {rid} failed: {result.error or 'no prompt_tokens'}")
    return result.prompt_tokens


def probe_filler(server: Server, log: CsvFile, step: int, purpose: str, number: int,
                 words: int) -> int:
    rid = request_id(number)
    return probe(server, log, step, purpose, rid, make_prompt(rid, words), words)


def calibrate(server: Server, target: int, log: CsvFile) -> int:
    """The filler word count that makes the server report `target` prompt tokens."""
    seen: dict[int, int] = {}
    words = 0
    step = 0
    while True:
        seen[words] = probe_filler(server, log, step, "search", CALIBRATION_FIRST_ID + step, words)
        step += 1
        if seen[words] == target:
            break
        words += target - seen[words]
        if words < 0 or words in seen or step >= CALIBRATION_MAX_STEPS:
            sys.exit(f"calibration cannot reach {target} prompt tokens; "
                     f"filler words -> prompt tokens: {seen}")
    for number in CALIBRATION_CHECK_IDS:
        if probe_filler(server, log, step, "id_check", number, words) != target:
            sys.exit(f"{request_id(number)} gives another prompt_tokens than {target}")
        step += 1
    return words


def post_json(server: Server, path: str, body: dict[str, Any]) -> dict[str, Any]:
    """POST `body` to the server and return its JSON answer; anything but 200 ends the run."""
    connection = http.client.HTTPConnection(server.host, server.port, timeout=server.timeout_s)
    try:
        connection.request("POST", server.path + path, json.dumps({"model": server.model, **body}),
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        status, text = response.status, response.read().decode(errors="replace")
    except (OSError, http.client.HTTPException) as error:
        sys.exit(f"POST {path} failed: {type(error).__name__}: {error}")
    finally:
        connection.close()
    if status != 200:
        sys.exit(f"POST {path} returned HTTP {status}: {text[:300]}")
    return json.loads(text)


def cut_prompt(server: Server, rid: str, text: str, target: int) -> str | None:
    """`rid` and a prefix of `text` that make a chat prompt of exactly `target` tokens.

    None when the text is too short, or no prefix tried lands on the target.
    """
    tokens: list[int] = post_json(
        server, "/tokenize", {"prompt": text, "add_special_tokens": False})["tokens"]
    keep = min(len(tokens), target)
    for _ in range(CUT_MAX_STEPS):
        prefix: str = post_json(server, "/detokenize", {"tokens": tokens[:keep]})["prompt"]
        prompt = f"{rid} {prefix}"
        count: int = post_json(
            server, "/tokenize", {"messages": chat_messages(prompt),
                                  "chat_template_kwargs": CHAT_TEMPLATE_KWARGS})["count"]
        if count == target:
            return prompt
        keep += target - count
        if not 0 < keep <= len(tokens):
            return None
    return None


def whole_prompt(server: Server, rid: str, text: str, rule: PromptRule) -> str | None:
    """`rid` and all of `text`, when that chat prompt lands in the rule's band; else None.

    A text outside [low, QUESTION_CHARS_PER_TOKEN_MAX x high] characters is not tokenized:
    a rule for speed, the same for every run, so every run picks the same rows.
    """
    if not rule.low <= len(text) <= QUESTION_CHARS_PER_TOKEN_MAX * rule.high:
        return None
    prompt = f"{rid} {text}"
    count: int = post_json(
        server, "/tokenize", {"messages": chat_messages(prompt),
                              "chat_template_kwargs": CHAT_TEMPLATE_KWARGS})["count"]
    return prompt if rule.fits(count) else None


def row_prompt(server: Server, rid: str, text: str, rule: PromptRule) -> str | None:
    if rule.part == "question":
        return whole_prompt(server, rid, text, rule)
    return cut_prompt(server, rid, text, rule.low)


def row_prompts(server: Server, rows: Iterator[tuple[int, str]], numbers: Sequence[int],
                rule: PromptRule) -> list[RowPrompt]:
    """One prompt per request number, each from the next row that fits the rule."""
    prompts: list[RowPrompt] = []
    for number in numbers:
        rid = request_id(number)
        for row, text in rows:
            prompt = row_prompt(server, rid, text, rule)
            if prompt is not None:
                prompts.append(RowPrompt(rid, row, prompt))
                break
        else:
            sys.exit(f"the dataset has no row left for {rid}; {len(prompts)} prompts built")
    return prompts


def check_row_prompts(server: Server, prompts: Sequence[RowPrompt], rule: PromptRule,
                      log: CsvFile) -> None:
    for step, check in enumerate(prompts):
        count = probe(server, log, step, "row_check", check.request_id, check.prompt)
        if not rule.fits(count):
            sys.exit(f"{check.request_id} (row {check.row}) has {count} prompt tokens, "
                     f"not {rule.wanted()}")


def write_prompts(path: Path, prompts: Sequence[RowPrompt]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        for prompt in prompts:
            handle.write(json.dumps(prompt._asdict()) + "\n")


def dataset_prompts(server: Server, args: argparse.Namespace, numbers: range,
                    log: CsvFile) -> list[str]:
    """The run's prompts from the dataset, written to config/prompts.jsonl and checked."""
    rule = prompt_rule(args)
    rows = enumerate(dataset_texts(args.prompt_set, args.dataset_file, rule.part == "question"))
    prompts = row_prompts(server, rows, numbers, rule)
    write_prompts(args.run_dir / "config/prompts.jsonl", prompts)
    check_numbers = range(CALIBRATION_FIRST_ID, CALIBRATION_FIRST_ID + CALIBRATION_CHECKS)
    check_row_prompts(server, row_prompts(server, rows, check_numbers, rule), rule, log)
    return [prompt.prompt for prompt in prompts]


def prepare_prompts(server: Server, args: argparse.Namespace, numbers: range,
                    log: CsvFile) -> tuple[list[str], dict[str, str]]:
    """Calibrate; returns one prompt per request number and the set's requests.csv header."""
    if args.prompt_set == "filler":
        words = calibrate(server, args.target_prompt_tokens, log)
        prompts = [make_prompt(request_id(number), words) for number in numbers]
        return prompts, {"filler_words": str(words)}
    prompts = dataset_prompts(server, args, numbers, log)
    files: list[Path] = args.dataset_file
    return prompts, {"dataset_file": " ".join(str(path) for path in files)}


def client_process(plan: LevelPlan, process: int, first_worker: int, threads: int,
                   counter: "Synchronized[int]", rows: "Queue[CsvRow]",
                   reports: "Queue[ProcessReport]", ready: Barrier, go: Event) -> None:
    """One client process: `threads` workers, started together on `go`, until the level is sent."""
    start = threading.Event()

    def worker(worker_id: int) -> None:
        start.wait()
        while True:
            with counter.get_lock():
                seq = counter.value
                counter.value = seq + 1
            if seq >= len(plan.prompts):
                return
            rid = request_id(plan.first_number + seq)
            prompt, warmup = plan.prompts[seq], seq < plan.warmup
            if plan.routing:
                result = routed_chat(plan.server, prompt, plan.max_tokens)
                rows.put(routing_row(plan.level, rid, warmup, result))
            else:
                result = stream_chat(plan.server, prompt, plan.max_tokens,
                                     ignore_eos=not plan.stop_at_eos)
                row = request_row(plan.level, worker_id, seq, rid, warmup, result)
                rows.put({**row, ANSWER_HASH: result.answer_sha256} if plan.answer_hash else row)

    workers = [threading.Thread(target=worker, args=(first_worker + i,)) for i in range(threads)]
    for thread in workers:
        thread.start()
    t_ready = time.monotonic()
    ready.wait()
    go.wait()
    t_go_seen = time.monotonic()
    reports.put(ProcessReport(process, os.getpid(), threads, first_worker, t_ready, t_go_seen))
    start.set()
    for thread in workers:
        thread.join()


def record_processes(log: CsvFile, level: int, t_go: float, reports: Sequence[ProcessReport],
                     procs: Sequence[BaseProcess]) -> None:
    for report in sorted(reports):
        log.write({
            "level": level,
            "process": report.process,
            "pid": report.pid,
            "workers": report.workers,
            "first_worker": report.first_worker,
            "last_worker": report.first_worker + report.workers - 1,
            "t_ready": format_time(report.t_ready),
            "t_go": format_time(t_go),
            "t_go_seen": format_time(report.t_go_seen),
            "go_offset_ms": format_ms((report.t_go_seen - t_go) * 1000),
            "exitcode": procs[report.process].exitcode,
        })


def run_level(plan: LevelPlan, write_request: Callable[[CsvRow], None],
              processes: CsvFile) -> tuple[float, float]:
    """Send one level; returns the monotonic start and end of its load phase."""
    ctx = multiprocessing.get_context("spawn")
    counter = ctx.Value("q", 0)
    rows: Queue[CsvRow] = ctx.Queue()
    reports: Queue[ProcessReport] = ctx.Queue()
    first_workers = range(0, plan.level, THREADS_PER_PROCESS)
    ready, go = ctx.Barrier(len(first_workers) + 1), ctx.Event()
    procs = [
        ctx.Process(
            target=client_process,
            args=(plan, index, first, min(THREADS_PER_PROCESS, plan.level - first),
                  counter, rows, reports, ready, go),
        )
        for index, first in enumerate(first_workers)
    ]
    try:
        for proc in procs:
            proc.start()
        ready.wait(START_TIMEOUT_S)
        t_go = time.monotonic()
        go.set()
        failed_in_a_row = 0
        for _ in plan.prompts:
            row = next_row(rows, procs)
            write_request(row)
            failed_in_a_row = failed_in_a_row + 1 if row["error"] else 0
            if failed_in_a_row >= plan.level:  # a server that takes requests and never answers
                sys.exit(f"C={plan.level}: the last {failed_in_a_row} requests failed, "
                         f"the latest with: {row['error']}")
        end = time.monotonic()
        process_reports = [reports.get(timeout=START_TIMEOUT_S) for _ in procs]
        for proc in procs:
            proc.join()
    except BaseException:
        for proc in procs:
            if proc.pid is not None:  # it was started
                proc.terminate()
                proc.join()
        raise
    record_processes(processes, plan.level, t_go, process_reports, procs)
    return t_go, end


def next_row(rows: "Queue[CsvRow]", procs: Sequence[BaseProcess]) -> CsvRow:
    while True:
        try:
            return rows.get(timeout=1)
        except queue.Empty:
            dead = [p for p in procs if p.exitcode not in (None, 0)]
            if dead:
                sys.exit(f"client process exited with {dead[0].exitcode}")
            if all(p.exitcode is not None for p in procs):  # a worker thread died with its row
                sys.exit("every client process has ended, but rows of the level are missing")


def post_profile(server: Server, name: str, out: Path, timeout_s: float) -> None:
    """POST /<name> to the server; the status and the body go to `out`. Not 200 ends the run."""
    connection = http.client.HTTPConnection(server.host, server.port, timeout=timeout_s)
    try:
        connection.request("POST", f"{server.path}/{name}")
        response = connection.getresponse()
        status = response.status
        out.write_text(f"HTTP {status}\n{response.read().decode(errors='replace')}")
    except OSError as error:
        out.write_text(f"{type(error).__name__}: {error}\n")
        sys.exit(f"POST /{name} failed: {error}; see {out}")
    finally:
        connection.close()
    if status != 200:
        sys.exit(f"POST /{name} returned HTTP {status}, expected 200; see {out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Closed-loop load, one run.",
                                     allow_abbrev=False)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True, help="served model name")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--mode", choices=["stream", "routing"], default="stream",
                        help="stream: time every request; routing: save its routed experts")
    parser.add_argument("--levels", default="1,2,4,8,16", help="concurrency levels, comma list")
    parser.add_argument("--warmup", type=int, default=2, help="warm-up requests per level")
    parser.add_argument("--per-client", type=int, required=True,
                        help="measured requests per client")
    parser.add_argument("--first-number", type=int, default=1,
                        help="number of the first request of the first level (REQ-nnnnnn)")
    parser.add_argument("--idle-s", type=float, default=10.0, help="rest after each level")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--target-prompt-tokens", type=int, default=512)
    parser.add_argument("--prompt-set", choices=["filler", *DATASET_TEXTS], default="filler",
                        help="the text after the request id (default: filler)")
    parser.add_argument("--dataset-file", type=Path, nargs="+",
                        help="the ultrachat, wildchat or editpack parquet files or the "
                             "magicoder jsonl")
    parser.add_argument("--prompt-part", choices=PROMPT_PARTS, default="conversation",
                        help="the part of a dataset row in the prompt (default: conversation)")
    parser.add_argument("--prompt-tokens-max", type=int,
                        help="with --prompt-part question: the most prompt tokens; the least "
                             "is --target-prompt-tokens")
    parser.add_argument("--timeout-s", type=float, default=600.0,
                        help="per request, from the send to the end of its stream; "
                             "routing: per wait on the socket")
    parser.add_argument("--stop-at-eos", action="store_true",
                        help="stream: an answer ends at the model's end of sequence, or at "
                             "--max-tokens (default: every answer runs to --max-tokens)")
    parser.add_argument("--answer-hash", action="store_true",
                        help=f"stream: add {ANSWER_HASH} to requests.csv")
    parser.add_argument("--profile", action="store_true",
                        help="profile the server from before the first level to after the last")
    add_anchor_arguments(parser)
    args = parser.parse_args()
    if args.prompt_set != "filler" and args.dataset_file is None:
        parser.error(f"--prompt-set {args.prompt_set} needs --dataset-file")
    question = args.prompt_part == "question"
    if question and args.prompt_set == "filler":
        parser.error("--prompt-part question needs a dataset --prompt-set")
    if question != (args.prompt_tokens_max is not None):
        parser.error("--prompt-part question and --prompt-tokens-max go together")
    if question and args.prompt_tokens_max < args.target_prompt_tokens:
        parser.error("--prompt-tokens-max is below --target-prompt-tokens")
    if args.mode == "routing" and (args.stop_at_eos or args.answer_hash):
        parser.error("--stop-at-eos and --answer-hash need --mode stream")
    return args


def prompt_rule(args: argparse.Namespace) -> PromptRule:
    target: int = args.target_prompt_tokens
    if args.prompt_part == "question":
        return PromptRule("question", target, args.prompt_tokens_max)
    return PromptRule("conversation", target, target)


def band_header(args: argparse.Namespace) -> dict[str, str]:
    """The question band's header lines; none for a conversation, so its header stays as it was."""
    if args.prompt_part != "question":
        return {}
    return {"prompt_part": "question", "prompt_tokens_max": str(args.prompt_tokens_max)}


def common_header(clock: Clock, args: argparse.Namespace) -> dict[str, str]:
    return {
        **clock.header(),
        "base_url": args.base_url,
        "model": args.model,
    }


def requests_header(args: argparse.Namespace, set_header: dict[str, str]) -> dict[str, str]:
    levels = [int(c) for c in args.levels.split(",")]
    processes = ",".join(f"{level}:{math.ceil(level / THREADS_PER_PROCESS)}" for level in levels)
    routing = args.mode == "routing"
    return {
        "token_count_method": ROUTED_COUNT_METHOD if routing else TOKEN_COUNT_METHOD,
        "request": f"max_tokens={args.max_tokens} "
                   f"ignore_eos={'false' if args.stop_at_eos else 'true'} temperature=0 "
                   "chat_template_kwargs.enable_thinking=false skip_special_tokens=false "
                   f"stream={'false' if routing else 'true'}",
        "levels": args.levels,
        "warmup_per_level": str(args.warmup),
        "measured_per_client": str(args.per_client),
        "idle_s": str(args.idle_s),
        "target_prompt_tokens": str(args.target_prompt_tokens),
        **band_header(args),
        "prompt_set": args.prompt_set,
        **set_header,
        "client_processes_per_level": processes,
        **({"mode": args.mode} if routing else {}),
        **({ANSWER_HASH: ANSWER_HASH_METHOD} if args.answer_hash else {}),
    }


def open_request_log(args: argparse.Namespace,
                     header: dict[str, str]) -> CsvFile | RoutingLog:
    """The per-request output of the run's mode."""
    metrics: Path = args.run_dir / "metrics"
    if args.mode == "routing":
        return RoutingLog(metrics, header, args.max_tokens, prompt_rule(args))
    fields = [*REQUEST_FIELDS, ANSWER_HASH] if args.answer_hash else REQUEST_FIELDS
    return CsvFile(metrics / "requests.csv", fields, header)


def main() -> None:
    args = parse_args()
    base_url: str = args.base_url
    url = urllib.parse.urlsplit(base_url)
    if url.hostname is None:
        sys.exit(f"--base-url {base_url} has no host")
    server = Server(url.hostname, url.port, url.path.rstrip("/"), args.model, args.timeout_s)
    levels = [int(c) for c in args.levels.split(",")]
    run_dir: Path = args.run_dir
    for folder in ("metrics", "config", "logs"):
        (run_dir / folder).mkdir(parents=True, exist_ok=True)
    (run_dir / "logs/load.pid").write_text(f"{os.getpid()}\n")

    clock = clock_from(args)
    header = common_header(clock, args)
    phases = Phases(CsvFile(run_dir / "metrics/phases.csv", PHASE_FIELDS, header), clock)
    processes = CsvFile(run_dir / "metrics/client_processes.csv", PROCESS_FIELDS, header)
    calibration = CsvFile(
        run_dir / "config/calibration.csv", CALIBRATION_FIELDS,
        {**header, "target_prompt_tokens": str(args.target_prompt_tokens),
         **band_header(args)})

    totals = [args.warmup + level * args.per_client for level in levels]
    numbers = range(args.first_number, args.first_number + sum(totals))
    calibration_start = time.monotonic()
    prompts, set_header = prepare_prompts(server, args, numbers, calibration)
    phases.record("calibration", None, calibration_start, time.monotonic())
    calibration.close()

    requests = open_request_log(args, {**header, **requests_header(args, set_header)})

    phases.rest(None, args.idle_s)
    if args.profile:
        post_profile(server, "start_profile", run_dir / "logs/start_profile.txt", 60)
    sent = 0
    for level, total in zip(levels, totals):
        plan = LevelPlan(
            server=server,
            level=level,
            max_tokens=args.max_tokens,
            first_number=args.first_number + sent,
            prompts=prompts[sent:sent + total],
            warmup=args.warmup,
            routing=args.mode == "routing",
            stop_at_eos=args.stop_at_eos,
            answer_hash=args.answer_hash,
        )
        sent += total
        start, end = run_level(plan, requests.write, processes)
        phases.record("load", level, start, end)
        if args.profile and level == levels[-1]:
            post_profile(server, "stop_profile", run_dir / "logs/stop_profile.txt", 300)
        phases.rest(level, args.idle_s)
    requests.close()
    processes.close()
    phases.log.close()


if __name__ == "__main__":
    main()
