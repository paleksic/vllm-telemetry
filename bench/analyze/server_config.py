"""List how the server of one run was set up: kernels, collectives, KV layout, memory, inputs.

From logs/server.log, by message text (a line without the "(<process> pid=<pid>)" prefix,
such as a profiler table, is skipped), one row per quantity and value, with the processes
that logged it and the first line that did. Lines are counted at \n, as grep -n counts them;
a \r inside one (a progress bar) starts a new message but not a new line number.
  moe_kernel             the MoE layer's kernel and layer count ("moe | <n> | <kernel>")
  moe_dispatch           "Using <manager> all2all manager", or the "Falling back to ..."
                         dispatch/combine of data parallel without expert parallel
  allreduce:<group>      the all-reduce backends of a process group, in dispatch order
  custom_fusions         "Enabled custom fusions: ..."; fuse_allreduce_rms: on when the list
                         holds allreduce_rms
  kv_group_sizes         "kv cache group sizes (...)": the block size of every KV cache group
  attention_block_tokens "Setting attention block size to <n> tokens"
  kv_blocks_local        "Extended KV cache to <n> blocks (<GiB>)", per worker
  kv_cache_tokens        "GPU KV cache size: <n> tokens", per engine
  model_memory_gib       "Model loading took <GiB> GiB", per worker
  actual_usage_gib       "Actual usage is <GiB> GiB for consumed memory (weights +
                         non-torch)", per worker
  max_concurrency        "Maximum concurrency for <N> tokens per request: <X>x", per engine
  mamba_page_padding_percent  "Padding mamba page size by <X>% to ensure that mamba page
                         size and attention page size are exactly equal", per worker
  compilation_mode, cudagraph_mode, use_breakable_cudagraph, max_cudagraph_capture_size,
  max_decode_cudagraph_capture_requests
                         from "Initializing a V1 LLM engine (...) with config: ...", as
                         written there (an enum as <Name.MEMBER: value>)
  auto_enable_breakable_cudagraph
                         "Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=<n>"
  capture_size_deprecated
                         the warning "cudagraph_capture_sizes and max_cudagraph_capture_size
                         are deprecated"
  eplb_rearranging[_profile], eplb_rearranged[_profile]  how many lines "Rearranging
                         experts" / "Rearranged experts" there are, with or without (profile)
A quantity no line gives has one row "not found". Also:
  kv_blocks_metrics      per engine, num_gpu_blocks of vllm:cache_config_info in
                         metrics/metrics_at_start.txt; with data parallel this is the sum over
                         the engines (vLLM f31448d v1/engine/core_client.py:914-917)
  env:<KEY>              the environment the harness set (config/server_env.txt, the lines
                         before "server sees:" and "server gets:")
  load:<key>             the [load] table of config/<name>.toml
  prompts_sha256         sha256 of config/prompts.jsonl
No verdict.

Usage: python3 bench/analyze/server_config.py --run-dir DIR [--out FILE]
"""

import hashlib
import json
import re
import tomllib
from pathlib import Path
from typing import Any

from runfiles import arguments, find, no_data, open_text, write_table
from server_phases import metrics_blocks

PREFIX = re.compile(r"^\((\w+) pid=\d+\) ")
MESSAGE_END = re.compile(r"(?<=\r)(?!\n)")  # a lone \r ends a message inside a line
ENGINE = "with config:.*"
FIELDS = ("quantity", "value", "processes", "source")
LOGGED = {
    "moe_kernel": re.compile(r"\]\s+moe\s+\|\s*(\d+)\s*\|\s*(.+?)\s*\|"),
    "moe_dispatch": re.compile(r"Using (\w+) all2all manager|Falling back to (.+? dispatch/"
                               r"combine)"),
    "allreduce": re.compile(r"Using \[(.*?)\] all-reduce backends \(in dispatch order\) for "
                            r"group '([^']+)'"),
    "custom_fusions": re.compile(r"Enabled custom fusions: (.*)$"),
    "kv_group_sizes": re.compile(r"kv cache group sizes \((.*)\)"),
    "attention_block_tokens": re.compile(r"Setting attention block size to (\d+) tokens"),
    "kv_blocks_local": re.compile(r"Extended KV cache to (\d+) blocks \(([\d.]+) GiB\)"),
    "kv_cache_tokens": re.compile(r"GPU KV cache size: ([\d,]+) tokens"),
    "model_memory_gib": re.compile(r"Model loading took ([\d.]+) GiB"),
    "actual_usage_gib": re.compile(r"Actual usage is ([\d.]+) GiB for consumed memory"),
    "max_concurrency": re.compile(r"Maximum concurrency for ([\d,]+ tokens per request: "
                                  r"[\d.]+x)"),
    "mamba_page_padding_percent": re.compile(r"Padding mamba page size by ([\d.]+)%"),
    "compilation_mode": re.compile(ENGINE + r"'mode': <(CompilationMode\.[^>]+)>"),
    "cudagraph_mode": re.compile(ENGINE + r"'cudagraph_mode': <(CUDAGraphMode\.[^>]+)>"),
    "use_breakable_cudagraph": re.compile(ENGINE + r"'use_breakable_cudagraph': (\w+)"),
    "max_cudagraph_capture_size": re.compile(ENGINE + r"'max_cudagraph_capture_size': (\w+)"),
    "max_decode_cudagraph_capture_requests": re.compile(
        ENGINE + r"'max_decode_cudagraph_capture_requests': (\w+)"),
    "auto_enable_breakable_cudagraph": re.compile(
        r"Auto-enabling (VLLM_USE_BREAKABLE_CUDAGRAPH=\d+)"),
    "capture_size_deprecated": re.compile(
        r"(cudagraph_capture_sizes and max_cudagraph_capture_size are deprecated)"),
    "eplb_rearrange": re.compile(r"(Rearranging|Rearranged) experts"),
}
Found = dict[tuple[str, str], tuple[list[str], int]]  # (quantity, value) -> processes, line


def values(quantity: str, match: re.Match[str], line: str) -> list[tuple[str, str]]:
    """The (quantity, value) rows one matching line gives."""
    if quantity == "moe_kernel":
        return [(quantity, f"{match[2]} x {match[1]} layers")]
    if quantity == "moe_dispatch":
        return [(quantity, match[1] or match[2])]
    if quantity == "allreduce":
        return [(f"allreduce:{match[2]}", match[1].replace("'", ""))]
    if quantity == "custom_fusions":
        names = [n.strip() for n in match[1].split(",")]
        on = "on" if "allreduce_rms" in names else "off"
        return [(quantity, match[1]), ("fuse_allreduce_rms", on)]
    if quantity == "kv_blocks_local":
        return [(quantity, f"{match[1]} ({match[2]} GiB)")]
    if quantity == "eplb_rearrange":
        suffix = "_profile" if "(profile)" in line else ""
        return [(f"eplb_{match[1].lower()}{suffix}", "line")]
    return [(quantity, match[1])]


def log_rows(path: Path) -> list[list[str]]:
    found: Found = {}
    lines: dict[str, int] = {}
    with open_text(path, newline="\n") as handle:
        for number, line in enumerate(handle, start=1):
            for message in MESSAGE_END.split(line):
                prefix = PREFIX.match(message)
                if prefix is None:
                    continue
                for quantity, pattern in LOGGED.items():
                    match = pattern.search(message)
                    for key in values(quantity, match, message) if match else []:
                        if key[0].startswith("eplb_"):
                            lines[key[0]] = lines.get(key[0], 0) + 1
                            continue
                        processes, _ = found.setdefault(key, ([], number))
                        if prefix[1] not in processes:
                            processes.append(prefix[1])
    rows = [[q, v, " ".join(p), f"logs/server.log:{n}"] for (q, v), (p, n) in found.items()]
    rows += [[q, str(n), "", "logs/server.log"] for q, n in sorted(lines.items())]
    seen = {q for q, _ in found} | lines.keys()
    rows += [[q, "not found", "", "logs/server.log"] for q in LOGGED
             if not any(k.startswith(q) for k in seen)]
    return rows


def env_rows(run_dir: Path) -> list[list[str]]:
    path = find(run_dir, "config/server_env.txt")
    rows: list[list[str]] = []
    for line in path.read_text().splitlines() if path else []:
        if line.startswith("server "):
            break
        key, _, value = line.partition("=")
        rows.append([f"env:{key}", value, "", "config/server_env.txt"])
    return rows


def load_rows(run_dir: Path) -> list[list[str]]:
    tomls = sorted((run_dir / "config").glob("*.toml"))
    if not tomls:
        return [["load", "not found", "", "config/*.toml"]]
    with tomls[0].open("rb") as handle:
        load: Any = tomllib.load(handle).get("load", {})
    table: dict[str, Any] = dict(load)
    return [[f"load:{key}", value if isinstance(value, str) else json.dumps(value), "",
             f"config/{tomls[0].name}"] for key, value in table.items()]


def prompts_row(run_dir: Path) -> list[str]:
    path = run_dir / "config" / "prompts.jsonl"
    if not path.is_file():
        return ["prompts_sha256", "not found", "", "config/prompts.jsonl"]
    return ["prompts_sha256", hashlib.sha256(path.read_bytes()).hexdigest(), "",
            "config/prompts.jsonl"]


def main() -> None:
    run_dir, out = arguments("How the server of one run was set up.", "server_config.csv")
    log = find(run_dir, "logs/server.log")
    if log is None:
        no_data("no logs/server.log")
        return
    rows = log_rows(log)
    rows += [["kv_blocks_metrics", str(n), f"engine {e}", "metrics/metrics_at_start.txt"]
             for e, n in sorted(metrics_blocks(run_dir).items())]
    rows += env_rows(run_dir) + load_rows(run_dir) + [prompts_row(run_dir)]
    write_table(out, [f"source: bench/analyze/server_config.py; {log.name}, "
                      "metrics/metrics_at_start.txt, config/", "a logged value: one row per "
                      "value, with every process that logged it and the first line"],
                FIELDS, rows)


if __name__ == "__main__":
    main()
