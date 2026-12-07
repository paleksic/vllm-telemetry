# Report: pod fv9k6ehq3s7ak1, 2026-12-05

All numbers come from the raw files of the named run under `runs/`. Written while `d-dp4-preempt` was still running; see the addendum at the end if present.

## Files

- Changed: `serving/runtime.env` (commit 8f63884).
- Added: `results/2026-12-05-fv9k6ehq3s7ak1/` with `setup/`, `logs/` (`runs.log`, `BROKE.md`), `runs/<name>/` and this `REPORT.md`.
- Removed: none.
- Files over 95 MB are committed as `.gz` (`system/host.csv` in most runs, `metrics/metrics.csv` in `c-dp4-ep`).

## Requested runs

| run | result | commit |
| --- | --- | --- |
| c-dp4-ep | VALID | 5777658 |
| b-tp4-ep | VALID | ecf464a |
| c-dp4-ep-filler | VALID | fc24d23 |
| a-tp4 | VALID | dd85d5c |
| d-dp4 | VALID | 4afd9d7 |
| f-uniform | VALID | 9d192dc |
| routing-filler | ROUTING OK | 59d9b7f |
| routing-ultrachat | ROUTING OK | 785a8ab |
| routing-magicoder | ROUTING OK | 2789ca8 |
| e-eplb | VALID | bd07b16 |

## Extra runs, asked for during the session

| run | result | commit |
| --- | --- | --- |
| a-tp4-256-r2 | VALID | 67c7011 |
| c-dp4-ep-256-r2 | VALID | c12dceb |
| d-dp4-kv | VALID | ae947aa |
| e-eplb-kv | VALID | 316e6d0 |
| ctx-128k | VALID | 516cae9 |
| ctx-1m | not VALID (run failed) | 87b1b97 |
| d-dp4-kv2048 | VALID | c0f1d60 |
| a-tp4-kv2048 | VALID | 420a716 |

The 18:45 UTC start limit was lifted during the session. Extra runs use TOMLs kept outside the repo; each run folder has its copy in `config/`.

## c-dp4-ep: n-gram tables and host RAM

The one message found in `server.log` about the shared tables (line 111):

```text
(Worker_DP0_EP0 pid=10828) WARNING 12-05 16:52:28 [engram.py:788] Engram mbind(MPOL_LOCAL) failed; /dev/shm tables follow the process memory policy: Operation not permitted
```

The resolved Engram configuration in the same log has `dp_shared_memory=True`, `embedding_across_dp=False`, `cpu_offload=True`. No message confirming the sharing was found.

Host RAM (`system/host.csv`, /proc/meminfo, kB): MemTotal 1584901948; MemAvailable 1502567284 at the first sample, 1457782984 when the server was healthy, minimum 1040353992 at 16:54:26 UTC, which falls in the flashinfer JIT build of the first server start. Cgroup columns are empty (cgroup v1).

## First calibration

`c-dp4-ep`: 182.0 s (`metrics/phases.csv`). The first server start took 699 s (`logs/runs.log`), with flashinfer JIT builds in its `server.log`.

## KV blocks (`metrics/metrics_at_start.txt`, `vllm:cache_config_info`)

| run | engines | num_gpu_blocks | block_size | effective_attention_block_size | kv_cache_size_tokens |
| --- | --- | --- | --- | --- | --- |
| c-dp4-ep | 4 | 9876 per engine | 2048 | 2112 | 842752 per engine |
| d-dp4 | 4 | 9864 per engine | 2048 | 2112 | 841728 per engine |
| a-tp4 | 1 | 9659 per engine | 1088 | 1088 | 2825947 per engine |

## Per level (`summary/summary.csv`)

| run | prompts, in/out | clients | TTFT p50 / p95 ms | TPOT p50 ms | output tok/s | kv_cache_usage_perc_peak | num_preemptions_delta |
| --- | --- | --- | --- | --- | --- | --- | --- |
| c-dp4-ep | ultrachat 512/256 | 16 | 177 / 593 | 7.5 | 1910 | 0.0146 | 0 |
| c-dp4-ep | ultrachat 512/256 | 64 | 304 / 476 | 11.0 | 5320 | 0.0486 | 0 |
| c-dp4-ep | ultrachat 512/256 | 256 | 366 / 562 | 19.2 | 12433 | 0.1629 | 0 |
| c-dp4-ep | ultrachat 512/256 | 512 | 353 / 446 | 29.1 | 16912 | 0.3160 | 0 |
| b-tp4-ep | ultrachat 512/256 | 16 | 120 / 222 | 5.9 | 2539 | 0.0099 | 0 |
| b-tp4-ep | ultrachat 512/256 | 64 | 283 / 384 | 9.2 | 6257 | 0.0395 | 0 |
| b-tp4-ep | ultrachat 512/256 | 256 | 401 / 499 | 18.2 | 13051 | 0.1581 | 0 |
| b-tp4-ep | ultrachat 512/256 | 512 | 423 / 525 | 30.8 | 15883 | 0.3162 | 0 |
| c-dp4-ep-filler | filler 512/256 | 64 | 339 / 606 | 10.5 | 5507 | 0.0486 | 0 |
| c-dp4-ep-filler | filler 512/256 | 256 | 350 / 446 | 18.5 | 12905 | 0.1605 | 0 |
| a-tp4 | ultrachat 512/256 | 16 | 123 / 879 | 5.6 | 2421 | 0.0099 | 0 |
| a-tp4 | ultrachat 512/256 | 64 | 285 / 383 | 8.5 | 6693 | 0.0398 | 0 |
| a-tp4 | ultrachat 512/256 | 256 | 401 / 490 | 17.6 | 13369 | 0.1590 | 0 |
| a-tp4 | ultrachat 512/256 | 512 | 412 / 428 | 29.8 | 16313 | 0.3181 | 0 |
| d-dp4 | ultrachat 512/256 | 16 | 122 / 524 | 7.5 | 1933 | 0.0122 | 0 |
| d-dp4 | ultrachat 512/256 | 64 | 302 / 417 | 10.6 | 5426 | 0.0511 | 0 |
| d-dp4 | ultrachat 512/256 | 256 | 383 / 568 | 18.3 | 12941 | 0.1631 | 0 |
| d-dp4 | ultrachat 512/256 | 512 | 380 / 478 | 28.3 | 17284 | 0.3189 | 0 |
| f-uniform | ultrachat 512/256 | 16 | 140 / 531 | 9.4 | 1609 | 0.0146 | 0 |
| f-uniform | ultrachat 512/256 | 64 | 293 / 394 | 13.3 | 4444 | 0.0462 | 0 |
| f-uniform | ultrachat 512/256 | 256 | 352 / 441 | 20.2 | 11932 | 0.1630 | 0 |
| e-eplb | ultrachat 512/256 | 16 | 176 / 557 | 7.9 | 1804 | 0.0150 | 0 |
| e-eplb | ultrachat 512/256 | 64 | 292 / 467 | 11.3 | 5209 | 0.0474 | 0 |
| e-eplb | ultrachat 512/256 | 256 | 358 / 453 | 19.6 | 12198 | 0.1670 | 0 |
| a-tp4-256-r2 | ultrachat 512/256 | 256 | 393 / 488 | 17.8 | 13430 | 0.1590 | 0 |
| c-dp4-ep-256-r2 | ultrachat 512/256 | 256 | 355 / 450 | 19.0 | 12667 | 0.1629 | 0 |
| d-dp4-kv | ultrachat 1024/1024 | 1024 | 574 / 1182 | 37.9 | 26648 | 0.6231 | 0 |
| e-eplb-kv | ultrachat 1024/1024 | 1024 | 533 / 1137 | 39.6 | 25524 | 0.6381 | 0 |
| ctx-128k | filler 131072/256 | 1 | 1903 / 1930 | 3.6 | 88 | 0.0133 | 0 |
| d-dp4-kv2048 | ultrachat 1024/1024 | 2048 | 7450 / 40647 | 54.8 | 27675 | 0.9992 | 0 |
| a-tp4-kv2048 | ultrachat 1024/1024 | 2048 | 76652 / 78873 | 80.7 | 14678 | 1.0000 | 398 |

Each configuration was measured once unless a repeat (`-r2`) is listed. A single-level repeat numbers its requests from 1, so its prompts differ from those of level 256 in the sweep.

## Routing runs

- `routing-filler`: ROUTING OK, 2002 rows, 2002 with no error and shape_ok 1; every level complete; block_size 1088, effective_attention_block_size 1088, mamba_block_size 64.
- `routing-ultrachat`: ROUTING OK, 2002 rows, 2002 with no error and shape_ok 1; every level complete; block_size 1088, effective_attention_block_size 1088, mamba_block_size 64.
- `routing-magicoder`: ROUTING OK, 2002 rows, 2002 with no error and shape_ok 1; every level complete; block_size 1088, effective_attention_block_size 1088, mamba_block_size 64.

Whether the chat template keeps the request id inside the first block was not checked separately.

## prompts.jsonl

- `a-tp4`: f7960b6edcaf9963514e8e1377f41a0f45814e419603e657104bac59ea131c11
- `b-tp4-ep`: f7960b6edcaf9963514e8e1377f41a0f45814e419603e657104bac59ea131c11
- `c-dp4-ep`: f7960b6edcaf9963514e8e1377f41a0f45814e419603e657104bac59ea131c11
- `d-dp4`: f7960b6edcaf9963514e8e1377f41a0f45814e419603e657104bac59ea131c11

The four are the same. `f-uniform` and `e-eplb` have no level 512, so their whole files differ; the rows of each level, compared with `a-tp4` and `c-dp4-ep`:

- 64 clients (lines 259-1284): same in all four, 43e11552651079a97c826675ecbfd7fcbc5af3535f15b565bb1ba26e74c88503
- 256 clients (lines 1285-5382): same in all four, 8a4d8e3cc463b9337c69ad1456df7b9ad6deaac04c5b0037a032d905d59eb690

## MTP

Off: in the 18 finished runs checked, `server.log` has `speculative_config=None` and never mentions MTP.

## Observations from the extra runs

- `d-dp4-kv2048` and `a-tp4-kv2048` have the same prompts file and lengths (1024/1024, 2048 clients). KV peak reached 0.999 on DP4 with no preemption and 1.000 on TP4 with preemptions. They differ in parallelism, max-num-seqs per engine, max-num-batched-tokens and block size; the cause was not isolated.
- Expert balance, `balancedness` lines of `server.log` with avg_tokens > 0 (whole log):
  - `e-eplb`: 13194 lines, mean 0.815
  - `e-eplb-kv`: 5134 lines, mean 0.853
- `ctx-128k`: 131072-token prompts on TP4, 1 client, TTFT p50 1903 ms. `ctx-1m` sent no measured request (see BROKE.md), so 1M was not tested. Answer quality is not measured.

## Things that could matter when reading the data

- While some runs were going, light analysis of finished logs and datasets ran on the pod, and `/metrics` was read by hand during the 2048-client runs; this adds a little host CPU load and a few requests to `server.log`.
- git ran an automatic repack after the `routing-magicoder` commit, while the `e-eplb` server was starting; it ended before the load. Automatic gc was then turned off in the local git config.

## BROKE.md


### 2026-12-05T16:43:14Z git commit: no author identity
Command: git commit -am "runtime.env: point vllm paths at the image"
Error: "Author identity unknown ... fatal: unable to auto-detect email address (got 'root@273d87b0b5c8.(none)')"
Versions: git version 2.43.0, repo at af865c5.
Fix: repository-local git config user.name and user.email, copied from the author of the existing commits.

### 2026-12-05T16:43:29Z install.sh is not executable
Command: serving/install.sh --dcgm --setup-dir results/2026-12-05-fv9k6ehq3s7ak1/setup --nccl-tests (the README's form)
Error: "/bin/bash: line 1: serving/install.sh: Permission denied"
Versions: GNU bash, version 5.2.21(1)-release (x86_64-pc-linux-gnu), repo at 8f63884; file mode in git 100644.
Fix: run it as "bash serving/install.sh ..." (the file mode is not changed).

### 2026-12-05T17:11:50Z c-dp4-ep: raw files larger than GitHub accepts
Not an error message yet: seen during the run, before the first results push. system/host.csv was 885082005 bytes at 17:11Z; GitHub blocks files over 100 MiB (https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).
Versions: git version 2.43.0, repo at 8f63884.
Fix: before git add, every file over 95 MB in a run folder is compressed with "gzip -k" to <file>.gz (lossless; the original stays on the pod) and only the .gz is committed; the original is listed in .git/info/exclude (local, not tracked). Restore with "gunzip <file>.gz".

### 2026-12-05T19:14:46Z ctx-1m: filler calibration overshoots the model's context limit (run not VALID)
Command: bench/run/run.py --config ~/rad/ctx-1m.toml (a-tp4 with --max-model-len 1048576, filler, 1 client, target_prompt_tokens 1048320)
Error: "calibration request REQ-900001 failed: HTTP 400 ... This model's maximum context length is 1048576 tokens. However, your prompt contains 1153148 input tokens" (runs.log: "RunError: load exited with 1; see logs/load.log")
Cause: calibrate() in bench/run/load.py first adds one filler word per missing token (31 tokens at 0 words, so 1048289 words); that made 1153148 tokens.
Versions: vllm 0.1.dev26393+gf247de72b, repo at 516cae9.
Fix: no code change. Rerun with a target whose first guess stays under the limit (ctx-950k, target_prompt_tokens 950000).

Note added later: ctx-950k was prepared but not run; its place in the queue went to d-dp4-preempt.

## Addendum: runs finished after the report above

| run | result | commit | clients | in/out | TTFT p50 / p95 ms | TPOT p50 ms | output tok/s | kv peak | preemptions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| d-dp4-preempt | VALID | 5fedef0 | 2048 | 256/1792 | 1968 / 71119 | 41.7 | 38115 | 0.9992 | 0 |
| a-tp4-256-mtp | VALID | 4f7907f | 256 | 512/256 | 292 / 311 | 30.1 | 8193 | 0.2972 | 0 |

MTP (`--speculative-config {"method":"mtp","num_speculative_tokens":1}`, TP4, 256 clients) against `a-tp4` and `a-tp4-256-r2` at 256 clients (13369 and 13430 tok/s, TPOT p50 17.6 and 17.8 ms): lower throughput and higher TPOT here, measured once; the cause was not studied. Draft tokens 584874, accepted 461923 (79.0%), from the first to the last sample of metrics/metrics.csv.

### KV blocks per running request (kv_cache_usage_perc x num_gpu_blocks / running, median of samples)

| run | attention block (server.log) | prompt + output | blocks per running request | preemptions |
| --- | --- | --- | --- | --- |
| d-dp4 | 2112 | 512+256 | 24.01 | 0 |
| d-dp4-kv2048 | 2112 | 1024+1024 | 24.01 | 0 |
| d-dp4-preempt | 2112 | 256+1792 | 24.01 | 0 |
| a-tp4 | 1088 | 512+256 | 6.00 | 0 |
| a-tp4-kv2048 | 1088 | 1024+1024 | 7.00 | 398 |

Reading (inferred from these numbers, not isolated by a test): with an attention block of 2112 tokens a request of at most 2048 tokens gets all its blocks when admitted and never needs another, so the DP4 runs had nothing to preempt for; with 1088 a 1024+1024 request needs one more block during generation. A DP4 run whose requests cross 2112 tokens (a larger --max-model-len) would test this. d-dp4-preempt was meant to force preemption and did not.

ctx-950k was not run.

## d-dp4-preempt2 (stopped on purpose, not VALID, no summary)

DP4, --max-model-len 4096, filler 1024 in / 2048 out, 2048 clients, 512 seqs per rank. Stopped by SIGTERM at 20:16:40 UTC because of pod credit. From `runs/d-dp4-preempt2/metrics/metrics.csv`: vllm:num_preemptions_total reached 232 (sum of 4 engines) at the last sample 20:16:39 UTC, first above zero at 20:16:00 UTC; kv_cache_usage_perc peak 1.0000. So DP4 does preempt when requests can grow past one attention block, which fits the reading above; it is not a controlled one-variable comparison (prompt set, output length and max-model-len all changed).

## Corrections (2026-12-07)

The tables above stay as they were written; these notes correct them.

- **num_gpu_blocks with data parallel.** The KV blocks table gives `num_gpu_blocks` of
  `/metrics` "per engine". With data parallel, `/metrics` reports the sum over the four engines
  (vLLM f31448d,
  [`vllm/v1/engine/core_client.py:914-917`](https://github.com/vllm-project/vllm/blob/f31448d/vllm/v1/engine/core_client.py#L914-L917)).
  Per engine it is 2469 in `c-dp4-ep` (9876 / 4), 2466 in `d-dp4` (9864 / 4) and 2415 in
  `d-dp4-kv2048` and `d-dp4-preempt` (9660 / 4): `kv_blocks_local` in each run's
  `summary/server_config.csv`, from "Extended KV cache to <n> blocks" in `logs/server.log`.
- **"24.01 blocks per running request".** That table multiplies one engine's
  `kv_cache_usage_perc` by the blocks of all four engines. A running request holds 6 pages,
  summed over the 6 KV cache groups (`kv_group_sizes` 2048, 2048, 2048, 2048, 4, 2112 in
  `summary/server_config.csv`): the median of `kv_pages_per_running_all_groups` is 6 on every
  engine and level of `d-dp4`, `d-dp4-kv2048` and `d-dp4-preempt`
  (`summary/server_phases.csv`).
- **Source references.** The pod ran vLLM `0.1.dev26393+gf247de72b` (`config/vllm_version.py`
  of every run). Commit f247de72 is not in the public vLLM repository, so the links to vLLM
  source in this report and in `bench/analyze/` point to f31448d, the nearest public commit;
  for this pod a link holds only where a log line or metric of the run shows the same. The
  `[file.py:line]` tags inside quoted `server.log` lines are lines of f247de72.
