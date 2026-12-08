# bench/analyze

Turns one finished run into numbers. Every script reads the raw files of one run directory
and writes one table into that run's `summary/`. No script draws, and none gives a verdict:
the numbers stand next to the values they come from, and reading them is the reader's job.

## How it runs

`bench/run/run.py` calls everything here by itself, after the server has stopped:

1. `summarize.py`, then `validate.py`: the run's `summary/summary.csv` and
   `summary/VALIDATION.txt` (VALID or INVALID). A routing run skips these two.
2. The analyses in `ANALYSES` (top of `run.py`), one process each, for every kind of run:
   `starved_steps`, `gpu_symmetry`, `nvlink_bytes_per_token`, `energy_per_token`,
   `server_phases`, `client_turnaround`, `cpu`, `eplb`, `routing`, `server_config`,
   `profiler_summary`. Each logs into `logs/<name>.log`. A failed
   analysis leaves a line in `logs/runs.log` and changes neither VALID nor the routing check.

To run one analysis by hand on a saved run:

```sh
python3 bench/analyze/<name>.py --run-dir results/<pod>/runs/<run> [--out FILE]
```

Without `--out` it writes `summary/<name>.csv` of the run. An existing file is never
overwritten, so give `--out` to write somewhere else. An analysis that finds nothing to
compute (no EPLB lines, no routing files, no load phase) writes no file and prints one line
`nema podataka: <reason>` into its log.

Any CSV of a run may be gzip-compressed as `<name>.csv.gz`; the analyses read both
(`summarize.py` and `validate.py` read plain CSV only).

## Files

| file | reads | writes |
| --- | --- | --- |
| `runfiles.py` | shared reader, used by every analysis | nothing |
| `summarize.py` | `metrics/requests.csv`, `phases.csv`, `metrics.csv` | `summary/summary.csv` |
| `validate.py` | the same, `config/calibration.csv`, `summary.csv` | `summary/VALIDATION.txt` |
| `starved_steps.py` | `metrics/metrics.csv`, `requests.csv`, `config/server_argv.txt` | `summary/starved_steps.csv` |
| `gpu_symmetry.py` | `system/dcgm.csv`, `system/nvsmi.csv`, `metrics/phases.csv` | `summary/gpu_symmetry.csv` |
| `nvlink_bytes_per_token.py` | `system/nvlink.csv`, `metrics/metrics.csv`, `phases.csv` | `summary/nvlink_bytes_per_token.csv` |
| `energy_per_token.py` | `system/dcgm.csv` (or `nvsmi.csv`), `metrics/metrics.csv`, `requests.csv`, `phases.csv` | `summary/energy_per_token.csv` |
| `server_phases.py` | `metrics/metrics.csv`, `metrics_at_start.txt`, `phases.csv`, `requests.csv` | `summary/server_phases.csv`, `summary/first_wave.csv` |
| `client_turnaround.py` | `metrics/requests.csv` | `summary/client_turnaround.csv` |
| `cpu.py` | `system/host.csv`, `metrics/phases.csv`, `logs/server.log` | `summary/cpu.csv` |
| `eplb.py` | `logs/server.log`, `metrics/phases.csv` | `summary/eplb.csv` (EPLB runs) |
| `routing.py` | `metrics/routing.csv`, `metrics/routing/*.npy.gz`, `config/model_config.json`, `logs/server.log` | `summary/routing.csv` (routing runs) |
| `server_config.py` | `logs/server.log`, `metrics/metrics_at_start.txt`, `config/` | `summary/server_config.csv` |
| `profiler_summary.py` | `profile/traces/*.pt.trace.json.gz`, `config/server_argv.txt`, `profile/metrics/requests.csv`, `metrics/requests.csv` | `summary/profiler_summary.csv`, `summary/profiler_steps.csv`, `summary/profiler_pairs.csv`, `summary/profiler_timeline.csv` (profiled runs) |

## Questions and answers

Which question each script answers, and where to read the answer.

### runfiles.py

| question | answer |
| --- | --- |
| Is this file plain or gzipped? | `find` returns whichever of `<name>` and `<name>.gz` exists. |
| What did the sampler write above the table? | `read_header`: the leading `# key: value` lines. |
| How do I read a long table (`wall_ts, metric, labels, value`)? | `read_long`, then `grouped` to sum label sets per engine or GPU. |
| What was a value at time t? | `last_at`: the last sample at or before t. |
| Over which bounds is a counter's change taken in a phase? | `counter_windows`: phases end to end; a load or calibration phase ends at the sampler's edge tick, an idle phase at the next phase's start. |
| How much did a counter grow between a and b? | `change`: last value at or before b minus last value at or before a. |
| Where are the phases of the run? | `read_phases`: `metrics/phases.csv` on the wall clock. |
| Which window counts as steady for a level? | `steady_windows`: the same window as `summarize.py`. |
| Which flags did the server get? | `server_argv`, `flag`: from `config/server_argv.txt`. |

### summarize.py

| question | answer |
| --- | --- |
| What latency did the client see per level? | TTFT p50/p95 and TPOT p50/p95 over the steady requests. |
| Does leaving out requests that ended after the last dispatch change it? | The same over the sent set (`_sent`), with `n_steady` and `n_sent`. |
| How many tokens per second did the server generate? | `agg_tok_s`, from `vllm:generation_tokens_total` in the steady window. |
| How full did the KV cache get, and how long was the queue? | KV usage, running and waiting peaks over the load phase. |
| Did the server preempt requests? | `num_preemptions_delta` per level. |
| How long did a request's longest pause between two content chunks last? | `max_gap_ms_p50`, `max_gap_ms_p95` over the steady requests' `max_gap_ms`. |

### validate.py

| question | answer |
| --- | --- |
| Can the numbers of this run be trusted? | VALID or INVALID with every failed check. |
| Did every request succeed and stop at max_tokens? | Checks 1 and 2. |
| Did every prompt have the target length? | Check 3. |
| Did the client really keep C requests in flight? | Check 4, with the mean reported per level. |
| Do the /metrics samples cover every phase without gaps? | Checks 5, 7, 8 and 11. |

### starved_steps.py

| question | answer |
| --- | --- |
| Can the steps be counted on this run? | Not with more than one API server: one `steps_not_reported` row says why, and no step rows follow. |
| How many steps did each engine run in a level? | `steps`. |
| How many steps scheduled only a few tokens? | `steps_le_<edge>` for every histogram edge, and `share_le_128`. |
| Are big steps (many tokens) common? | The same rows at the high edges. |
| Is every scheduled token counted once as prompt or output? | `identity_difference` at the end of the run (only a record with prefix caching or preemptions). |
| Which limits did the scheduler have? | `--max-num-batched-tokens`, `--max-num-seqs`, PP size and API server count beside the rows. |

### gpu_symmetry.py

| question | answer |
| --- | --- |
| Did all GPUs do the same work in a phase? | Median, min and max of every DCGM and nvidia-smi quantity per GPU. |
| Did one card draw more power or run hotter? | The power and temperature rows side by side. |
| Was a clock slowed, and why? | `share_active` per `clocks_event_reasons.<reason>`, `share_nonzero` of DCGM field 112. |
| How much memory stays used when the card is idle? | `last` of `fb_used` and `memory.used` in an idle phase. |

### nvlink_bytes_per_token.py

| question | answer |
| --- | --- |
| How much NVLink traffic did each GPU send and receive in a phase? | `delta_kib` per counter (data and raw, TX and RX). |
| How many bytes cross NVLink per processed token? | `bytes_per_token` = `delta_kib` x 1024 / `tokens_delta`: the numerator is one GPU, the denominator the tokens of all engines; with MTP the rejected draft tokens are not in it. |
| Do the token counts agree? | `tokens_delta` beside `tokens_delta_prompt_plus_generation`. |
| Does what the GPUs send add up to what they receive? | Rows with gpu `all`: each counter summed over the GPUs. |

### energy_per_token.py

| question | answer |
| --- | --- |
| How much power did the GPUs draw under load? | `power_w_mean` per GPU and for `all`, in each level's steady window (`window` = `steady`). |
| How much GPU energy does one output token cost? | `j_per_output_token` = `energy_j` / `output_tokens`, with `energy_j` = `power_w_mean` x `window_s`. GPU board power only. |
| Is the token rate the one summary.csv shows? | `output_tok_s` over the same polls as `agg_tok_s`. |
| What do the cards draw with no load? | Rows with `window` = `idle`, one per idle phase. |

### server_phases.py

| question | answer |
| --- | --- |
| Where did a request spend its time on the server? | `request_<queue/prefill/decode/inference>_time`: mean and histogram per engine, per phase and per level (`load+idle`, which holds the requests that finish in the idle phase). |
| How many KV pages does one running request hold? | `kv_pages_per_running_all_groups`, summed over all KV cache groups, with the engine's own block count; median per phase and per tenth of it, per engine and over all engines (`all`). |
| How many KV blocks does an engine have? | `kv_blocks`: `local` from `logs/server.log`, `metrics` from `/metrics` (the sum over engines with data parallel). |
| Does that grow during the phase? | The same rows per tenth, `median_d1` to `median_d10`. |
| How many draft tokens were accepted? | `spec_decode_*`, `acceptance_rate`, `mean_acceptance_length` (runs with a speculative config). |
| When in the phase did the queue peak, and did it drain? | `waiting`: peak, peak time, samples above 0, last time above 0. |
| How fast did the client start its first wave (seq < C, warmup included)? | `first_c_send_span_s`. |
| When did preemptions happen, and how full was the KV cache then? | `preemptions` per engine and summed over engines (`all`): first rise, delta per third and per tenth of the phase (`delta_d1` to `delta_d10`), `kv_at_rise_*` of the same engine. |
| What happened in a load phase a stopped run left open? | The phase from the level's first send to the last `metrics.csv` sample, marked `window`, `interrupted`, `1`; it has no idle phase and no `load+idle`. |
| How many requests were preempted 0, 1, … 5 times? | `request_num_preemptions` per level (`load+idle`), or `not_reconstructed` with the reason. |
| When did the preemption counter last rise? | `preemptions` `last_rise_at_s`, from the phase start, as `first_rise_at_s`. |
| When did the most requests run, and what was the queue, KV usage and preemption count then? | `running` per engine and `all` (load phases): `peak`, `peak_at_s` from the phase start, `waiting_at_peak`, `preemptions_at_peak` (since the phase start), `kv_at_peak` (per engine). |
| How many requests ran and waited through a load phase, typically? | `running` and `waiting` `median` per engine and `all` (load phases), over the phase's samples. |
| How did each worker's first request of a level fare, sample by sample? | `first_wave.csv`, rows with `t_s` (seconds from the level's first send, to the end of the load phase): `first_tokens` (first requests with a first token by then), `running` and `waiting` per engine and `all`, `kv_cache_usage` per engine and its `mean` over engines (`all`), `preemptions` since the first send. |
| How fast was the first wave sent, where did its TTFTs split, and when did the first request end? | `first_wave.csv`, `first_wave`: `send_span_s`, the largest step of the sorted TTFTs (`ttft_jump_rank`, `ttft_before_jump_s`, `ttft_after_jump_s`), the last first token before it and the first after it (`first_token_before_jump_s`, `first_token_after_jump_s`, from the first send), `ttft_max_s`, `first_end_s`. A stopped run whose `requests.csv` lacks some first requests has `not_computed` with the reason instead. |
| How long did the server stay in one state? | `first_wave.csv`, `plateau`: the longest run of samples with the same running on every engine and the same waiting summed; its start, end, samples, running, waiting and KV usage. |

### client_turnaround.py

| question | answer |
| --- | --- |
| Does the server really get C requests at once? | The gap between a worker's request end and its next send, per level. |
| How long is that gap? | min, median, p95 and max in ms. |
| How often is it long? | `pairs_gt_1ms`, `pairs_gt_10ms`. |
| How long after its last content does a request end? | `tail_*`: median, p99, max and count above 10 ms of t_end − t_last_content. |

### cpu.py

| question | answer |
| --- | --- |
| How many CPU cores did the server and the client use in a phase? | Rows with pid `all` per label. |
| Which process used them? | Rows per process, with its role from `logs/server.log` (EngineCore, Worker, API server). |
| Is one thread at a full core? | Rows per thread; cores are over the ticks at the window bounds. |
| Which process or thread was born inside the phase? | `first_sample_s`: it counts from 0. |

### eplb.py

| question | answer |
| --- | --- |
| How even was the expert load across EP ranks? | `balancedness` (avg/max tokens per rank; 1 is even): n, mean, min, max per phase. |
| How much more did the busiest rank get than the mean rank, per step? | `max_over_mean_mean`, `max_over_mean_max` (max/avg tokens per step) per phase. |
| Did EPLB move experts? | `rearrange_<start/end/skipped>` per phase; the profiling run's dummy rearrangement apart, as `_profile`. |

### routing.py

| question | answer |
| --- | --- |
| Are some experts chosen much more often than others? | `max_over_mean` per layer, and its median, min and max over layers. |
| Are some experts never chosen? | `zero_experts`. |
| How much of the routing goes to the most popular experts? | `top<k>_share`. |
| Does one request keep choosing the same experts? | `concentration` and `distinct` per request and layer. |
| Does the prompt route differently from the generated tokens? | The same rows for part `prompt` and part `gen`. |
| How much of the routing goes to the experts of one EP rank? | `ep_rank<k>_share` per layer and over all layers, and the largest one (layer `max`); linear placement from `logs/server.log`. |
| How much more does the busiest EP rank get than the mean rank? | `ep_rank_max_over_mean` per layer, over all layers summed (layer `all`), and the median, min and max over layers. |
| Which expert is the most chosen in a layer? | `top_expert` per layer. |

### server_config.py

| question | answer |
| --- | --- |
| Which MoE kernel and dispatch did the server use? | `moe_kernel`, `moe_dispatch`. |
| Which all-reduce backends, per process group, and is all-reduce fused with RMSNorm? | `allreduce:<group>`, `custom_fusions`, `fuse_allreduce_rms`. |
| How is the KV cache laid out? | `kv_group_sizes`, `attention_block_tokens`, `kv_blocks_local`, `kv_blocks_metrics`, `kv_cache_tokens`. |
| How much memory does the model take per GPU? | `model_memory_gib` ("Model loading took"), `actual_usage_gib` ("Actual usage is ... for consumed memory"). |
| How many requests of full length fit in the KV cache, by vLLM's count? | `max_concurrency`. |
| By how much was the mamba page padded to equal the attention page? | `mamba_page_padding_percent` ("Padding mamba page size by <X>%"), per worker. |
| How are CUDA graphs set up? | `compilation_mode`, `cudagraph_mode`, `use_breakable_cudagraph`, `max_cudagraph_capture_size`, `max_decode_cudagraph_capture_requests`, `auto_enable_breakable_cudagraph`, `capture_size_deprecated`. |
| On which line of the log is it? | `source`: the line as `grep -n` counts it. |
| Did EPLB rearrange? | `eplb_rearranging*`, `eplb_rearranged*` line counts. |
| What did the harness set? | `env:<KEY>`, `load:<key>`, `prompts_sha256`. |

### profiler_summary.py

| question | answer |
| --- | --- |
| Where does a step's GPU time go? | `<class>_ms` per rank: collective, moe_gemm, moe_other, attention, other; `busy_ms`, `idle_in_steps_ms`, `gap_between_steps_ms`. |
| Which kernels are in a class? | `top_<class>_<i>`. |
| Does a rank without prefill wait in a collective for one with prefill? | `profiler_steps.csv`: the steps of all ranks matched by start (`pair`), with tokens and each collective's start, end, time, `<name>_lead_ms` (how much earlier this rank's kernels started than the last rank's) and `<name>_last_n` (how often it started last). |
| Was the GPU without a kernel because the CPU launched the next one late? | `profiler_steps.csv`: `busy_ms`, `idle_ms`, `gaps`, `longest_gap_us`, and `gaps_launched_late`, `gaps_launched_late_ms` (holes whose next kernel's launch call began after the hole did), over those holes `late_gap_median_us` and `late_call_to_kernel_median_us` (launch call start to kernel start; `call_to_kernel_median_us` over every kernel), and the late hole closest to the median length, `typical_gap_*`: the kernel before it, the launch call and the kernel after it. |
| Did a step run as a CUDA graph, and how long did its CPU side take? | `profiler_steps.csv`: `graph_launches`, `graph_kernels`, `kernel_launches` (all four launch calls), `cpu_dur_ms`, `cpu_start_rel_ms`, `cpu_end_rel_ms`, and `kernel_sum_ms` beside `gpu_dur_ms`. |
| How long are the steps where one rank has more tokens than the largest captured graph? | Rank `all`: `pairs_tokens_le_<S>` and `pairs_tokens_gt_<S>`, n and `gpu_dur_ms` range. |
| How many steps have prefill on 0, 1, ... ranks? | Rank `all`: `pairs_prefill_ranks_<k>`. |
| How long was each step against the most tokens on one rank? | `profiler_pairs.csv`: per complete pair `tokens_max`, `prefill_ranks`, `gpu_dur_ms_max`, and `graph_ranks` (ranks whose CPU annotation launched a CUDA graph). |
| What did each rank do, interval by interval, in the steps over the capture limit? | `profiler_timeline.csv`: those pairs and the pair before each, per rank a `gpu` row (collective, compute, launched late, no kernel) and a `cpu` row (the step, each launch call). Not tracked in git (`.gitignore`, about 10 MB a run): run `profiler_summary.py` again to draw `step-timeline`. |
| Are a request's pauses longer with the profiler on? | Rank `requests`: `max_gap_ms` and `median_gap_ms` of the profile load against the sweep at the same level, with the requests' output lengths. |

## What is not verified

- The pod ran vLLM `f247de72`; the meaning of metrics and log lines is cited from `f31448d`,
  a public commit, in each script's docstring.
- `routing.py`: the order of positions in the routed-experts array is verified on `f31448d`
  only.
- `eplb.py`: the format of vLLM's log time is unverified; a line is matched to a phase
  within one second.
