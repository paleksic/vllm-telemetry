# vllm-telemetry

Measure a vLLM server on a GPU pod and record what happens during the run, from
client latency and server metrics to GPU, host and NVLink telemetry.

One TOML file describes the experiment. One command runs the load, collects the
measurements and checks the results.

## What one run records

| Layer | Source | File |
| --- | --- | --- |
| Client | Streaming requests: TTFT, TPOT, end-to-end latency, tokens | `metrics/requests.csv` |
| Server | vLLM `/metrics`: KV cache, running, waiting, preemptions | `metrics/metrics.csv` |
| GPU | `nvidia-smi` and DCGM per GPU, NVLink per link | `system/{nvsmi,dcgm,nvlink}.csv` |
| Host | CPU, memory, cgroup, processes and threads | `system/host.csv` |
| Server setup | Flags, selected env of server and workers, model config, KV blocks | `config/` |
| Pod setup | Topology, NVLink status, power limits, versions, NCCL all-reduce | Pod `setup/` |
| Profile | vLLM torch profiler, captured after the measured sweep | `profile/traces/` |

All samples carry wall-clock time computed from one anchor taken by `run.py`; the
samplers also take a sample at each phase edge.

The run also produces a per-concurrency summary in `summary/summary.csv` and a
validation report in `summary/VALIDATION.txt`.

## Requirements

- A Linux pod with NVIDIA GPUs and a volume at `/workspace`. The path is set in
  `serving/runtime.env`.
- `uv` and Python 3.12.
- If the model needs a Hugging Face token, export `HF_TOKEN` in the shell before
  `install.sh`. A run records it as `<redacted>`.
- `git`, `make` and the CUDA toolkit (`nvcc`) for `--nccl-tests`. `--dcgm`
  installs DCGM itself.

## Quick start

Clone the repository and prepare the harness environment.

```bash
git clone https://github.com/paleksic/vllm-telemetry.git
cd vllm-telemetry
uv sync
```

`uv sync` also installs the data group (`pyarrow`, `numpy`).

Install vLLM from pip, or take the one in the container image, as `vllm_source` in
`serving/runtime.env` says; download the pinned model revision and dataset files, record
the machine, and run NCCL all-reduce tests on the idle GPUs.

```bash
P=/workspace/results/$(date +%F)-pod1

serving/install.sh --dcgm --setup-dir "$P/setup" --nccl-tests
```

Save the example below as `my-run.toml`, then start the run.

```bash
.venv/bin/python bench/run/run.py --config my-run.toml --pod-dir "$P"
```

The driver starts the samplers and server, sends the load, stops the processes
and writes the summary and validation report. It exits with status 0 when the run
completes and validation returns `VALID`.

## Run configuration

Save one TOML file per run. The driver copies it into the run's `config/`
directory. This example uses two GPUs.

```toml
name = "tp2-c1-64"

[server]
port = 8000
env = []
flags = ["--tensor-parallel-size", "2", "--max-model-len", "8192"]

[load]
levels = [1, 4, 16, 64]
per_client = 16
warmup = 2
idle_s = 10
max_tokens = 256
target_prompt_tokens = 512

[measure]
sources = ["host", "nvsmi", "dcgm", "nvlink"]
interval_s = 1
nccl_log = false
profile = false
```

`[server]` has one optional key:

- `health_timeout_s`, default 600: how many seconds the server start waits for `/health`. Raise
  it for a server that takes longer to start, such as a large MoE model with
  `--data-parallel-size 4`. A server that is not healthy in time is stopped and the run fails.
  vLLM has its own wait for the engine cores,
  [`VLLM_ENGINE_READY_TIMEOUT_S`](https://github.com/vllm-project/vllm/blob/f31448d/vllm/envs.py#L834-L838),
  default 600 s, so a slow-starting server needs both. In `[server]`, with any other variables
  kept in `env`:

  ```toml
  health_timeout_s = 1800
  env = ["VLLM_ENGINE_READY_TIMEOUT_S=1800"]
  ```

`[load]` has two optional keys:

- `prompt_set`, default `"filler"`: the text after each request's `REQ-` id. `"filler"`
  repeats a word list; `"ultrachat"` and `"magicoder"` take rows of the dataset files that
  `install.sh` downloads, at the revisions in `serving/runtime.env`.
- `mode`, default `"stream"`: `"stream"` times streaming requests; `"routing"` records which
  experts every token went to and measures no timing (see [Routing runs](#routing-runs)).

For each concurrency level `C`, the client sends `warmup` warm-up requests and
`C × per_client` measured requests. The prompt length is calibrated using the
server's reported token count. The requested output length is `max_tokens`.

The `/metrics` sampler always runs. The `sources` list selects the system
samplers. Set `nccl_log = true` to record the server's NCCL debug logs, or
`profile = true` to capture a short profiled load after the measured sweep.

Before anything starts, the driver checks the whole TOML and lists every problem; a key in
`[server]`, `[load]` or `[measure]` that this section does not describe is an error, not ignored.

Pass secrets through the shell. The driver rejects secret-named variables and
flags, and URLs containing a password, in the server configuration.

## Routing runs

A run with `mode = "routing"` sends the same requests without streaming. It needs
`profile = false` and these two flags in `[server] flags`:
`--enable-return-routed-experts` and `--enable-prefix-caching`. vLLM main at f31448d accepts
the first only for a generate runner and a MoE model, with prefix caching on, and without
adaptive speculative verification, pipeline parallelism, or decode or prefill context
parallelism
([its check](https://github.com/vllm-project/vllm/blob/f31448d/vllm/config/vllm.py#L1305-L1335)).

Each request's array is saved as `metrics/routing/<request_id>.npy.gz`, with one row per
request in `metrics/routing.csv`. No summary or validation report is written. The driver notes
in `logs/runs.log` how many rows there are and how many are good (no error, `shape_ok` 1),
and exits with status 1 if a row is bad, missing or repeated.

Prefix caching does not change the arrays here: every prompt starts with its own request id,
so no prompt shares a first block with another. vLLM main at f31448d
[hashes full blocks only](https://github.com/vllm-project/vllm/blob/f31448d/vllm/v1/core/kv_cache_utils.py#L1056-L1060),
[each hash including the one before it](https://github.com/vllm-project/vllm/blob/f31448d/vllm/v1/core/kv_cache_utils.py#L747-L777),
and a block is [64 tokens by default](https://github.com/vllm-project/vllm/blob/f31448d/vllm/config/cache.py#L185).
A hybrid model can get another attention block size from the
[Mamba page-size alignment](https://github.com/vllm-project/vllm/blob/f31448d/vllm/platforms/interface.py#L987)
([synced to the server](https://github.com/vllm-project/vllm/blob/f31448d/vllm/v1/engine/core_client.py#L919-L923),
[`effective_attention_block_size`](https://github.com/vllm-project/vllm/blob/f31448d/vllm/config/cache.py#L348-L349)),
so check the block size the server reports at startup, not the default: the `block_size` and
`effective_attention_block_size` labels of `vllm:cache_config_info`, saved in
`metrics/metrics_at_start.txt`. With several cache groups
[the hashed unit can be finer](https://github.com/vllm-project/vllm/blob/f31448d/vllm/v1/core/kv_cache_utils.py#L863-L880)
than the reported block. The arrays stay unchanged while the id ends within the first block: a
chat template that puts a system prompt before the user text, or a block too small for the id,
would break it, so check it for the model you serve.

## Multi-GPU runs

Tensor, pipeline, data and expert parallelism are set through vLLM flags and
environment in the TOML. The harness does not measure parallelism as one number;
it records what is needed to see its cost:

- **How the server was started:** the server flags and selected
  communication-related environment variables (NCCL and vLLM all-reduce
  settings, the pipeline layer split) observed in the server and its worker
  processes, including the ones left unset.
- **What each GPU did:** utilization, memory and power per GPU, so an uneven load
  shows up.
- **What the links carried:** NVLink counters per link throughout the run, for
  investigating communication alongside the load and profiler traces.
- **What the links can do:** topology, P2P matrix and an NCCL all-reduce test on
  the idle GPUs, recorded once per pod before any server starts.
- **Optionally:** the server's NCCL debug logs and profiler traces from the
  profiled load.

## Code

```text
serving/
  install.sh       install vLLM from pip or take the image's, as runtime.env says;
                   download the model, record the machine, run NCCL tests
  runtime.env      where vLLM comes from, model and paths
  server.py        start and stop the server, record its setup
bench/
  run/
    run.py         drive one run from a TOML file
    load.py        send the closed-loop streaming load
  sample/
    sample.py      sample /metrics, host, nvidia-smi, DCGM and NVLink
  clock.py         the one clock anchor of a run
  analyze/
    runfiles.py                 read a run's files: CSV or .gz, long tables, phases
    summarize.py                per-level summary.csv
    validate.py                 VALID or INVALID report
    starved_steps.py            engine steps that scheduled few tokens
    gpu_symmetry.py             every GPU's quantities side by side, per phase
    nvlink_bytes_per_token.py   NVLink traffic per processed token
    server_phases.py            /metrics per phase: request times, KV pages, preemptions;
                                each level's first wave against the /metrics samples
    client_turnaround.py        a load worker's pause between two requests
    cpu.py                      CPU cores per process and thread
    eplb.py                     EPLB balancedness and rearrangements
    routing.py                  expert choices per layer (routing runs)
    server_config.py            how the server was set up, from its log and config
    profiler_summary.py         profiled steps by kernel class, collective and launch
```

## Results layout

```text
results/<date>-<pod>/
  setup/                 install, machine record and nccl_tests/
  logs/runs.log          steps and outcomes for each run
  runs/<name>/
    config/              TOML, env.json, server settings and calibration
    metrics/             requests.csv, phases.csv, client_processes.csv and
                         metrics.csv; a routing run has routing.csv and routing/
                         instead of requests.csv
    system/              host and GPU samples, after-stop snapshots
    logs/                program logs and PID files
    summary/             what bench/analyze/ writes: summary.csv, VALIDATION.txt,
                         starved_steps.csv, gpu_symmetry.csv, nvlink_bytes_per_token.csv,
                         server_phases.csv, first_wave.csv, client_turnaround.csv, cpu.csv,
                         server_config.csv, eplb.csv (EPLB runs), routing.csv (routing
                         runs), profiler_summary.csv, profiler_steps.csv,
                         profiler_pairs.csv and profiler_timeline.csv (profiled
                         runs); a routing run has no summary.csv or VALIDATION.txt
    profile/             present when profile = true
```

## How the numbers are defined

- **Load:** closed loop; at level `C`, `C` clients each keep one streaming request in
  flight (`temperature=0`, `ignore_eos`, thinking off, `stream_options.include_usage`).
- **Prompt length:** before the sweep, filler words after a unique `REQ-` id are
  adjusted until the server's `prompt_tokens` equals `target_prompt_tokens`; a dataset row
  after the id is instead cut with the server's tokenizer to that count.
- **Percentiles:** nearest-rank over the steady set.
- **TTFT** is the time from sending a request to the first streaming chunk with
  non-empty content.
- **TPOT** is the time between the first and last content chunks divided by
  `completion_tokens − 1`.
- **Token counts** come from the server's `usage` response.
- **Steady requests** are successful measured requests with `seq >= C` that
  completed by the last dispatch of the level. TTFT and TPOT percentiles use
  this set.
- **`agg_tok_s`** is calculated from the change in the server's
  `vllm:generation_tokens_total` counter over the steady window.

## What VALID means

The validation report checks the recorded run against the configured workload
and the data needed by the summary. Among other checks, it verifies:

- Request counts and IDs, HTTP status, errors, prompt length and measured output
  length.
- Content timestamps and the absence of reasoning chunks in successful measured
  requests.
- The client's time-weighted in-flight request count.
- `/metrics` coverage, phase samples, finite values for summarized metrics and
  failed `/metrics` ticks during load phases.
- Required summary values and at least `max(8, C)` steady requests per level.

`summary/VALIDATION.txt` contains the result and any failed checks.

## Scope

vLLM comes from `serving/runtime.env`: a pinned pip version or the one inside a container
image; a run's `config/env.json` records which. The model revision is pinned there too.

The harness is intended for experiments on GPU pods. Analysis changes are
checked against saved runs.

**Pod verification:** [`results/2026-12-05-fv9k6ehq3s7ak1/`](results/2026-12-05-fv9k6ehq3s7ak1/):
21 runs, described in its [`REPORT.md`](results/2026-12-05-fv9k6ehq3s7ak1/REPORT.md).
