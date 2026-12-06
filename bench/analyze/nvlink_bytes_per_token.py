"""Divide each GPU's NVLink traffic in a phase by the tokens the engines processed in it.

Per phase of metrics/phases.csv, GPU and NVML throughput counter (data and raw, TX and RX,
system/nvlink.csv rows with link="all"), between the phase's start and end, each series taken
at its last sample at or before them:
  delta_kib       change of the counter. The counters count KiB: nvidia-ml-py 13.615.71,
                  pynvml.py:689-692 ("NVLink TX Data throughput in KiB"), and on the pod
                  `nvidia-smi nvlink -gt d` prints the per-link counters in KiB
                  (setup/nvlink_throughput.txt of results/2026-12-05-fv9k6ehq3s7ak1).
  tokens_delta    change of vllm:iteration_tokens_total_sum summed over engines: the tokens the
                  engines scheduled, prompt tokens included
  tokens_delta_prompt_plus_generation   the same for vllm:prompt_tokens_total +
                  vllm:generation_tokens_total, as a cross-check
  bytes_per_token delta_kib x 1024 / tokens_delta; empty when tokens_delta is 0 or missing
A counter row the driver refused (an nvml_return label, no value) is not a sample. No verdict.

Usage: python3 bench/analyze/nvlink_bytes_per_token.py --run-dir DIR [--out FILE]
"""

from runfiles import (Phase, Samples, arguments, change, find, fmt, grouped, no_data, read_long,
                      read_phases, write_table)

COUNTERS = ("nvlink_throughput_data_tx", "nvlink_throughput_data_rx",
            "nvlink_throughput_raw_tx", "nvlink_throughput_raw_rx")
SCHEDULED = "vllm:iteration_tokens_total_sum"
PROMPT, GENERATION = "vllm:prompt_tokens_total", "vllm:generation_tokens_total"
FIELDS = ("phase", "level", "gpu", "counter", "delta_kib", "tokens_delta",
          "tokens_delta_prompt_plus_generation", "bytes_per_token")


def total(samples: dict[tuple[str, ...], Samples]) -> Samples:
    return samples.get((), [])


def phase_rows(phase: Phase, counters: dict[tuple[str, str], Samples], scheduled: Samples,
               prompt: Samples, generated: Samples) -> list[list[str]]:
    tokens = change(scheduled, phase.start, phase.end)
    prompt_delta = change(prompt, phase.start, phase.end)
    generated_delta = change(generated, phase.start, phase.end)
    both = None if prompt_delta is None or generated_delta is None else (
        prompt_delta + generated_delta)
    rows: list[list[str]] = []
    for (gpu, counter), samples in sorted(counters.items(), key=lambda k: (int(k[0][0]), k[0][1])):
        kib = change(samples, phase.start, phase.end)
        per_token = kib * 1024 / tokens if kib is not None and tokens else None
        rows.append([phase.name, phase.level, gpu, counter, fmt(kib), fmt(tokens), fmt(both),
                     fmt(per_token, 6)])
    return rows


def main() -> None:
    run_dir, out = arguments("NVLink bytes per processed token.", "nvlink_bytes_per_token.csv")
    nvlink, metrics = find(run_dir, "system/nvlink.csv"), find(run_dir, "metrics/metrics.csv")
    phases = read_phases(run_dir)
    if nvlink is None or metrics is None or not phases:
        no_data("needs system/nvlink.csv, metrics/metrics.csv and metrics/phases.csv")
        return
    links = read_long(nvlink, lambda m: m in COUNTERS)
    counters = {(gpu, metric): samples for metric in COUNTERS
                for (gpu, link), samples in grouped(links, metric, ("gpu", "link")).items()
                if link == "all"}
    series = read_long(metrics, lambda m: m in (SCHEDULED, PROMPT, GENERATION))
    scheduled, prompt, generated = (total(grouped(series, m, ()))
                                    for m in (SCHEDULED, PROMPT, GENERATION))
    rows = [row for phase in phases
            for row in phase_rows(phase, counters, scheduled, prompt, generated)]
    write_table(out, ["source: bench/analyze/nvlink_bytes_per_token.py; system/nvlink.csv "
                      "(link=all), metrics/metrics.csv, metrics/phases.csv",
                      "bytes_per_token = delta_kib x 1024 / tokens_delta; 1 KiB = 1024 bytes"],
                FIELDS, rows)


if __name__ == "__main__":
    main()
