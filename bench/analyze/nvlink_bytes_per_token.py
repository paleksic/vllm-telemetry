"""Divide each GPU's NVLink traffic in a phase by the tokens the engines processed in it.

Per phase of metrics/phases.csv, GPU and NVML throughput counter (data and raw, TX and RX,
system/nvlink.csv rows with link="all"), over the phase's runfiles.counter_windows: the NVLink
counters over nvlink.csv's edge ticks, the token counters over metrics.csv's:
  delta_kib       change of the counter. The counters count KiB: nvidia-ml-py 13.615.71,
                  pynvml.py:689-692 ("NVLink TX Data throughput in KiB"), and on the pod
                  `nvidia-smi nvlink -gt d` prints the per-link counters in KiB
                  (setup/nvlink_throughput.txt of results/2026-12-05-fv9k6ehq3s7ak1).
  tokens_delta    change of vllm:iteration_tokens_total_sum summed over all engines: prompt
                  tokens computed plus tokens generated (vLLM f31448d v1/metrics/loggers.py:
                  1287-1290); generated = len(new_token_ids) (v1/metrics/stats.py:543), so
                  with MTP the rejected draft tokens are not in it
  tokens_delta_prompt_plus_generation   the same for vllm:prompt_tokens_total +
                  vllm:generation_tokens_total, as a cross-check
  bytes_per_token delta_kib x 1024 / tokens_delta; empty when tokens_delta is 0 or missing.
                  The numerator is one GPU, the denominator all engines: on DP4 one GPU's
                  bytes are divided by the tokens of all four
After the GPUs of a phase, one row per counter with gpu "all": delta_kib summed over the GPUs
(empty if one has none) and its bytes_per_token, so TX and RX of the pod can be compared.
A counter row the driver refused (an nvml_return label, no value) is not a sample. No verdict.

Usage: python3 bench/analyze/nvlink_bytes_per_token.py --run-dir DIR [--out FILE]
"""

from runfiles import (EDGE, Phase, Samples, arguments, change, counter_windows, find, fmt,
                      grouped, no_data, phase_edges, read_long, read_phases, write_table)

COUNTERS = ("nvlink_throughput_data_tx", "nvlink_throughput_data_rx",
            "nvlink_throughput_raw_tx", "nvlink_throughput_raw_rx")
SCHEDULED = "vllm:iteration_tokens_total_sum"
PROMPT, GENERATION = "vllm:prompt_tokens_total", "vllm:generation_tokens_total"
FIELDS = ("phase", "level", "gpu", "counter", "delta_kib", "tokens_delta",
          "tokens_delta_prompt_plus_generation", "bytes_per_token")


def total(samples: dict[tuple[str, ...], Samples]) -> Samples:
    return samples.get((), [])


def phase_rows(link: Phase, served: Phase, counters: dict[tuple[str, str], Samples],
               scheduled: Samples, prompt: Samples, generated: Samples) -> list[list[str]]:
    """One phase: `link` is its window on nvlink.csv's ticks, `served` on metrics.csv's."""
    tokens = change(scheduled, served.start, served.end)
    prompt_delta = change(prompt, served.start, served.end)
    generated_delta = change(generated, served.start, served.end)
    both = None if prompt_delta is None or generated_delta is None else (
        prompt_delta + generated_delta)
    rows: list[list[str]] = []
    totals: dict[str, list[float | None]] = {}
    for (gpu, counter), samples in sorted(counters.items(), key=lambda k: (int(k[0][0]), k[0][1])):
        kib = change(samples, link.start, link.end)
        totals.setdefault(counter, []).append(kib)
        rows.append([link.name, link.level, gpu, counter, fmt(kib), fmt(tokens), fmt(both),
                     fmt(per_token(kib, tokens), 6)])
    for counter, kibs in totals.items():
        known = [kib for kib in kibs if kib is not None]
        kib = sum(known) if len(known) == len(kibs) else None
        rows.append([link.name, link.level, "all", counter, fmt(kib), fmt(tokens), fmt(both),
                     fmt(per_token(kib, tokens), 6)])
    return rows


def per_token(kib: float | None, tokens: float | None) -> float | None:
    return kib * 1024 / tokens if kib is not None and tokens else None


def main() -> None:
    run_dir, out = arguments("NVLink bytes per processed token.", "nvlink_bytes_per_token.csv")
    nvlink, metrics = find(run_dir, "system/nvlink.csv"), find(run_dir, "metrics/metrics.csv")
    phases = read_phases(run_dir)
    if nvlink is None or metrics is None or not phases:
        no_data("needs system/nvlink.csv, metrics/metrics.csv and metrics/phases.csv")
        return
    links = read_long(nvlink, lambda m: m in (*COUNTERS, EDGE))
    counters = {(gpu, metric): samples for metric in COUNTERS
                for (gpu, link), samples in grouped(links, metric, ("gpu", "link")).items()
                if link == "all"}
    series = read_long(metrics, lambda m: m in (SCHEDULED, PROMPT, GENERATION, EDGE))
    scheduled, prompt, generated = (total(grouped(series, m, ()))
                                    for m in (SCHEDULED, PROMPT, GENERATION))
    windows = zip(counter_windows(phases, phase_edges(links)),
                  counter_windows(phases, phase_edges(series)))
    rows = [row for link, served in windows
            for row in phase_rows(link, served, counters, scheduled, prompt, generated)]
    write_table(out, ["source: bench/analyze/nvlink_bytes_per_token.py; system/nvlink.csv "
                      "(link=all), metrics/metrics.csv, metrics/phases.csv",
                      "bytes_per_token = delta_kib x 1024 / tokens_delta; 1 KiB = 1024 bytes",
                      "numerator: one GPU, or the sum of the GPUs for gpu=all; denominator: "
                      "tokens of all engines (MTP: rejected drafts not counted)",
                      "windows: runfiles.counter_windows over each file's sampler.edge ticks"],
                FIELDS, rows)


if __name__ == "__main__":
    main()
