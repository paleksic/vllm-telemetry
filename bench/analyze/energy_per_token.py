"""Divide the GPUs' energy in each level's steady window by the output tokens generated in it.

Per level, the window runs from the first to the last poll of metrics/metrics.csv inside
summarize.py's steady window (runfiles.steady_windows), so output_tok_s is summarize.py's
agg_tok_s. Per GPU and window:
  power_w_mean        mean board power of the samples inside the window: DCGM field 155
                      BOARD_POWER (W) of system/dcgm.csv, or nvidia-smi power.draw (W) of
                      system/nvsmi.csv when the run has no dcgm.csv
  energy_j            power_w_mean x window_s; the runs sample power about once a second and
                      record no energy counter, so the energy is the mean power over the window
  output_tokens       change of vllm:generation_tokens_total summed over all engines; empty if
                      it drops in the window (a reset)
  j_per_output_token  energy_j / output_tokens; on one GPU's row the numerator is that GPU only
After the GPUs of a window, one row with gpu "all": power and energy summed over the GPUs
(empty if one has no sample). Each idle phase gets the same rows with no tokens, as the
baseline power of the cards. GPU board power only: host CPU, memory and fans are not in it.
No verdict.

Usage: python3 bench/analyze/energy_per_token.py --run-dir DIR [--out FILE]
"""

from pathlib import Path

from runfiles import (Samples, arguments, find, fmt, grouped, inside, no_data, read_long,
                      read_phases, steady_windows, write_table)

GENERATION = "vllm:generation_tokens_total"
POWER = (("system/dcgm.csv", "dcgm_field_155", "dcgm.csv field 155"),
         ("system/nvsmi.csv", "power.draw", "nvsmi.csv power.draw"))
FIELDS = ("window", "level", "gpu", "power_source", "samples", "window_s", "power_w_mean",
          "energy_j", "output_tokens", "output_tok_s", "j_per_output_token")
Power = tuple[str, dict[str, Samples]]  # (source, {gpu: samples})


def read_power(run_dir: Path) -> Power | None:
    """Board power per GPU from the first power file the run has."""
    for name, metric, source in POWER:
        path = find(run_dir, name)
        if path is not None:
            per_gpu = grouped(read_long(path, lambda m: m == metric), metric, ("gpu",))
            found = {gpu: samples for (gpu,), samples in per_gpu.items() if gpu}
            if found:
                return source, found
    return None


def output_window(generated: Samples, a: float, b: float) -> tuple[float, float, float | None]:
    """First and last poll inside [a, b] and the tokens generated between them."""
    polls = inside(generated, a, b)
    if len(polls) < 2:
        return a, b, None
    values = [v for _, v in polls]
    if any(later < earlier for earlier, later in zip(values, values[1:])):
        return polls[0][0], polls[-1][0], None
    return polls[0][0], polls[-1][0], values[-1] - values[0]


def per_token(energy: float | None, tokens: float | None) -> float | None:
    return energy / tokens if energy is not None and tokens else None


def window_rows(window: str, level: str, start: float, end: float, tokens: float | None,
                power: Power) -> list[list[str]]:
    """One row per GPU, then the row of all GPUs."""
    source, per_gpu = power
    seconds = end - start
    tok_s = tokens / seconds if tokens is not None and seconds > 0 else None
    rows: list[list[str]] = []
    means: list[float | None] = []
    for gpu in sorted(per_gpu, key=lambda g: int(g) if g.isdigit() else -1):
        values = [v for _, v in inside(per_gpu[gpu], start, end)]
        mean = sum(values) / len(values) if values else None
        means.append(mean)
        energy = None if mean is None else mean * seconds
        rows.append([window, level, gpu, source, str(len(values)), fmt(seconds, 3),
                     fmt(mean, 3), fmt(energy, 3), fmt(tokens), fmt(tok_s, 3),
                     fmt(per_token(energy, tokens), 6)])
    known = [m for m in means if m is not None]
    total = sum(known) if known and len(known) == len(means) else None
    energy = None if total is None else total * seconds
    rows.append([window, level, "all", source, "", fmt(seconds, 3), fmt(total, 3),
                 fmt(energy, 3), fmt(tokens), fmt(tok_s, 3), fmt(per_token(energy, tokens), 6)])
    return rows


def main() -> None:
    run_dir, out = arguments("GPU energy per output token.", "energy_per_token.csv")
    power, metrics = read_power(run_dir), find(run_dir, "metrics/metrics.csv")
    windows = steady_windows(run_dir)
    if power is None or metrics is None or not windows:
        no_data("needs system/dcgm.csv or nvsmi.csv, metrics/metrics.csv and a steady window")
        return
    series = read_long(metrics, lambda m: m == GENERATION)
    generated = grouped(series, GENERATION, ()).get((), [])
    rows: list[list[str]] = []
    for level, (a, b) in windows.items():
        start, end, tokens = output_window(generated, a, b)
        rows += window_rows("steady", level, start, end, tokens, power)
    for phase in read_phases(run_dir):
        if phase.name == "idle":
            rows += window_rows("idle", phase.level, phase.start, phase.end, None, power)
    write_table(out, ["source: bench/analyze/energy_per_token.py; system/dcgm.csv field 155 "
                      "(or system/nvsmi.csv power.draw), metrics/metrics.csv, "
                      "metrics/requests.csv, metrics/phases.csv",
                      "energy_j = power_w_mean x window_s; j_per_output_token = energy_j / "
                      "output_tokens; GPU board power only",
                      "steady window: first to last metrics.csv poll inside summarize.py's "
                      "steady window; idle rows: power baseline, no tokens"], FIELDS, rows)


if __name__ == "__main__":
    main()
