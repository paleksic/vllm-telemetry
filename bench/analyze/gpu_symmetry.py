"""Put the same quantities of every GPU side by side, per phase of a run.

No verdict: whether the cards behave alike is the reader's call. Per phase of
metrics/phases.csv, quantity and GPU, over the samples inside the phase:
  median, min, max   every numeric DCGM field of system/dcgm.csv and every numeric column of
                     system/nvsmi.csv (summed per GPU over processes, for per-process columns)
  last               also for fb_used and memory.used: the idle baseline of a card is the
                     last sample of an idle phase
  share_nonzero      DCGM field 112, clock event reasons as a bit mask: the share of samples
                     that are not 0
  share_active       every nvidia-smi clocks_event_reasons.<reason>: the share of samples
                     with "Active", so a slowed clock is read per reason, with no bit decoding
Units are DCGM's and nvidia-smi's, not converted. DCGM field names are those of dcgm_fields.h
(NVIDIA/DCGM master, saved 2026-11-19): 64 NVLINK_P2P_STATUS, 100 SM_CLOCK, 101 MEM_CLOCK,
112 CLOCKS_EVENT_REASONS, 140 MEMORY_TEMP, 150 GPU_TEMP, 153 GPU_TEMP_MARGIN, 155
BOARD_POWER, 202 PCIE_REPLAY_TOTAL, 203 GPU_UTIL, 204 MEM_COPY_UTIL, 252 FB_USED, 449
NVLINK_THROUGHPUT_TOTAL (MB/s), 843 / 897 NVLINK_TX / RX_THROUGHPUT_TOTAL, 1648
NVLINK_THROUGHPUT_BYTES_PER_SECOND; another field is dcgm_<id>.

Usage: python3 bench/analyze/gpu_symmetry.py --run-dir DIR [--out FILE]
"""

import statistics
from collections.abc import Callable

from runfiles import (Phase, Samples, Series, arguments, find, fmt, grouped, inside, no_data,
                      number, read_long, read_phases, write_table)

DCGM_NAMES = {"64": "nvlink_p2p_status", "100": "sm_clock", "101": "mem_clock",
              "112": "clock_event_reasons", "140": "memory_temp", "150": "gpu_temp",
              "153": "gpu_temp_margin", "155": "board_power", "202": "pcie_replay_total",
              "203": "gpu_util", "204": "mem_copy_util", "252": "fb_used",
              "449": "nvlink_throughput_total", "843": "nvlink_tx_throughput_total",
              "897": "nvlink_rx_throughput_total", "1648": "nvlink_throughput_bytes_per_s"}
DCGM_PREFIX = "dcgm_field_"
REASONS = "clocks_event_reasons."
LAST_TOO = ("fb_used", "memory.used")
FIELDS = ("phase", "level", "quantity", "source", "gpu", "statistic", "value", "n")
Quantity = tuple[str, str, dict[str, Samples]]  # (name, source, {gpu: samples})


def nvsmi_value(metric: str, text: str) -> float | None:
    if metric.startswith(REASONS):
        return {"Active": 1.0, "Not Active": 0.0}.get(text.strip())
    return number(text)


def dcgm_name(metric: str) -> tuple[str, str]:
    field = metric.removeprefix(DCGM_PREFIX)
    return DCGM_NAMES.get(field, f"dcgm_{field}"), f"dcgm.csv field {field}"


def nvsmi_name(metric: str) -> tuple[str, str]:
    return metric, f"nvsmi.csv {metric}"


def quantities(series: Series, name_of: Callable[[str], tuple[str, str]]) -> list[Quantity]:
    """Every metric of a file, per GPU, with its name and source."""
    found: list[Quantity] = []
    for metric in sorted({m for m, _ in series}):
        per_gpu = {gpu: samples for (gpu,), samples in grouped(series, metric, ("gpu",)).items()
                   if gpu}
        if per_gpu:
            found.append((*name_of(metric), per_gpu))
    return found


def statistics_of(name: str, values: list[float]) -> list[tuple[str, float]]:
    if name == "clock_event_reasons":
        return [("share_nonzero", sum(1 for v in values if v) / len(values))]
    if name.startswith(REASONS):
        return [("share_active", sum(values) / len(values))]
    stats = [("median", statistics.median(values)), ("min", min(values)), ("max", max(values))]
    return stats + [("last", values[-1])] if name in LAST_TOO else stats


def phase_rows(phase: Phase, quantity: Quantity) -> list[list[str]]:
    name, source, per_gpu = quantity
    rows: list[list[str]] = []
    for gpu in sorted(per_gpu, key=lambda g: int(g) if g.isdigit() else -1):
        values = [v for _, v in inside(per_gpu[gpu], phase.start, phase.end)]
        if values:
            rows += [[phase.name, phase.level, name, source, gpu, stat, fmt(value, 6),
                      str(len(values))] for stat, value in statistics_of(name, values)]
    return rows


def main() -> None:
    run_dir, out = arguments("The same GPU quantities side by side.", "gpu_symmetry.csv")
    phases = read_phases(run_dir)
    found: list[Quantity] = []
    dcgm, nvsmi = find(run_dir, "system/dcgm.csv"), find(run_dir, "system/nvsmi.csv")
    if dcgm:
        found += quantities(read_long(dcgm, lambda m: m.startswith(DCGM_PREFIX)), dcgm_name)
    if nvsmi:
        series = read_long(nvsmi, lambda m: not m.startswith("sampler."), nvsmi_value)
        found += quantities(series, nvsmi_name)
    if not phases or not found:
        no_data("no metrics/phases.csv" if not phases else "no system/dcgm.csv or nvsmi.csv")
        return
    rows = [row for phase in phases for quantity in found for row in phase_rows(phase, quantity)]
    write_table(out, ["source: bench/analyze/gpu_symmetry.py; metrics/phases.csv, "
                      "system/dcgm.csv, system/nvsmi.csv",
                      "statistics over the samples inside each phase; no verdict"], FIELDS, rows)


if __name__ == "__main__":
    main()
