"""Lay out KV pages per running request and preemptions through one load phase (kv-phase).

Two panels on the tenths of the load phase of one level, a line per run, from the engine "all"
rows of server_phases.csv: kv_pages_per_running_all_groups median_d1..median_d10 above,
preemptions delta_d1..delta_d10 below. A short title and no subtitle; the level and what a
point is go into the CSV's notes. A phase the run's stop left open (window interrupted)
is named so in the legend. The companion CSV rows hold the values as the analysis wrote them.

Over time (time_chart): the same two panels on seconds from the level's first send, from the
per-sample rows of first_wave.csv up to the end of the load phase, a line per run ending where
its run's samples end. Above: kv_cache_usage, the mean over the run's engines at each sample
(each engine's value is in the CSV beside it), on an axis from 0 to 1. Below: preemptions
since the first send, the counter summed over engines.
"""

import statistics
from collections.abc import Mapping

import style
from by_level import CLIENTS, CsvRow, Rows

KV, PREEMPT = "kv_pages_per_running_all_groups", "preemptions"
TENTHS = range(1, 11)
TIME_TITLE = "Both caches were full. Only one preempted."  # post 3's words


def chart(runs: Mapping[str, Rows], colours: Mapping[str, int], level: str,
          context: str) -> tuple[style.StackedChart, list[CsvRow]]:
    """The chart of one level of the runs, keyed by legend name, each run's lines in
    colours[name], and its CSV rows."""
    kv: list[style.Series] = []
    preempt: list[style.Series] = []
    csv_rows: list[CsvRow] = []
    cut = False
    for name, rows in runs.items():
        values = {(r["quantity"], r["stat"]): r["value"] for r in rows
                  if r["phase"] == "load" and r["level"] == level and r["engine"] == "all"}
        if not values:
            raise ValueError(f"{name}: no load phase of level {level} in server_phases.csv")
        interrupted = values.get(("window", "interrupted")) == "1"
        cut = cut or interrupted
        shown = f"{name}, interrupted" if interrupted else name
        pages = [values.get((KV, f"median_d{i}"), "") for i in TENTHS]
        counts = [values.get((PREEMPT, f"delta_d{i}"), "") for i in TENTHS]
        kv.append(style.Series(shown, [(i, float(v)) for i, v in zip(TENTHS, pages) if v], [],
                               colours[name]))
        preempt.append(style.Series(shown, [(i, float(v)) for i, v in zip(TENTHS, counts) if v],
                                    [], colours[name]))
        csv_rows += [{"series": name, "level": level, "tenth": str(i), f"{KV}_median": p,
                      f"{PREEMPT}_delta": c, "interrupted": "1" if interrupted else ""}
                     for i, p, c in zip(TENTHS, pages, counts)]
    ticks = [float(i) for i in TENTHS]
    open_note = ("Interrupted: the run was stopped; the phase ends at its last /metrics sample."
                 if cut else "")
    return style.StackedChart(
        title="KV pages per running request and preemptions", subtitle="", note=open_note,
        method=(f"{int(level):,} clients.",
                "Per tenth of the load phase, all engines: the median KV pages a running "
                "request holds, over all KV cache groups (kv_pages_per_running_all_groups), "
                "and the preemptions in the tenth (vllm:num_preemptions_total summed over "
                f"engines), from server_phases.csv; {context}.", CLIENTS),
        x_label="tenth of the load phase",
        panels=[style.LineChart("", "", "", "", "KV pages per running request, median", kv,
                                ticks, x_log=False),
                style.LineChart("", "", "", "", "preemptions in the tenth", preempt, ticks,
                                x_log=False)]), csv_rows


def time_chart(runs: Mapping[str, Rows], colours: Mapping[str, int], level: str,
               context: str) -> tuple[style.StackedChart, list[CsvRow]]:
    """The chart of one level of the runs over time, from first_wave.csv, and its CSV rows."""
    kv: list[style.Series] = []
    preempt: list[style.Series] = []
    csv_rows: list[CsvRow] = []
    for name, rows in runs.items():
        usage, counts = samples(rows, level)
        if not usage:
            raise ValueError(f"{name}: no kv_cache_usage samples of level {level} in "
                             "first_wave.csv")
        engines = sorted({e for by_engine in usage.values() for e in by_engine})
        times = sorted(t for t, by_engine in usage.items() if len(by_engine) == len(engines))
        mean = {t: statistics.fmean(float(v) for v in usage[t].values()) for t in times}
        kv.append(style.Series(name, [(t, mean[t]) for t in times], [], colours[name]))
        preempt.append(style.Series(name, sorted((t, float(v)) for t, v in counts.items()), [],
                                    colours[name]))
        csv_rows += [{"series": name, "level": level, "t_s": f"{t:.3f}",
                      "kv_cache_usage_mean": f"{mean[t]:.6f}",
                      "kv_cache_usage_per_engine": " ".join(usage[t][e] for e in engines),
                      "preemptions_since_first_send": counts.get(t, "")} for t in times]
    end = max(t for series in kv for t, _ in series.points)
    panels = [style.LineChart("", "", "", "", "KV cache usage", kv, x_log=False, rings=False,
                              x_end=end, y_end=1.0),
              style.LineChart("", "", "", "", "preemptions since the first request sent",
                              preempt, x_log=False, rings=False, x_end=end)]
    return style.StackedChart(
        title=TIME_TITLE, subtitle="", note="", x_label="seconds from the first request sent",
        panels=panels,
        method=(f"{int(level):,} clients.",
                "Time counts from the level's first send; a point is a /metrics sample, about "
                "one a second, to the end of the load phase; a line ends where its run's "
                "samples end (first_wave.csv of bench/analyze/server_phases.py).",
                "Above: vllm:kv_cache_usage_perc, the mean over the run's engines at the sample "
                "(one engine with tensor parallel); each engine's value is in "
                "kv_cache_usage_per_engine.",
                "Below: vllm:num_preemptions_total summed over engines, its change since the "
                f"first send; {context}.", CLIENTS)), csv_rows


def samples(rows: Rows, level: str) -> tuple[dict[float, dict[str, str]], dict[float, str]]:
    """Per sample time of the level, each engine's KV usage and the preemptions since the first
    send, as first_wave.csv writes them."""
    usage: dict[float, dict[str, str]] = {}
    counts: dict[float, str] = {}
    for r in rows:
        if r["level"] != level or not r["t_s"]:
            continue
        if r["quantity"] == "kv_cache_usage":
            usage.setdefault(float(r["t_s"]), {})[r["engine"]] = r["value"]
        elif r["quantity"] == "preemptions" and r["engine"] == "all":
            counts[float(r["t_s"])] = r["value"]
    return usage, counts
