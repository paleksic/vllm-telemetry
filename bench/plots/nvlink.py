"""Lay out NVLink kB per processed token against the number of clients (nvlink).

A line per run and direction (tx sent, rx received, or both: sent solid and received dashed
in the run's colour; one direction is solid), from the load phases of
nvlink_bytes_per_token.csv for one GPU or gpu "all"; the levels are evenly spaced categories.
The y axis starts at 0. A line is named beside it, with its value at the last level; with one
run the title names the server and a line has its value at the first level and its value and
direction at the last. No subtitle: the denominator and the model are "# " lines of the CSV,
whose rows hold bytes_per_token as the analysis wrote it.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace

import style
from by_level import CLIENTS, MEASURED, X_LABEL, CsvRow, Rows, layouts_joined

DENOMINATOR = ("Bytes in each load level over the tokens all engines processed, prompt and "
               "generated.")
COUNTERS = {"tx": ("nvlink_throughput_data_tx", "sent"),
            "rx": ("nvlink_throughput_data_rx", "received")}
DIRECTIONS = {"tx": ("tx",), "rx": ("rx",), "both": ("tx", "rx")}


def chart(runs: Mapping[str, Rows], colours: Mapping[str, int], gpu: str, direction: str,
          data_parallel: bool, context: str) -> tuple[style.LineChart, list[CsvRow]]:
    """The chart for one GPU (or "all") and direction (tx, rx or both) of the runs, keyed by
    legend name, each run's lines in colours[name], and its CSV rows. data_parallel adds the
    CSV note that one GPU's bytes are divided by all engines' tokens; context (the model) is
    a CSV note too."""
    one_run = len(runs) == 1
    both = direction == "both"
    series: list[style.Series] = []
    csv_rows: list[CsvRow] = []
    for name, rows in runs.items():
        for way in DIRECTIONS[direction]:
            counter, verb = COUNTERS[way]
            found = [r for r in rows if r["phase"] == "load" and r["gpu"] == gpu
                     and r["counter"] == counter and r["bytes_per_token"]]
            tag = verb if one_run else f"{name}, {verb}" if both else name
            points = [(int(r["level"]), float(r["bytes_per_token"]) / 1e3) for r in found]
            series.append(style.Series(name, points, [], colours[name], both and way == "rx",
                                       tag))
            csv_rows += [{"series": name, "level": r["level"], "gpu": gpu, "counter": counter,
                          "bytes_per_token": r["bytes_per_token"]} for r in found]
    levels = sorted({int(row["level"]) for row in csv_rows})
    who = "all GPUs" if gpu == "all" else f"GPU {gpu}"
    verbs = " and ".join(COUNTERS[way][1] for way in DIRECTIONS[direction])
    title = (f"NVLink traffic per token · {next(iter(runs))}" if one_run
             else f"NVLink traffic {verbs} per token")
    shared = ("With data parallel, one GPU's bytes are divided by the tokens of all engines."
              if data_parallel and gpu != "all" else "")

    def joint(members: Sequence[style.Series]) -> str:
        ways = style.joined(list(dict.fromkeys(
            "received" if (s.dashed if both else direction == "rx") else "sent"
            for s in members)))
        if one_run:
            return ways
        name = layouts_joined([s.name for s in members])
        return f"{name}, {ways}" if both else name

    kb = "{:,.0f} kB".format
    drawn = style.LineChart(
        title=title, subtitle="", note="", x_label=X_LABEL, y_label=f"kB per token, {who}",
        series=series, x_ticks=levels, x_log=False,
        key=(("sent (TX)", False), ("received (RX)", True)) if both else (),
        end_format=kb, start_format=kb if one_run else None, named_end=one_run, joint=joint,
        method=tuple(part for part in (DENOMINATOR, MEASURED, CLIENTS, shared,
                                       f"{context[:1].upper()}{context[1:]}.") if part))
    return replace(drawn, legend_note=coinciding_text(drawn)), csv_rows


def coinciding_text(chart: style.LineChart) -> str:
    """For the legend, e.g. "Blue lies under orange; sent and received coincide in green and
    yellow.", or "" when no line hides another."""
    under: list[str] = []
    same: list[str] = []
    for i, j in style.coinciding(chart):
        a, b = chart.series[i], chart.series[j]
        lower, upper = style.colour_name(a, i), style.colour_name(b, j)
        if lower == upper:
            same += [] if lower in same else [lower]
        elif a.dashed == b.dashed:
            pair = f"{lower} lies under {upper}"
            under += [] if pair in under else [pair]
    text = "; ".join(under + ([f"sent and received coincide in {style.joined(same)}"]
                              if same else []))
    return f"{text[:1].upper()}{text[1:]}." if text else ""
