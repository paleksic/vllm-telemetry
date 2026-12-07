"""Lay out NVLink bytes per processed token against the number of clients (nvlink).

A line per run and direction, sent (TX) solid and received (RX) dashed in the run's colour,
from the load phases of nvlink_bytes_per_token.csv for one GPU or gpu "all". Lines that
coincide as drawn are named in the note. The companion CSV rows hold bytes_per_token as the
analysis wrote it.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace

import style
from by_level import CLIENTS, MEASURED, CsvRow, Rows, words

COUNTERS = (("nvlink_throughput_data_tx", False), ("nvlink_throughput_data_rx", True))
DIRECTION = {False: "sent", True: "received"}


def chart(runs: Mapping[str, Rows], colours: Mapping[str, int], gpu: str, data_parallel: bool,
          context: str, note: str) -> tuple[style.LineChart, list[CsvRow]]:
    """The chart for one GPU (or "all") of the runs, keyed by legend name, each run's lines in
    colours[name], and its CSV rows. data_parallel adds the note that one GPU's bytes are
    divided by all engines' tokens."""
    series: list[style.Series] = []
    csv_rows: list[CsvRow] = []
    for name, rows in runs.items():
        for counter, dashed in COUNTERS:
            found = [r for r in rows if r["phase"] == "load" and r["gpu"] == gpu
                     and r["counter"] == counter and r["bytes_per_token"]]
            series.append(style.Series(name, [(int(r["level"]), float(r["bytes_per_token"]))
                                              for r in found], [], colours[name], dashed))
            csv_rows += [{"series": name, "level": r["level"], "gpu": gpu, "counter": counter,
                          "bytes_per_token": r["bytes_per_token"]} for r in found]
    levels = sorted({int(row["level"]) for row in csv_rows})
    who = "all GPUs together" if gpu == "all" else f"GPU {gpu}"
    shared = ("With data parallel, one GPU's bytes are divided by the tokens of all engines."
              if data_parallel and gpu != "all" else "")
    drawn = style.LineChart(
        title=f"NVLink data per processed token at {words(levels)} clients, {who}",
        subtitle=(f"Bytes {who} sent and received over NVLink in each load level, over the "
                  f"tokens all engines processed (prompt and generated); {CLIENTS}; {context}"),
        note="\n".join(part for part in (MEASURED, shared, note) if part),
        x_label="clients, log scale", y_label="bytes per token", series=series,
        x_ticks=levels, key=(("sent (TX)", False), ("received (RX)", True)),
        y_format=size_text)
    hidden = coinciding_text(drawn)
    if hidden:
        drawn = replace(drawn, note="\n".join(part for part in (MEASURED, hidden, shared, note)
                                              if part))
    return drawn, csv_rows


def coinciding_text(chart: style.LineChart) -> str:
    """E.g. "Coinciding lines: the blue lines lie under the orange; sent and received
    coincide in green and yellow.", or "" when no line hides another."""
    under: dict[tuple[str, str], set[bool]] = {}
    same: list[str] = []
    for i, j in style.coinciding(chart):
        a, b = chart.series[i], chart.series[j]
        lower, upper = style.colour_name(a, i), style.colour_name(b, j)
        if lower == upper:
            same += [] if lower in same else [lower]
        elif a.dashed == b.dashed:
            under.setdefault((lower, upper), set()).add(a.dashed)
    parts = [f"the {lower} lines lie under the {upper}" if len(dashed) == 2 else
             f"the {lower} {DIRECTION[next(iter(dashed))]} line lies under the {upper}"
             for (lower, upper), dashed in under.items()]
    parts += [f"sent and received coincide in {joined(same)}"] if same else []
    return f"Coinciding lines: {'; '.join(parts)}." if parts else ""


def joined(names: Sequence[str]) -> str:
    """green, yellow and purple."""
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def size_text(value: float) -> str:
    """A tick in bytes as kB or MB (10^3, 10^6)."""
    if value >= 1e6:
        return f"{value / 1e6:g} MB"
    return f"{value / 1e3:g} kB" if value >= 1e3 else f"{value:g}"
