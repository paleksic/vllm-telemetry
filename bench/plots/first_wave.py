"""Lay out how one level's first wave got its first tokens while the rest queued (first-wave).

One run, two panels on one time axis from the level's first send, from first_wave.csv of
bench/analyze/server_phases.py. Above: first requests with a first token by each /metrics
sample. Below: requests waiting on the server, summed over engines, up to the first request to
end; after it its client sends its next request, which joins the queue. Dashed lines mark the
last first token before the largest step of the sorted TTFTs and the first request to end. Words
give the count before that step, by its plateau, and the plateau's queue. The axis ends at the
first multiple of STEP s at least PAST s after the wave's longest TTFT. The companion CSV rows
hold the values as the analysis wrote them.
"""

import math

import style
from by_level import CLIENTS, CsvRow, Rows

PAST, STEP = 2.0, 5.0  # s the axis runs past the longest TTFT; the multiple it ends at
NEEDED = ("ttft_jump_rank", "first_token_before_jump_s", "first_token_after_jump_s",
          "ttft_max_s", "first_end_s")


def chart(rows: Rows, name: str, level: str, colour: int,
          context: str) -> tuple[style.StackedChart, list[CsvRow]]:
    """The chart of one level of one run, its lines in colour, and its CSV rows."""
    mine = [r for r in rows if r["level"] == level]
    summed = {(r["engine"], r["quantity"], r["stat"]): r["value"] for r in mine if not r["t_s"]}
    wave = {stat: summed.get(("all", "first_wave", stat), "") for stat in NEEDED}
    plateau = {stat: summed.get(("all", "plateau", stat), "")
               for stat in ("start_s", "end_s", "waiting")}
    missing = [stat for stat, value in (wave | plateau).items() if not value]
    if missing:
        why = summed.get(("all", "first_wave", "not_computed"), "")
        raise ValueError(f"{name}: no {', '.join(missing)} for level {level} in first_wave.csv"
                         + (f": {why}" if why else ""))
    end = STEP * math.ceil((float(wave["ttft_max_s"]) + PAST) / STEP)
    before = float(wave["first_token_before_jump_s"])
    after = float(wave["first_token_after_jump_s"])
    first_end = float(wave["first_end_s"])
    tokens = samples(mine, "first_tokens", end)
    waiting = samples(mine, "waiting", first_end)
    rank, queued = int(wave["ttft_jump_rank"]), int(plateau["waiting"])
    on_plateau = [(t, v) for t, v in waiting
                  if float(plateau["start_s"]) <= t <= float(plateau["end_s"])]
    refs = [(before, "Last first token before the gap"), (first_end, "First completed answer")]
    panels = [
        style.LineChart("", "", "", "", "clients with a first token",
                        [style.Series(name, tokens, [], colour)], x_log=False, x_refs=refs,
                        groups=[([(t, v) for t, v in tokens if before <= t < after],
                                 f"{rank:,} with a first token")],
                        legend=False, rings=False, x_end=end),
        style.LineChart("", "", "", "", "requests waiting on the server",
                        [style.Series(name, waiting, [], colour)], x_log=False,
                        x_refs=[(value, "") for value, _ in refs],
                        groups=[(on_plateau, f"{queued:,} waiting")], legend=False,
                        rings=False, x_end=end)]
    queue = dict(waiting)
    csv_rows = [{"series": name, "level": level, "t_s": f"{t:.3f}", "first_tokens": f"{v:g}",
                 "waiting": f"{queue[t]:g}" if t in queue else "",
                 "last_first_token_before_gap_s": wave["first_token_before_jump_s"],
                 "first_completed_answer_s": wave["first_end_s"]} for t, v in tokens]
    return style.StackedChart(
        title=f"Why did {queued:,} requests have to wait?", subtitle="", note="",
        x_label="seconds from the first request sent", panels=panels,
        method=(f"{int(level):,} clients; the first wave is each client's first request of the "
                "level, warmup included (first_wave.csv of bench/analyze/server_phases.py).",
                "Time counts from the level's first send; a point is a /metrics sample, about "
                "one a second.",
                "Above: first requests whose first token had arrived by the sample.",
                "Below: num_requests_waiting summed over engines, drawn up to the first request "
                "to end: after it, clients send their next requests and those join the queue.",
                "Last first token before the gap: the latest first token of the requests below "
                f"the largest step of the sorted TTFTs ({rank:,} requests). First completed "
                "answer: the first request of the level to end.",
                "The words give that count and the waiting of the longest run of samples with "
                "the same running on every engine and the same waiting summed.",
                f"The axis ends at the first multiple of {STEP:g} s at least {PAST:g} s after "
                "the longest TTFT of the wave.",
                f"{context[:1].upper()}{context[1:]}.", CLIENTS)), csv_rows


def samples(rows: Rows, quantity: str, until: float) -> list[tuple[float, float]]:
    """The engine "all" samples of a quantity up to until, in time order."""
    return sorted((float(r["t_s"]), float(r["value"])) for r in rows
                  if r["t_s"] and r["engine"] == "all" and r["quantity"] == quantity
                  and float(r["t_s"]) <= until)
