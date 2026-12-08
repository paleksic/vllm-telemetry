"""Lay out the share of expert selections on each GPU (expert-parallel rank), by layer (ep-share).

A panel per run of cells, a row per layer and a column per rank, from the ep_rank<k>_share rows
of routing.csv for one part (prompt or gen), on one diverging scale centred on an even split.
The scale reaches the largest distance from an even split of any share of the runs over both
parts, so the prompt and gen charts of the same runs share it; it starts no lower than 0.
Shares are written in percent. The layer holding the share farthest from an even split, in any
panel of the part, is marked: its highest and its lowest share. No subtitle or note: the
placement, the even split and the model are "# " lines of the companion CSV, whose rows hold
the shares as the analysis wrote them. A rank is one GPU in the runs this was written for
(tensor parallel 4 with expert parallel).
"""

import re
from collections.abc import Mapping

import style
from by_level import CsvRow, Rows

SHARE = re.compile(r"^ep_rank(\d+)_share$")
PARTS = {"prompt": "prompt tokens", "gen": "generated tokens"}


def chart(runs: Mapping[str, Rows], panels: Mapping[str, str], part: str,
          context: str) -> tuple[style.CellChart, list[CsvRow]]:
    """The chart of one part of the runs, keyed by legend name, with panels[name] above each
    run's cells, and its CSV rows."""
    cells: list[tuple[str, list[list[float]]]] = []
    csv_rows: list[CsvRow] = []
    ranks: list[int] = []
    placements: set[str] = set()
    for name, rows in runs.items():
        shares: dict[tuple[int, int], str] = {}
        for r in rows:
            found = SHARE.match(r["stat"])
            if r["part"] == part and r["layer"].isdigit() and found:
                shares[(int(r["layer"]), int(found[1]))] = r["value"]
            if r["stat"] == "ep_placement":
                placements.add(r["value"])
        if not shares:
            raise ValueError(f"{name}: no ep_rank<k>_share rows for part {part}")
        layers = sorted({layer for layer, _ in shares})
        ranks = sorted({rank for _, rank in shares})
        cells.append((panels[name], [[float(shares[(layer, rank)]) for rank in ranks]
                                     for layer in layers]))
        csv_rows += [{"series": name, "panel": panels[name], "part": part, "layer": str(layer),
                      "rank": str(rank), "share": shares[(layer, rank)]}
                     for layer in layers for rank in ranks]
    rows = len(cells[0][1])
    centre = 1 / len(ranks)
    far = max(((p, r) for p, (_, values) in enumerate(cells) for r in range(len(values))),
              key=lambda pr: max(abs(v - centre) for v in cells[pr[0]][1][pr[1]]))
    row = cells[far[0]][1][far[1]]
    marks = [(far[0], far[1], row.index(max(row))), (far[0], far[1], row.index(min(row)))]
    reach = max(abs(float(r["value"]) - centre) for rows_of in runs.values() for r in rows_of
                if r["part"] in PARTS and r["layer"].isdigit() and SHARE.match(r["stat"]))
    other = next(p for p in PARTS if p != part)
    placement = "placement: " + ("; ".join(sorted(placements)) or "not found")
    return style.CellChart(
        title="Which GPU got the most expert selections?", subtitle="", note="",
        method=("One run per prompt set.",
                f"Share of a layer's expert selections on the expert-parallel rank, one GPU "
                f"({placement}); grey is an even split, 1/{len(ranks)}.",
                f"One colour scale for every panel, here and in the chart of {PARTS[other]}.",
                f"Marked: layer {far[1]} of {cells[far[0]][0]}, the share farthest from an "
                f"even split, with the lowest share of that layer.",
                f"{context[:1].upper()}{context[1:]}."),
        row_label="layer", col_label="GPU",
        scale_label=f"share of the layer's expert selections, {PARTS[part]}", panels=cells,
        col_names=[str(rank) for rank in ranks], row_ticks=list(range(0, rows, 5)),
        centre=centre, low=max(0.0, centre - reach), high=centre + reach,
        value_format=percent, marks=marks), csv_rows


def percent(share: float) -> str:
    """E.g. 0%, 25%, 59%, 4.6%: two significant digits."""
    return f"{100 * share:.2g}%"
