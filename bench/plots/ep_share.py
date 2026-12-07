"""Lay out the share of expert choices on each expert-parallel rank, by layer (ep-share).

A panel per run of cells, a row per layer and a column per rank, from the ep_rank<k>_share rows
of routing.csv for one part (prompt or gen), on one diverging scale centred on an even split.
The scale reaches the largest distance from an even split of any share of the runs over both
parts, so the prompt and gen charts of the same runs share it; it starts no lower than 0. The
companion CSV rows hold the shares as the analysis wrote them.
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
    reach = max(abs(float(r["value"]) - centre) for rows_of in runs.values() for r in rows_of
                if r["part"] in PARTS and r["layer"].isdigit() and SHARE.match(r["stat"]))
    placement = "placement: " + ("; ".join(sorted(placements)) or "not found")
    return style.CellChart(
        title=f"Share of expert choices on each expert-parallel rank, by layer, "
              f"{PARTS[part]}",
        subtitle=("A cell per layer and rank: the share of the layer's expert choices that "
                  f"went to experts placed on that rank ({placement}); grey is an even split, "
                  f"1/{len(ranks)}, blue less, orange more; {context}"),
        note=("One run per prompt set; the colour scale is the same in every panel and in "
              "the charts of prompt and of generated tokens."),
        row_label="layer", col_label="columns: expert-parallel rank",
        scale_label="share of the layer's choices", panels=cells,
        col_names=[str(rank) for rank in ranks], row_ticks=list(range(0, rows, 5)),
        centre=centre, low=max(0.0, centre - reach), high=centre + reach), csv_rows
