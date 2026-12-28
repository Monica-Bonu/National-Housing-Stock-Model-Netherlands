"""Figure style and the one colour table used by every figure.

`apply()` sets a seaborn theme once (paper context, ticks), sized for the final width in Word (16 cm = 6.3 in)
and with text kept as text in SVG. Each colour has one meaning only:

  scenarios S0-S3   Okabe-Ito (colour-blind safe); S1, the reference, is black
  parts of S1       replacement grey, household size orange, population blue, occupancy vermillion
  materials         one Okabe-Ito colour per material type (metals, minerals, ...), from data/manual/materials.csv
  dwelling types    Okabe-Ito blues = single-family, oranges = multi-family
  construction age  viridis (sequential: old = dark, new = light)
  sensitivity       blue = low case, orange = high case, dark grey = single variant

Legends sit inside the axes in the emptiest corner; if no corner is free, below the plot (never to the right,
which would narrow the plot at a fixed width).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FuncFormatter, PercentFormatter, StrMethodFormatter

WIDTH = 6.3                     # inches, full text width
HEIGHT = 3.2

SCENARIO = {"S0": "#56B4E9", "S1": "#000000", "S2": "#009E73", "S3": "#CC79A7"}
SCENARIO_LABEL = {"S0": "S0 no change", "S1": "S1 reference (CBS)", "S2": "S2 constant household size",
                  "S3": "S3 constant population"}
PART = {"replacement": "#999999", "household_size": "#E69F00", "population": "#0072B2", "occupancy": "#D55E00"}
PART_LABEL = {"replacement": "Replacement", "household_size": "Household size", "population": "Population",
              "occupancy": "Occupancy (r drift)"}
CASE = {"low": "#0072B2", "high": "#E69F00", "variant": "#4D4D4D"}     # variant: one test value, no low and high
DWELLING_TYPE = {"vrijstaand": "#0072B2", "serieel": "#56B4E9", "appartement": "#D55E00", "woonflat": "#E69F00"}
MATERIAL_GROUP = {"mineral": "Minerals", "metal": "Metals", "biobased": "Bio-based", "fossil-based": "Fossil-based",
                  "other": "Other"}      # legend names of the `group` column in materials.csv
OBSERVED = "#7F7F7F"            # CBS observations (points)
BENCHMARK = "#D9D9D9"           # benchmark ranges (bands)

THOUSANDS = StrMethodFormatter("{x:,.0f}")
ONE_DECIMAL = StrMethodFormatter("{x:.1f}")
# a legend that has to sit over data gets a white, slightly transparent frame
LEGEND_FRAME = dict(frameon=True, facecolor="white", framealpha=0.85, edgecolor="none")
PERCENT = PercentFormatter(xmax=1.0, decimals=0)


def apply() -> None:
    """Set the theme for all figures (notebooks and saved files)."""
    sns.set_theme(context="paper", style="ticks", font_scale=1.0, rc={
        "figure.figsize": (WIDTH, HEIGHT), "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "legend.title_fontsize": 8, "legend.frameon": False, "lines.linewidth": 1.6, "axes.grid": True,
        "axes.grid.axis": "y", "grid.color": "#E5E5E5", "grid.linewidth": 0.6,
        "figure.constrained_layout.use": True,      # matplotlib's own layout; allows legends 'outside lower center'
    })


def material_colours(materials_table) -> dict:
    """material key -> colour, from data/manual/materials.csv (InputData.materials or MaterialData.table)."""
    return materials_table["colour"].to_dict()


def material_legend(ax, materials_table, **kw) -> None:
    """Legend with one colour per material type."""
    first = materials_table.drop_duplicates("group").set_index("group")["colour"]
    handles = [plt.Rectangle((0, 0), 1, 1, color=first[g]) for g in MATERIAL_GROUP if g in first]
    ax.legend(handles, [MATERIAL_GROUP[g] for g in MATERIAL_GROUP if g in first], **kw)


def period_colours(n: int) -> list:
    return sns.color_palette("viridis", n)


def millions(decimals: int = 0) -> FuncFormatter:
    return FuncFormatter(lambda x, _: f"{x / 1e6:,.{decimals}f}")


def save(fig, name: str, folder: Path) -> list[Path]:
    """Save as PNG (300 dpi) and SVG. A file open in another program (e.g. Photos) is skipped with a message."""
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for ext in ("png", "svg"):
        path = folder / f"{name}.{ext}"
        try:
            fig.savefig(path)
            out.append(path)
        except PermissionError:
            print(f"Could not overwrite {path.name}: close it in other programs and rerun.")
    return out


def end_labels(ax, labels: dict, min_gap_pt: float = 9.0) -> None:
    """Label lines at their last point. labels: text -> (x, y, colour). Labels closer than `min_gap_pt`
    points are pushed apart vertically, so they never overlap."""
    if not labels:
        return
    fig = ax.figure
    fig.canvas.draw()
    to_pt = 72.0 / fig.dpi
    items = sorted(((ax.transData.transform((x, y))[1] * to_pt, t, x, y, c) for t, (x, y, c) in labels.items()))
    placed = []
    for ypt, t, x, y, c in items:
        ypt = max(ypt, placed[-1] + min_gap_pt) if placed else ypt
        placed.append(ypt)
        y0 = ax.transData.transform((x, y))[1] * to_pt
        ax.annotate(t, xy=(x, y), xytext=(5, ypt - y0), textcoords="offset points", va="center", ha="left",
                    fontsize=7.5, color=c, annotation_clip=False)


mpl.rcParams["svg.fonttype"] = "none"
plt.rcParams["axes.formatter.use_locale"] = False
