"""Figures. Each function draws one figure and returns it; `make_all` saves them all.

Style and colours come from `nhsm.style` (one colour per meaning). Figures are drawn at their final width,
so text sizes in the PNG/SVG are the sizes on the page.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import OUT_FIGURES, inputs, style
from .attribution import parts_of
from .emissions import mass_col
from .materials import TYPE_NAMES, demand_by_type
from .scenarios import SCENARIOS
from .survival import survival

YEARS_TICKS = [2025, 2030, 2035, 2040, 2045, 2049]


def _scenario_lines(ax, series: dict, scale: float = 1.0, labels: bool = True, **kw):
    """One line per scenario in its fixed colour, labelled at its end (no legend needed)."""
    for s, y in series.items():
        ax.plot(y.index, y / scale, color=style.SCENARIO[s], label=s, **kw)
    if labels:
        last = max(y.index[-1] for y in series.values())
        ax.set_xlim(right=last + (last - min(y.index[0] for y in series.values())) * 0.07)
        style.end_labels(ax, {s: (y.index[-1], y.iloc[-1] / scale, style.SCENARIO[s]) for s, y in series.items()})


# ----------------------------------------------------------------------------- notebook 01: dwelling stock
def households(res, dwellings: bool = True):
    """P(t), H(t) and D(t) as an index (2025 = 100), and household size h(t).
    dwellings=False leaves out the D(t) line (as in notebook 01)."""
    hh, r = res.households, res.r
    idx = pd.DataFrame({"People in private households P(t)": hh["P"], "Private households H(t)": hh["H"],
                        "Dwellings needed D(t) = r H(t)": r * hh["H"]})
    if not dwellings:
        idx = idx.iloc[:, :2]
    idx = 100 * idx / idx.iloc[0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(style.WIDTH, 2.8), gridspec_kw={"width_ratios": [1.4, 1]})
    for (name, y), c, ls in zip(idx.items(), [style.PART["population"], style.PART["household_size"], "black"],
                                ["-", "-", (0, (4, 2))]):
        a.plot(y.index, y, color=c, ls=ls, label=name)
    a.set_title("a  Population and households, 2025-2050")
    a.set_ylabel("Index (2025 = 100)")
    a.legend(loc="upper left")
    b.plot(hh.index, hh["h"], color="black", label="h(t) = P/H (unrounded)")
    b.scatter(hh.index, hh["h_cbs_rounded"], s=8, color=style.OBSERVED, label="CBS, rounded", zorder=3)
    b.set_title("b  Household size, 2025-2050")
    b.set_ylabel("Persons per household")
    b.legend(loc="upper right")
    for ax in (a, b):
        ax.set_xticks([2025, 2030, 2040, 2050])
    return fig


def survival_curve(res, cfg: dict):
    """Weibull survival S(a): calibrated, against Deetman et al. 2020 and Yang et al. 2022."""
    lit = cfg["demolition"]["literature"]
    a = np.arange(0, 251)
    k = res.settings.k
    dee, yang = lit["deetman_2020_western_europe"], lit["yang_2022_netherlands"]
    lam_yang = yang["mean"] / (res.mean_lifetime / res.lam)
    fig, ax = plt.subplots(figsize=(style.WIDTH, 3.3))
    curves = [(f"Calibrated to CBS sloop (\u03bb {res.lam:.0f}, mean {res.mean_lifetime:.0f} yr)", res.lam, "-"),
              (f"Yang et al. 2022, NL (mean {yang['mean']} yr)", lam_yang, (0, (1, 1.5))),
              (f"Deetman et al. 2020, W. Europe (\u03bb {dee['scale']}, mean {dee['mean']} yr)", dee["scale"], (0, (4, 2)))]
    for label, lam, ls in curves:
        ax.plot(a, survival(a, k, lam), color="black", ls=ls, label=label)
    ax.set_xlim(0, 250)
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(style.PERCENT)
    ax.set_xlabel(f"Age (years); Weibull shape k = {k} for all curves")
    ax.set_ylabel("Share of dwellings still standing")
    ax.set_title("Share of dwellings still standing by age: this model and the literature")
    fig.legend(loc="outside lower center", ncol=1)       # no free corner: the curves cross every corner
    return fig


def new_dwellings(res, data):
    """Figure 1: new build per year by scenario, with CBS observations 2015-2025 (new build, and all additions)."""
    m = inputs.mutations(data).loc[2015:2025]
    fig, ax = plt.subplots(figsize=(style.WIDTH, 3.0))
    ax.set_ylim(0, 105)
    ax.plot(res.flows["S1"].index, res.flows["S1"]["new_dwellings"] / 1e3, color="black", lw=0.9, ls=(0, (3, 2)),
            label="S1 all additions (new build + conversions)")
    _scenario_lines(ax, {s: res.flows[s]["new_build"] for s in SCENARIOS}, scale=1e3)
    ax.scatter(m.index, m["Nieuwbouw_2"] / 1e3, s=12, color=style.OBSERVED, zorder=3, label="CBS nieuwbouw")
    ax.scatter(m.index, (m["Nieuwbouw_2"] + m["OverigeToevoeging_3"]) / 1e3, s=12, facecolor="white",
               edgecolor=style.OBSERVED, zorder=3, label="CBS nieuwbouw + overige toevoeging")
    ax.set_ylabel("New-built dwellings (thousands)")
    ax.set_title("Annual new build by scenario, with CBS observations 2015-2025")
    ax.set_xticks([2015, 2020, 2025, 2030, 2035, 2040, 2045, 2049])
    h, lab = ax.get_legend_handles_labels()
    keep = [i for i, t in enumerate(lab) if not t.startswith("S") or t.startswith("S1 all")]
    ax.legend([h[i] for i in keep], [lab[i] for i in keep], loc="upper right", borderaxespad=0.2)
    return fig


def floor_area(res):
    """A(t): new usable floor area (GO) per construction year, S0-S3. New build only (conversions excluded)."""
    fig, ax = plt.subplots(figsize=(style.WIDTH, 2.8))
    ax.set_ylim(0, res.flows["S1"]["new_floor_area_m2"].max() / 1e6 * 1.1)
    _scenario_lines(ax, {s: res.flows[s]["new_floor_area_m2"] for s in SCENARIOS}, scale=1e6)
    ax.set_ylabel("New floor area A(t)\n(million m2 GO)")
    ax.set_title("Annual new floor area needed by scenario, 2025-2049")
    ax.set_xticks(YEARS_TICKS)
    return fig


def new_build_and_floor_area(res, data):
    """Notebook 01: (a) new build per year and (b) new floor area A(t), S0-S3, construction years
    2025-2049. Panel a adds S1 all additions (dashed) and the CBS 2025 observation as a check point."""
    m = inputs.mutations(data).loc[2025]
    first = int(res.flows["S1"].index[0])
    fig, (a, b) = plt.subplots(2, 1, figsize=(style.WIDTH, 5.4), sharex=True)
    a.plot(res.flows["S1"].index, res.flows["S1"]["new_dwellings"] / 1e3, color="black", lw=0.9, ls=(0, (3, 2)),
           label="S1 all additions (new build + conversions)")
    _scenario_lines(a, {s: res.flows[s]["new_build"] for s in SCENARIOS}, scale=1e3)
    a.scatter([2025], [m["Nieuwbouw_2"] / 1e3], s=16, color=style.OBSERVED, zorder=3, label="CBS nieuwbouw 2025")
    a.scatter([2025], [(m["Nieuwbouw_2"] + m["OverigeToevoeging_3"]) / 1e3], s=16, facecolor="white",
              edgecolor=style.OBSERVED, zorder=3, label="CBS nieuwbouw + overige toevoeging 2025")
    a.set_ylim(0, 105)
    a.set_ylabel("New dwellings (thousands)")
    a.set_title("a  Annual new dwellings needed by scenario, 2025-2049")
    h, lab = a.get_legend_handles_labels()
    keep = [i for i, t in enumerate(lab) if not t.startswith("S") or t.startswith("S1 all")]
    a.legend([h[i] for i in keep], [lab[i] for i in keep], loc="upper right", borderaxespad=0.2)
    b.set_ylim(0, res.flows["S1"]["new_floor_area_m2"].max() / 1e6 * 1.1)
    _scenario_lines(b, {s: res.flows[s]["new_floor_area_m2"] for s in SCENARIOS}, scale=1e6)
    b.set_ylabel("New floor area A(t)\n(million m2 GO)")
    b.set_title("b  Annual new floor area needed by scenario, 2025-2049 (new build only)")
    b.set_xticks(YEARS_TICKS)
    b.set_xlim(left=first - 0.5)
    return fig


def household_paths(res):
    """Households H(t) in S0-S3."""
    fig, ax = plt.subplots(figsize=(style.WIDTH, 2.8))
    ax.set_ylim(8.3, 9.6)
    _scenario_lines(ax, res.paths, scale=1e6)
    ax.yaxis.set_major_formatter(style.ONE_DECIMAL)
    ax.set_ylabel("Private households (millions)")
    ax.set_title("Private households in the four scenarios, 2025-2050")
    ax.set_xticks([2025, 2030, 2035, 2040, 2045, 2050])
    return fig


def demolitions_by_period(res):
    """Figure S1: demolitions per year in S1 by construction period of the 2025 stock (sequential colours)."""
    d = res.stock["S1"].demolitions_by_cohort
    start = res.cohorts.table.set_index("class")["start"]
    period = pd.cut(start, bins=[0, 1905, 1945, 1975, 2005, np.inf], right=False,
                    labels=["before 1905", "1905-1944", "1945-1974", "1975-2004", "2005-2024"])
    groups = d[start.index].T.groupby(period.values, observed=True).sum().T
    groups["2025 or later"] = d["new (built 2025+)"]
    cols = style.period_colours(len(groups.columns))
    fig, ax = plt.subplots(figsize=(style.WIDTH, 3.0))
    (groups / 1e3).plot(kind="bar", stacked=True, ax=ax, color=cols, width=0.8, edgecolor="white", linewidth=0.4)
    ax.set_xticks(range(0, len(groups), 5), [str(y) for y in groups.index[::5]], rotation=0)
    ax.set_xlabel("")
    ax.set_ylim(0, groups.sum(axis=1).max() / 1e3 * 1.25)      # room for the legend above the bars
    ax.set_ylabel("Demolished dwellings (thousands)")
    ax.set_title("Annual demolitions in S1 by construction period of the dwellings, 2025-2049")
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h[::-1], lab[::-1], title="Built", loc="upper left", ncol=2)
    return fig


# ----------------------------------------------------------------------------- notebook 02: materials
def material_demand(res):
    """(a) Cumulative S1 mass by material group (log axis; open = no emission factor); (b) total mass per year."""
    mat = res.materials
    f = res.flows["S1"]
    cum = pd.Series({m: f[mass_col(m)].sum() / 1e6 for m in mat.mi.index}).sort_values()
    col = style.material_colours(mat.table)
    fig, (a, b) = plt.subplots(1, 2, figsize=(style.WIDTH, 3.2), gridspec_kw={"width_ratios": [1.1, 1]})
    y = np.arange(len(cum))
    a.hlines(y, cum.min() / 2, cum.values, color="#E5E5E5", lw=0.8, zorder=1)
    for i, (m, v) in enumerate(cum.items()):
        inc = m in mat.included
        a.scatter(v, i, s=28, color=col[m] if inc else "white", edgecolor=col[m], linewidth=1.2, zorder=3)
        a.annotate(f"{v:,.1f}" if v < 10 else f"{v:,.0f}", (v, i), xytext=(5, 0), textcoords="offset points",
                   va="center", fontsize=7)
    a.set_yticks(y, [mat.name(m) for m in cum.index])
    a.set_xscale("log")
    a.set_xlim(cum.min() / 2, cum.max() * 4)
    a.set_xlabel("Material demand 2025-2049\n(Mt, log scale)")
    a.set_title("a  Total material demand in S1,\n    2025-2049")
    grey = "#4D4D4D"
    a.legend([plt.Line2D([], [], ls="", marker="o", ms=5, color=grey),
              plt.Line2D([], [], ls="", marker="o", ms=5, markerfacecolor="white", markeredgecolor=grey)],
             ["with emission factor", "no emission factor"], loc="lower right", handletextpad=0.2)
    a.grid(axis="x", which="major")
    a.grid(axis="y", visible=False)
    b.set_ylim(0, res.flows["S1"]["mass_t_all"].max() / 1e6 * 1.1)
    _scenario_lines(b, {s: res.flows[s]["mass_t_all"] for s in SCENARIOS}, scale=1e6)
    b.set_ylabel("Total material demand (Mt)")
    b.set_title("b  Annual material demand\n    by scenario, 2025-2049")
    b.set_xticks([2025, 2035, 2045])
    return fig


def material_demand_overview(res):
    """Notebook 02: (a) cumulative S1 demand by material (log axis), (b) total demand per year by
    scenario, (c) share of S1 demand by dwelling type. No split by emission factor: that is notebook 03."""
    mat, f = res.materials, res.flows["S1"]
    cum = pd.Series({m: f[mass_col(m)].sum() / 1e6 for m in mat.mi.index}).sort_values()       # t -> Mt
    col = style.material_colours(mat.table)
    fig = plt.figure(figsize=(style.WIDTH, 5.9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1], height_ratios=[1.25, 1])
    a, b, c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])

    y = np.arange(len(cum))
    a.hlines(y, cum.min() / 2, cum.values, color="#E5E5E5", lw=0.8, zorder=1)
    a.scatter(cum.values, y, s=28, color=[col[m] for m in cum.index], zorder=3)
    for i, v in enumerate(cum.values):
        a.annotate(f"{v:,.1f}" if v < 10 else f"{v:,.0f}", (v, i), xytext=(5, 0), textcoords="offset points",
                   va="center", fontsize=7)
    a.set_yticks(y, [mat.name(m) for m in cum.index])
    a.set_xscale("log")
    a.set_xlim(cum.min() / 2, cum.max() * 4)
    a.set_xlabel("Material demand 2025-2049\n(Mt, log scale)")
    a.set_title("a  Total material demand in S1\n    by material, 2025-2049")
    style.material_legend(a, mat.table, loc="lower right", fontsize=7, handlelength=1.0, borderaxespad=0.2)
    a.grid(axis="x", which="major")
    a.grid(axis="y", visible=False)

    b.set_ylim(0, f["mass_t_all"].max() / 1e6 * 1.1)
    _scenario_lines(b, {s: res.flows[s]["mass_t_all"] for s in SCENARIOS}, scale=1e6)
    b.set_ylabel("Total material demand (Mt)")
    b.set_title("b  Annual material demand\n    by scenario, 2025-2049")
    b.set_xticks([2025, 2035, 2045])

    d = demand_by_type(mat, f["new_floor_area_m2"].sum())
    wedges, _ = c.pie(d["mass_t"], colors=[style.DWELLING_TYPE[t] for t in d.index], startangle=90,
                      counterclock=False, wedgeprops={"edgecolor": "white", "linewidth": 1.5})
    dark = {"vrijstaand", "appartement"}                        # dark slices get white text
    for w, (t, share) in zip(wedges, d["share"].items()):
        mid = np.deg2rad((w.theta1 + w.theta2) / 2)
        c.text(0.65 * np.cos(mid), 0.65 * np.sin(mid), f"{share:.0%}", ha="center", va="center", fontsize=9,
               fontweight="bold", color="white" if t in dark else "black")
    c.legend(wedges, [TYPE_NAMES[t] for t in d.index], title="Dwelling type", loc="center left",
             bbox_to_anchor=(0.92, 0.5), alignment="left")
    c.set_title("c  Share of total material demand in S1 by dwelling type, 2025-2049", loc="center")
    return fig


# ----------------------------------------------------------------------------- notebook 03: emissions
def emissions_by_material(res, ax=None):
    """Cumulative S1 emissions by material (Mt CO2e), all materials. The groups without a single emission factor use
    their average factor (marked in the label); 'other' has no factor and is not shown."""
    mat, f, avg = res.materials, res.flows["S1"], res.factors.averaged
    col = style.material_colours(mat.table)
    em = {m: f[f"emissions_tco2e_{m}"].sum() / 1e6 for m in mat.included}
    em.update({m: f[mass_col(m)].sum() * avg[m] / 1e6 for m in avg.index})
    em = pd.Series(em).sort_values()
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(style.WIDTH, 3.0))
    y = np.arange(len(em))
    ax.barh(y, em.values, color=[col[m] for m in em.index], height=0.7)
    for yi, v in zip(y, em.values):
        ax.annotate(f"{v:,.2f}", (v, yi), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7)
    ax.set_yticks(y, [mat.name(m) + (" (average factor)" if m in avg.index else "") for m in em.index])
    ax.set_xlabel("Cumulative emissions 2025-2049 (Mt CO2e)")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_title("Cumulative emissions by material in S1, 2025-2049")
    style.material_legend(ax, mat.table, loc="lower right", title="Material type")
    if own:
        return fig


def emissions_annual(res, ax=None, legend_below: bool = False, band: bool = True):
    """E(t) per scenario, all materials (average factors included); for S1 a band with the groups without a single
    factor at their low and high factor (band=False leaves the band and the legend out)."""
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(style.WIDTH, 2.8))
    f = res.flows["S1"]
    top = f["emissions_total_tco2e"]
    if band:
        top = f["emissions_tco2e"] + f["emissions_excluded_high_tco2e"]
        ax.fill_between(f.index, (f["emissions_tco2e"] + f["emissions_excluded_low_tco2e"]) / 1e6, top / 1e6,
                        color=style.SCENARIO["S1"], alpha=0.12, lw=0, label="S1, low to high factor")
    ax.set_ylim(0, top.max() / 1e6 * 1.08)
    _scenario_lines(ax, {s: res.flows[s]["emissions_total_tco2e"] for s in SCENARIOS}, scale=1e6)
    ax.set_ylabel("Total emissions (Mt CO2e)")
    ax.set_xticks(YEARS_TICKS)
    ax.set_title("Annual emissions by scenario, 2025-2049")
    if not band:
        return fig if own else None
    s1_line = next(l for l in ax.get_lines() if l.get_label() == "S1")
    handles, labels = [s1_line, ax.collections[0]], ["S1, average factor", "S1, low to high factor"]
    if legend_below:
        ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    else:
        ax.legend(handles, labels, loc="upper right", **style.LEGEND_FRAME)
    if own:
        return fig


def benchmark(res, data):
    """Emissions per m2 gross floor area against the DGBC/NIBE range and the RMI value."""
    cfg = data.cfg
    f = res.flows["S1"].sum()
    g = inputs.gross_ratio(data, res.materials.type_weights)["used"]
    gross = f["new_floor_area_m2"] / g
    vals = {"All materials (average factor)": (f["emissions_total_tco2e"] * 1000 / gross,) * 2,
            "Low to high factor": ((f["emissions_tco2e"] + f["emissions_excluded_low_tco2e"]) * 1000 / gross,
                                                 (f["emissions_tco2e"] + f["emissions_excluded_high_tco2e"]) * 1000 / gross)}
    bm = cfg["benchmarks"]["dgbc_nibe_A1A5_kgco2e_per_m2_gross"]
    rmi = cfg["benchmarks"]["rmi_A1A3_kgco2e_per_m2"]["value"]
    fig, ax = plt.subplots(figsize=(style.WIDTH, 2.3))
    ax.axvspan(bm["low"], bm["high"], color=style.BENCHMARK, lw=0, label=f"DGBC/NIBE A1-A5 range {bm['low']}-{bm['high']}")
    ax.axvline(bm["value"], color="#7F7F7F", lw=0.8, ls=(0, (3, 2)), label=f"DGBC/NIBE {bm['value']}")
    ax.axvline(rmi, color="#7F7F7F", lw=0.8, ls=(0, (1, 1.5)), label=f"RMI A1-A3 {rmi}")
    for i, (name, (lo, hi)) in enumerate(vals.items()):
        ax.plot([lo, hi], [i, i], color="black", lw=2, solid_capstyle="butt")
        ax.scatter([lo, hi] if lo != hi else [lo], [i] * (2 if lo != hi else 1), color="black", s=18, zorder=3)
        if lo == hi:
            ax.annotate(f"{lo:,.0f}", (hi, i), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7.5)
        else:                       # a range: label above the middle, clear of the reference lines
            ax.annotate(f"{lo:,.0f}-{hi:,.0f}", ((lo + hi) / 2, i), xytext=(0, 6), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.5)
    ax.set_yticks(range(len(vals)), list(vals))
    ax.set_ylim(-0.6, len(vals) - 0.4)
    ax.set_xlim(100, 420)
    ax.set_title("Emissions per m2 of new housing compared with benchmarks")
    ax.set_xlabel("Emissions per gross floor area, A1-A3 (kg CO2e per m2)")
    ax.grid(axis="y", visible=False)
    fig.legend(loc="outside lower center", ncol=3)
    return fig


def fig2_materials_emissions(res):
    """Figure 2: (a) emissions by material, (b) emissions per year, (c) cumulative emissions by scenario with range."""
    fig = plt.figure(figsize=(style.WIDTH, 5.4))
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.15, 1])      # separate, so long labels in a do not squeeze b, c
    a = top.subplots()
    b, c = bottom.subplots(1, 2, gridspec_kw={"width_ratios": [1.3, 1]})
    emissions_by_material(res, ax=a)
    a.set_title("a  Cumulative emissions by material in S1, 2025-2049")
    emissions_annual(res, ax=b, legend_below=True)
    b.set_title("b  Annual emissions by scenario")
    b.set_xticks([2025, 2035, 2045])
    cum = pd.Series({s: res.flows[s]["emissions_total_tco2e"].sum() / 1e6 for s in SCENARIOS})
    x = np.arange(len(cum))
    c.bar(x, cum, color=[style.SCENARIO[s] for s in cum.index], width=0.6)
    f1 = res.flows["S1"]                     # range on S1 only: groups without a single factor at low / high
    low, high = ((f1["emissions_tco2e"] + f1[f"emissions_excluded_{k}_tco2e"]).sum() / 1e6 for k in ("low", "high"))
    i1 = cum.index.get_loc("S1")
    c.errorbar(i1, cum["S1"], yerr=[[cum["S1"] - low], [high - cum["S1"]]], fmt="none", ecolor="#4D4D4D",
               capsize=3, lw=0.9)
    for xi, (s, v) in zip(x, cum.items()):      # value above the bar (S1: above the error bar)
        c.annotate(f"{v:,.2f}", (xi, high if s == "S1" else v), xytext=(0, 3), textcoords="offset points",
                   ha="center", va="bottom", fontsize=7.5)
    c.set_ylim(0, high * 1.12)
    c.set_xticks(x, cum.index)
    c.set_ylabel("Cumulative emissions\n2025-2049 (Mt CO2e)")
    c.set_title("c  Cumulative emissions\n    by scenario")
    return fig


# ----------------------------------------------------------------------------- notebook 04: scenarios
def additions(res):
    """Notebook 04: dwellings added to the stock per year (new build + conversions), S0-S3."""
    fig, ax = plt.subplots(figsize=(style.WIDTH, 2.8))
    ax.set_ylim(0, res.flows["S1"]["new_dwellings"].max() / 1e3 * 1.1)
    _scenario_lines(ax, {s: res.flows[s]["new_dwellings"] for s in SCENARIOS}, scale=1e3)
    ax.set_ylabel("Additional dwellings (thousands)")
    ax.set_title("Annual additional dwellings by scenario, 2025-2049")
    ax.set_xticks(YEARS_TICKS)
    return fig


def fig3_attribution(res, metric: str = "emissions_total_tco2e", unit: float = 1e6, what: str = "emissions",
                     unit_label: str = "Mt CO2e"):
    """Figure 3: total S1 emissions attributed to replacement, household size and population. (a) one line per
    driver and the S1 total (lines, not stacked bars, because the household-size effect is slightly negative in the last years);
    (b) cumulative."""
    att = res.attribution[metric]
    parts = parts_of(att)
    fig, (a, b) = plt.subplots(1, 2, figsize=(style.WIDTH, 3.0), gridspec_kw={"width_ratios": [1.5, 1]})
    a.axhline(0, color="#7F7F7F", lw=0.7)
    a.plot(att.index, att["total_S1"] / unit, color="black", label="S1 total")
    for part in parts:
        a.plot(att.index, att[part] / unit, color=style.PART[part], label=style.PART_LABEL[part])
    a.set_xticks(YEARS_TICKS)
    a.set_ylabel(f"Total {what} ({unit_label})")
    a.set_title(f"a  Annual {what} in S1 by driver,\n    2025-2049")
    a.legend(loc="upper right")
    cum = att[parts].sum() / unit
    total = att["total_S1"].sum() / unit
    y = range(len(parts))[::-1]
    b.barh(y, cum.values, color=[style.PART[p] for p in parts], height=0.6)
    for i, (p, v) in zip(y, cum.items()):
        b.annotate(f"{v:,.2f}\n({v / total:.2%})", (max(v, 0), i), xytext=(3, 0), textcoords="offset points",
                   va="center", fontsize=7.5)
    b.set_yticks(y, [style.PART_LABEL[p] for p in parts])
    b.set_xlim(min(0, cum.min() * 1.2), cum.max() * 1.45)
    b.set_xlabel(f"Cumulative {what}\n2025-2049 ({unit_label})")
    b.set_title(f"b  Cumulative {what} by driver\n    (S1 = {total:,.2f} {unit_label})")
    b.grid(axis="x")
    b.grid(axis="y", visible=False)
    return fig


def fig4_sensitivity(sens: pd.DataFrame, clip: float = 80.0):
    """Change in cumulative S1 emissions (%) in each one-at-a-time test, largest effect first. Bars beyond `clip`
    are cut there and marked '>' with their value."""
    s = sens[sens["case"] != "central"]
    col = "change_S1_metric_pct"
    order = s.groupby("input")[col].apply(lambda x: x.abs().max()).sort_values(ascending=False).index
    ypos = {name: i for i, name in enumerate(order)}
    fig, ax = plt.subplots(figsize=(style.WIDTH, 4.2))
    for _, r in s.iterrows():
        y = ypos[r["input"]] + {"low": -0.18, "high": 0.18, "variant": 0.0}[r["case"]]
        v = r[col]
        shown = float(np.clip(v, -clip, clip))
        ax.barh(y, shown, height=0.34, color=style.CASE[r["case"]])
        ax.annotate(f"{v:+.2f}%" + (" >" if abs(v) > clip else ""), (shown, y), xytext=(3 if shown >= 0 else -3, 0),
                    textcoords="offset points", ha="left" if shown >= 0 else "right", va="center", fontsize=7)
    ax.axvline(0, color="black", lw=0.7)
    ax.set_yticks(list(ypos.values()), list(ypos))
    ax.set_ylim(len(ypos) - 0.4, -0.6)
    ax.set_xlim(-clip * 0.75, clip * 1.3)
    ax.set_title("Change in cumulative emissions 2025-2049 (%)")
    ax.set_xlabel("Difference from the central S1 result (%)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x")
    names = {"low": "low case", "high": "high case", "variant": "single variant"}
    used = [c for c in names if (s["case"] == c).any()]
    handles = [plt.Rectangle((0, 0), 1, 1, color=style.CASE[c]) for c in used]
    fig.legend(handles, [names[c] for c in used], loc="outside lower center", ncol=len(used))
    return fig


# ----------------------------------------------------------------------------- all
def make_all(res, sens: pd.DataFrame | None, data, folder=OUT_FIGURES) -> dict:
    """Draw and save every figure (PNG 300 dpi + SVG). Returns name -> figure."""
    style.apply()
    figs = {
        "fig1_new_dwellings": new_dwellings(res, data),
        "fig2_materials_emissions": fig2_materials_emissions(res),
        "fig3_attribution": fig3_attribution(res),
        "figS1_demolitions_by_period": demolitions_by_period(res),
        "nb01_households": households(res),
        "nb01_survival": survival_curve(res, data.cfg),
        "nb01_household_paths": household_paths(res),
        "nb01_floor_area": floor_area(res),
        "nb04_additions": additions(res),
        "nb02_material_demand": material_demand(res),
        "nb03_emissions_by_material": emissions_by_material(res),
        "nb03_emissions_annual": emissions_annual(res),
        "nb03_benchmark": benchmark(res, data),
    }
    if sens is not None:
        figs["fig4_sensitivity"] = fig4_sensitivity(sens)
    for name, fig in figs.items():
        style.save(fig, name, folder)
        plt.close(fig)
    return figs
