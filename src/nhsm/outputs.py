"""Result tables (CSV), the filled-in parameter register and the decision log."""

from __future__ import annotations

import datetime as dt

import pandas as pd

from . import OUT_TABLES, __version__, inputs, materials
from .attribution import parts_of
from .emissions import intensities, long_flows
from .inputs import InputData

SCEN = ("S0", "S1", "S2", "S3")

# ----------------------------------------------------------------------------- decision log
def decision_log(data: InputData) -> pd.DataFrame:
    """The decision log, kept as data in data/manual/decision_log.csv."""
    return data.manual["decision_log"]


# ----------------------------------------------------------------------------- register
def register(data: InputData, res) -> pd.DataFrame:
    cfg = data.cfg
    hh = res.households
    fa = res.floor_area
    coh = res.cohorts
    mat = res.materials
    d = cfg["demolition"]
    today = str(cfg["demolition"]["date_set"])
    rows = [
        ("Private households, 1 Jan 2025", "H(2025)", f"{hh['H'].iloc[0]:,.0f}", "households", "CBS 86030NED", "Set"),
        ("People in private households, 1 Jan 2025", "P(2025)", f"{hh['P'].iloc[0]:,.0f}", "persons", "CBS 86030NED", "Set"),
        ("Household size 2025 (unrounded)", "h(2025)", f"{hh['h'].iloc[0]:.4f}", "persons/household", "P/H, CBS 86030NED", "Calculated"),
        ("Dwelling stock, 1 Jan 2025", "S2025", f"{inputs.dwelling_stock_2025(data):,.0f}", "dwellings",
         "CBS 82550NED national total (= 81955NED eindstand 2024)", "Set"),
        ("Dwellings per household", "r", f"{res.r.iloc[0]:.5f}", "-", "S2025 / H(2025)", "Calculated"),
        ("Construction periods and build years", "-",
         f"{len(coh.table)} classes as {len(coh.cohort)} cohorts "
         f"({'single build years, mid-year' if len(coh.cohort) > len(coh.table) else 'midpoints'}); "
         f"oldest class {coh.table['build_year'].iloc[0]:.0f}", "year",
         "CBS 82550NED; oldest build year own assumption", "Set"),
        ("Weibull shape", "k", f"{res.settings.k}", "-", d["k"]["source"], "Set"),
        ("Weibull scale", "lambda", f"{res.lam:.2f}", "years",
         f"Calibrated: modelled 2025 demolitions = {res.calib_target:,.0f} (mean CBS sloop "
         f"{d['calibration']['years'][0]}-{d['calibration']['years'][1]}, 82235NED)", "Set"),
        ("Implied mean lifetime", "-", f"{res.mean_lifetime:.1f}", "years", "lambda * Gamma(1 + 1/k)", "Calculated"),
        ("Mean lifetime in the literature", "-",
         f"{d['literature']['deetman_2020_western_europe']['mean']} (W. Europe); {d['literature']['yang_2022_netherlands']['mean']} (NL)",
         "years", "Deetman et al. 2020 Table 3; Yang et al. 2022 section 2.2.1", "Set"),
        ("Conversions as share of additions", "c", f"{res.conversion_share:.4f}", "-",
         f"CBS 82235NED overige toevoeging / (nieuwbouw + overige toevoeging), "
         f"{cfg['conversions']['years'][0]}-{cfg['conversions']['years'][1]}", "Calculated"),
        ("Other withdrawals per year, share of the stock", "o", f"{res.withdrawal_rate:.6f}", "-",
         f"CBS 82235NED overige onttrekking / stock on 1 January, "
         f"{cfg['other_withdrawals']['years'][0]}-{cfg['other_withdrawals']['years'][1]}", "Calculated"),
        ("Material use of a conversion (share of new build)", "-", f"{cfg['conversions']['mi_factor']}", "-",
         "Own assumption", "Set"),
        ("Usable floor area per new dwelling", "a_new", f"{fa.a_new:.1f}", "m2 GO",
         "CBS 82550NED, class 2015-2024, stock 1 Jan 2026", "Set"),
        ("Dwelling-type shares in new construction (floor area)", "w_j",
         "; ".join(f"{r.type} {r.w:.3f}" for r in mat.type_weights.itertuples()), "-",
         "CBS 82550NED (single/multi) x Van Oorschot et al. App. C (within)", "Set"),
        ("Material intensities, weighted, all 13 groups", "MI_m", f"{mat.mi.sum():.1f}", "kg/m2 GO",
         "Van Oorschot et al. (2020) Table B1, post-2000", "Set"),
        ("Material intensities, included materials", "MI_m", f"{mat.mi[mat.included].sum():.1f}", "kg/m2 GO",
         "Materials with an OEKOBAUDAT dataset", "Set"),
        ("Emission factor per material (OEKOBAUDAT dataset)", "EF_m",
         "see outputs/tables/materials.csv" if res.factors is not None else "pending", "kg CO2e/kg",
         "OEKOBAUDAT 2024-III, GWP-fossil + GWP-luluc, A1-A3", "Set" if res.factors is not None else "Pending"),
        ("Benchmark A1-A5 per m2 gross", "-", "286 (190-373)", "kg CO2e/m2", "DGBC/NIBE v1.1", "Set"),
        ("Ratio usable to gross floor area", "g", f"{inputs.gross_ratio(data, mat.type_weights)['used']:.4f}", "-",
         (cfg["gross_floor_area"]["van_oorschot_source"] + "; PBL RUDIFUN 2022: "
          + str(cfg["gross_floor_area"]["g"])) if cfg["gross_floor_area"].get("use") == "van_oorschot"
         else "PBL RUDIFUN 2022", "Calculated"),
        ("Household forecast intervals (sensitivity)", "h, P", "67% interval bounds", "-",
         cfg["household_intervals"]["source"], "Set"),
        ("Pass criteria for model checks", "-", "see outputs/tables/checks.csv", "-", "Own choice", "Set"),
        ("Low and high values for sensitivity tests", "-", "see outputs/tables/sensitivity.csv", "-", "config/parameters.yaml", "Set"),
        ("Download date and version of each data file", "-", "see outputs/tables/data_log.csv", "-", "data/raw/data_log.csv", "Set"),
        ("Publication year of Van Oorschot et al.", "-", "2020 (draft Nov 2020; on cbs.nl 2021)", "-",
         "Title page and PDF metadata", "Verified"),
    ]
    df = pd.DataFrame(rows, columns=["Item", "Symbol", "Value", "Unit", "Source", "Status"])
    df["Date set"] = today
    return df


# ----------------------------------------------------------------------------- tables
def scenario_table(res, s: str) -> pd.DataFrame:
    st = res.stock[s].table
    fl = res.flows[s]
    extra = [c for c in fl.columns if c not in st.columns]
    t = st.join(fl[extra])
    t.insert(0, "households_next", res.paths[s].shift(-1).reindex(t.index))
    return t


def summary(data: InputData, res) -> pd.DataFrame:
    cfg = data.cfg
    rows = []
    for s in SCEN:
        f = res.flows[s]
        row = {"scenario": s, **{f"cum_{c}": f[c].sum() for c in f.columns if c != "extra_vacancy_next"}}
        if "emissions_tco2e" in f:
            g = inputs.gross_ratio(data, res.materials.type_weights)["used"]
            total = f.sum().to_frame().T.assign(emissions_tco2e=f["emissions_total_tco2e"].sum())      # all materials
            it = intensities(total, g).iloc[0]
            row.update({f"avg_{k}": v for k, v in it.items()})
        rows.append(row)
    return pd.DataFrame(rows).set_index("scenario")


def attribution_cumulative(res) -> pd.DataFrame:
    rows = []
    for metric, df in res.attribution.items():
        tot = {k: float(v.sum()) for k, v in df.items()}
        rows.append({"metric": metric, **tot, **{f"share_{p}": tot[p] / tot["total_S1"] for p in parts_of(tot)}})
    return pd.DataFrame(rows).set_index("metric")


def materials_table(res) -> pd.DataFrame:
    mat, fac = res.materials, res.factors
    t = pd.DataFrame({"material": mat.mi.index, "name": mat.table.loc[mat.mi.index, "name"].to_numpy(),
                      "mi_weighted_kg_per_m2_GO": mat.mi.to_numpy()})
    t["included"] = t["material"].isin(mat.included)
    t["share_of_mass"] = t["mi_weighted_kg_per_m2_GO"] / t["mi_weighted_kg_per_m2_GO"].sum()
    ef_file = fac.table if fac is not None else None
    if ef_file is not None:
        t["ef_dataset"] = t["material"].map(ef_file["ef_dataset"])
        t["ef_kgco2e_per_kg"] = t["material"].map(fac.ef)
        t["kgco2e_per_m2_GO"] = t["mi_weighted_kg_per_m2_GO"] * t["ef_kgco2e_per_kg"]
        for c in ("ef_low", "ef_high", "ef_low_dataset", "ef_high_dataset"):
            t[c] = t["material"].map(ef_file[c])
        t["bound_low_kgco2e_per_kg"] = t["material"].map(ef_file["bound_low"])
        t["bound_high_kgco2e_per_kg"] = t["material"].map(ef_file["bound_high"])
        t["ef_average_kgco2e_per_kg"] = t["material"].map(fac.averaged)      # used for the groups without a dataset
        t["note"] = t["material"].map(ef_file["notes"])
    return t


def tables(data: InputData, res, sens: pd.DataFrame | None, chk: pd.DataFrame) -> dict:
    """Every result table: name -> (DataFrame, write the index?). Used by write_all and the regression tests."""
    out = {}

    def save(name, df, index=True):
        out[name] = (df, index)

    hh = res.households.copy()
    for s, H in res.paths.items():
        hh[f"H_{s}"] = H
    hh["r"] = res.r
    save("households_and_scenarios", hh)
    ct = res.cohorts.table.copy()
    ct["demolitions_2025"] = res.stock["S1"].demolitions_by_cohort.iloc[0][ct["class"]].to_numpy()
    ct["demolition_rate_2025"] = ct["demolitions_2025"] / ct["stock_2025"]
    save("cohorts_2025", ct, index=False)
    save("calibration", pd.DataFrame([{"k": res.settings.k, "lambda": res.lam, "mean_lifetime": res.mean_lifetime,
                                       "target_demolitions_2025": res.calib_target}]), index=False)
    for s in SCEN:
        save(f"results_{s}", scenario_table(res, s))
    save("demolitions_by_cohort_S1", res.stock["S1"].demolitions_by_cohort)
    save("summary_cumulative_2025_2049", summary(data, res))
    save("attribution_cumulative", attribution_cumulative(res))
    for metric in ("new_dwellings", "new_build", "mass_t_all", "mass_t_included", "emissions_tco2e",
                   "emissions_total_tco2e"):
        if metric in res.attribution:
            save(f"attribution_annual_{metric}", res.attribution[metric])
    save("materials", materials_table(res), index=False)
    save("material_flows_long", long_flows(res.flows, res.materials, res.factors), index=False)
    save("mi_plausibility", materials.plausibility(data, res.materials.type_weights).rename_axis("material"))
    save("mi_literature_check", materials.literature_check(data, res.materials.mi).rename_axis("material"))
    save("dwelling_type_weights", res.materials.type_weights, index=False)
    if sens is not None:
        save("sensitivity", sens, index=False)
    save("checks", chk, index=False)
    save("parameter_register", register(data, res), index=False)
    save("decision_log", decision_log(data), index=False)
    save("data_log", data.data_log, index=False)
    meta = pd.DataFrame([{"model": "nhsm", "version": __version__,
                          "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                          "ef_available": res.factors is not None}])
    save("run_info", meta, index=False)
    return out


def write_all(data: InputData, res, sens: pd.DataFrame | None, chk: pd.DataFrame) -> dict:
    """Write every table of `tables` to outputs/tables (CSV). Returns name -> DataFrame."""
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, (df, index) in tables(data, res, sens, chk).items():
        df.to_csv(OUT_TABLES / f"{name}.csv", index=index)
        out[name] = df
    return out
