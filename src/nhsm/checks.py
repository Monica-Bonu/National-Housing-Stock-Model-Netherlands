"""Model checks and plausibility tests (criteria: `pass_criteria` and `benchmarks` in config/parameters.yaml)."""

from __future__ import annotations

import pandas as pd

from . import inputs, materials, survival
from .attribution import parts_of
from .inputs import InputData


def run_checks(data: InputData, res) -> pd.DataFrame:
    """One row per check: value, criterion, result ('pass', 'FAIL' or 'info') and a note."""
    cfg = data.cfg
    pc = cfg["pass_criteria"]
    rows = []

    def add(name, value, criterion, passed, note=""):
        rows.append({"check": name, "value": value, "criterion": criterion,
                     "result": ("pass" if passed else "FAIL") if passed is not None else "info", "note": note})

    mb = max(r.table["mass_balance_error"].abs().max() for r in res.stock.values())
    add("Mass balance, max |error| over all years and scenarios (dwellings)", mb,
        f"< {pc['mass_balance_abs_dwellings']:g}", mb < pc["mass_balance_abs_dwellings"])

    coh = res.cohorts
    dem = survival.demolitions(coh.stock, coh.age_2025, res.settings.k, res.lam, res.protect).sum()
    rel = abs(dem / res.calib_target - 1)
    add("Calibration: modelled 2025 demolitions vs target (relative error)", rel,
        f"< {pc['calibration_rel']:g}", rel < pc["calibration_rel"],
        f"target {res.calib_target:,.0f} = mean CBS sloop {cfg['demolition']['calibration']['years']}")

    worst = 0.0
    for df in res.attribution.values():
        tot = df["total_S1"].sum()
        if tot:
            worst = max(worst, abs((df[parts_of(df)].sum(axis=1).sum() - tot) / tot))
    add("Split: replacement + household size + population = S1 (max relative gap)", worst,
        f"< {pc['attribution_abs']:g}", worst < pc["attribution_abs"])

    s0 = res.stock["S0"].table
    gap = float((s0["new_dwellings"] - s0["demolitions"] - s0["other_withdrawals"]).abs().max())
    add("S0: additions = demolitions + other withdrawals every year (max |gap|, dwellings)", gap, "< 1e-6", gap < 1e-6)

    m = inputs.mutations(data)
    y = pc["cbs_check_year"]
    t1 = res.stock["S1"].table
    nb, ot = float(m.loc[y, "Nieuwbouw_2"]), float(m.loc[y, "OverigeToevoeging_3"])
    built, added = float(t1.loc[y, "new_build"]), float(t1.loc[y, "new_dwellings"])
    tol = pc["n2025_vs_cbs_rel"]
    add(f"New build {y}: modelled vs CBS nieuwbouw {y} (relative difference)", built / nb - 1, f"within +/-{tol:.0%}",
        abs(built / nb - 1) <= tol,
        f"model {built:,.0f} vs CBS {nb:,.0f}; new build = (1 - c) N(t), c = {res.conversion_share:.1%} conversions")
    add(f"All additions N({y}): modelled vs CBS nieuwbouw + overige toevoeging {y}", added / (nb + ot) - 1,
        f"within +/-{tol:.0%}", abs(added / (nb + ot) - 1) <= tol, f"model {added:,.0f} vs CBS {nb + ot:,.0f}")

    dem_model = float(res.stock["S1"].table.loc[y, "demolitions"])
    sloop = float(m.loc[y, "Sloop_6"])
    add(f"Demolitions {y}: modelled vs CBS sloop {y} (out of sample)", dem_model / sloop - 1, "information", None,
        f"model {dem_model:,.0f} vs CBS {sloop:,.0f}")

    add("Dwellings per household r (expected just below 1)", float(res.r.iloc[0]), "< 1", float(res.r.iloc[0]) < 1)

    lit = cfg["demolition"]["literature"]
    add("Implied mean lifetime vs literature (years)", res.mean_lifetime, "information", None,
        f"Deetman et al. 2020 W. Europe {lit['deetman_2020_western_europe']['mean']} yr; "
        f"Yang et al. 2022 NL {lit['yang_2022_netherlands']['mean']} yr; calibrated lambda {res.lam:.1f}")

    if res.factors is not None:
        f = res.flows["S1"]
        mat = res.materials
        g = inputs.gross_ratio(data, mat.type_weights)
        gross = f["new_floor_area_m2"].sum() / g["used"]
        per_m2 = f["emissions_total_tco2e"].sum() * 1000 / gross      # all materials, average factors included
        lo_x = (f["emissions_tco2e"].sum() + f["emissions_excluded_low_tco2e"].sum()) * 1000 / gross
        hi_x = (f["emissions_tco2e"].sum() + f["emissions_excluded_high_tco2e"].sum()) * 1000 / gross
        bm = cfg["benchmarks"]["dgbc_nibe_A1A5_kgco2e_per_m2_gross"]
        add("Emissions per m2 gross floor area (kg CO2e, A1-A3, all materials) within DGBC/NIBE range",
            per_m2, f"{bm['low']}-{bm['high']}", bm["low"] <= per_m2 <= bm["high"],
            f"A1-A5 benchmark {bm['value']} ({bm['low']}-{bm['high']}); g = {g['used']:.3f}")
        add("Emissions per m2 gross, groups without a single factor at their high factor, within DGBC/NIBE range", hi_x,
            f"{bm['low']}-{bm['high']}", bm["low"] <= hi_x <= bm["high"],
            f"at their low factor {lo_x:.0f}; other construction minerals (sand to sand-lime brick) and other metals (steel to aluminium)")
        rmi = cfg["benchmarks"]["rmi_A1A3_kgco2e_per_m2"]["value"]
        add("Emissions per m2 gross vs RMI A1-A3 low-rise benchmark (ratio)", per_m2 / rmi, "information", None,
            f"RMI {rmi} kg CO2e/m2 (US/Canada/Europe)")
        add("Usable/gross floor-area ratio g: Van Oorschot form factors vs PBL", g["van_oorschot"], "information", None,
            f"PBL RUDIFUN {g['pbl']}; used: {cfg['gross_floor_area'].get('use', 'pbl')}")
        add("Share of material mass with a single emission-factor dataset", mat.mi[mat.included].sum() / mat.mi.sum(),
            "information", None, "no single dataset: " + ", ".join(mat.excluded["material"]))
        pl = materials.plausibility(data, mat.type_weights)
        add("Material intensity, 6 materials: Deetman/Marinova vs Van Oorschot (ratio)", pl.loc["six materials", "ratio"],
            "information", None, f"{pl.loc['six materials', 'deetman_marinova']:.0f} vs "
            f"{pl.loc['six materials', 'van_oorschot']:.0f} kg/m2 GO (Table B3 vs B1, same type weights)")
        lit = data.cfg["material_intensity"]["literature"]["sprecher_2022_residential"]
        add("Total material intensity (kg/m2 GO, all 13 groups) vs Sprecher et al. 2022 range of type averages",
            float(mat.mi.sum()), "information", None,
            f"Sprecher {lit['total_range'][0]:,}-{lit['total_range'][1]:,} kg/m2 (demolished buildings); "
            f"concrete {mat.mi['beton']:.0f} vs {lit['kg_per_m2']['beton']} kg/m2")
    return pd.DataFrame(rows)
