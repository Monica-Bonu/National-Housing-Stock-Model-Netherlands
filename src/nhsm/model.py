"""One full model run: inputs -> S0-S3 stock runs -> materials -> emissions -> attribution."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import attribution, emissions, inputs, materials, survival
from .inputs import InputData
from .scenarios import SCENARIOS, household_paths
from .stock import StockResult, run_stock


@dataclass(frozen=True)
class Settings:
    """Everything that may change between a central run and a sensitivity run."""
    label: str = "central"
    k: float = 2.95
    oldest_build_year: float = 1800
    calib_target: float | None = None      # None -> CBS mean sloop over calibration years
    r_drift: float = 0.0                   # relative change of r by 2050 (linear)
    a_new: float | None = None             # None -> from CBS 82550NED
    protect_pre1905: bool = False          # Yang et al. 2022 variant
    mi_variant: str = "value"              # column of the MI table: value / low / high
    ef_variant: str = "value"              # column of the EF table: value / low / high / cem3
    lam: float | None = None               # None -> calibrated to CBS sloop; else a fixed (literature) scale
    single_year: bool | None = None        # None -> config cohorts.single_year
    conversion_share: float | None = None  # None -> from CBS 82235NED (0 if config conversions.enabled is false)
    conversion_mi: float | None = None     # None -> config conversions.mi_factor
    h_bound: str | None = None             # 'low' / 'high': household size at a 67% interval bound (86036NED)
    p_bound: str | None = None             # 'low' / 'high': population at a 67% interval bound (86036NED)
    size_by_household: bool = False        # variant: growth in one-person households gets multi-family dwellings


def central_settings(cfg: dict) -> Settings:
    return Settings(k=cfg["demolition"]["k"]["value"], oldest_build_year=cfg["cohorts"]["oldest_build_year"]["value"])


@dataclass
class RunResult:
    settings: Settings
    lam: float
    mean_lifetime: float
    calib_target: float
    r: pd.Series
    households: pd.DataFrame
    paths: dict
    cohorts: inputs.Cohorts
    floor_area: inputs.FloorArea
    stock: dict                      # scenario -> StockResult
    flows: dict                      # scenario -> DataFrame (per construction year)
    attribution: dict = field(default_factory=dict)   # metric -> DataFrame (per year)
    materials: materials.MaterialData | None = None
    factors: emissions.EmissionFactors | None = None
    protect: np.ndarray | None = None  # mask of 2025 cohorts never demolished (variant only)
    conversion_share: float = 0.0
    withdrawal_rate: float = 0.0       # other withdrawals per year, share of the stock
    flows_constant_r: pd.DataFrame | None = None   # S1 with constant r, when r drifts (occupancy part)


def r_path(r0: float, index: pd.Index, drift: float) -> pd.Series:
    """r constant (drift = 0) or moving linearly to r0 * (1 + drift) by the last year."""
    frac = (index - index[0]) / (index[-1] - index[0])
    return pd.Series(r0 * (1 + drift * np.asarray(frac, float)), index=index, name="r")


def adjusted_households(data: InputData, s: Settings) -> pd.DataFrame:
    """P(t), H(t), h(t): the CBS central forecast, or with h or P at a 67% interval bound (sensitivity)."""
    hh = inputs.households(data)
    if s.h_bound is None and s.p_bound is None:
        return hh
    hh = hh.copy()
    if s.p_bound:
        hh["P"] *= inputs.household_interval(data, "P", s.p_bound).reindex(hh.index)
    if s.h_bound:
        hh["h"] *= inputs.household_interval(data, "h", s.h_bound).reindex(hh.index)
    hh["H"] = hh["P"] / hh["h"]
    return hh


def small_dwellings(data: InputData, hh: pd.DataFrame, paths: dict, r0: float) -> dict:
    """Dwelling-size variant: additions needed for the growth in one-person households, per scenario.

    One-person share phi(t) = H1/H from CBS 86030NED. It changes with household size, so S1 and S3 use phi(t);
    S0 and S2 (constant household size) keep phi(2025). Small additions(t) = max(0, r0 [H1_s(t+1) - H1_s(t)]).
    """
    one = data.cbs[data.cfg["households"]["table"]]
    one = one[one["Perioden"].str.endswith("JJ00")].set_index("year")[data.cfg["households"]["one_person_column"]]
    phi = (one.reindex(hh.index).astype(float) / inputs.households(data)["H"])
    out = {}
    for name, H in paths.items():
        share = phi if name in ("S1", "S3") else pd.Series(phi.iloc[0], index=phi.index)
        h1 = r0 * share * H
        out[name] = h1.diff().shift(-1).clip(lower=0).iloc[:-1]
    return out


def run(data: InputData, settings: Settings | None = None, with_materials: bool = True) -> RunResult:
    """Run S0-S3 for one set of settings. `with_materials=False` stops after the dwelling stock (faster)."""
    cfg = data.cfg
    s = settings or central_settings(cfg)
    hh = adjusted_households(data, s)
    paths = household_paths(hh)
    coh = inputs.cohorts(data, oldest_build_year=s.oldest_build_year, single_year=s.single_year)
    fa = inputs.floor_area(data)
    a_new = s.a_new if s.a_new is not None else fa.a_new
    r0 = inputs.dwelling_stock_2025(data) / hh["H"].iloc[0]
    conv = cfg.get("conversions", {})
    c = (s.conversion_share if s.conversion_share is not None else inputs.conversion_share(data)) \
        if conv.get("enabled", False) else 0.0
    wr = inputs.withdrawal_rate(data) if cfg.get("other_withdrawals", {}).get("enabled", False) else 0.0

    protect = None
    if s.protect_pre1905:
        protect = coh.cohort["end"].to_numpy() <= cfg["demolition"]["exclude_pre1905_variant"]["build_year_before"]

    target = s.calib_target if s.calib_target is not None else inputs.calibration_target(data)
    lam = s.lam if s.lam is not None else survival.calibrate_lambda(coh.stock, coh.age_2025, s.k, target, protect)

    # r drift (sensitivity): r stays constant in S0-S3 (unless drift_in_S0 is true) and S1 runs once
    # more with the drift, so the drift is its own part ('occupancy') instead of being absorbed by S0.
    r_const = r_path(r0, hh.index, 0.0)
    r_drift = r_path(r0, hh.index, s.r_drift)
    separate = bool(s.r_drift) and not cfg["dwellings_per_household"].get("drift_in_S0", True)
    r_used = r_const if separate else r_drift

    def stock_run(H, r):
        return run_stock(H, r, coh.build_year, coh.stock, s.k, lam, a_new, cohort_labels=coh.label,
                         never_demolish=protect, conversion_share=c, withdrawal_rate=wr)

    stock: dict[str, StockResult] = {name: stock_run(H, r_used) for name, H in paths.items()}
    cols = ["demolitions", "other_withdrawals", "new_dwellings", "new_build", "conversions", "new_floor_area_m2", "extra_vacancy_next"]
    flows = {name: res.table[cols].copy() for name, res in stock.items()}
    drift_s1 = None
    if separate:
        stock_s1 = stock_run(paths["S1"], r_drift)
        drift_s1 = stock_s1.table[cols].copy()
    for f in [*flows.values(), *([drift_s1] if drift_s1 is not None else [])]:
        f["conversion_floor_area_m2"] = f["conversions"] * a_new

    if s.size_by_household:
        a_multi = float(fa.detail.set_index("type").loc["multi_family", "a_m2"])
        small = small_dwellings(data, hh, paths, r0)
        for name, f in [*flows.items(), *([("S1", drift_s1)] if drift_s1 is not None else [])]:
            n_small = np.minimum(f["new_build"], (1 - c) * small[name].reindex(f.index))
            f["small_floor_area_m2"] = n_small * a_multi
            f["new_floor_area_m2"] = (f["new_build"] - n_small) * a_new + n_small * a_multi

    result = RunResult(settings=s, lam=lam, mean_lifetime=survival.mean_lifetime(s.k, lam), calib_target=target,
                       r=r_drift, households=hh, paths=paths, cohorts=coh, floor_area=fa, stock=stock, flows=flows,
                       protect=protect, conversion_share=c, withdrawal_rate=wr)
    if with_materials:
        result.materials = materials.load(data, fa, mi_variant=s.mi_variant)
        result.factors = emissions.load_factors(data, s.ef_variant)
        cmi = s.conversion_mi if s.conversion_mi is not None else conv.get("mi_factor", 0.0)
        add = lambda f: emissions.add_flows(f, result.materials, result.factors, conversion_mi=cmi)  # noqa: E731
        result.flows = {n: add(f) for n, f in flows.items()}
        drift_s1 = add(drift_s1) if drift_s1 is not None else None
    result.attribution = attribute(result.flows, s1_alt=drift_s1)
    if drift_s1 is not None:
        result.flows_constant_r = result.flows["S1"]
        result.flows["S1"] = drift_s1
        result.stock["S1"] = stock_s1
    return result


def attribute(flows: dict, s1_alt: pd.DataFrame | None = None) -> dict:
    """Shapley split per year for every flow column (dwellings, floor area, materials, emissions).

    `attribution.split` works element by element, so it takes the four scenario tables at once.
    `s1_alt`: S1 with r drifting; the difference from S1 with constant r becomes the part 'occupancy'.
    """
    cols = [c for c in flows["S1"].columns if c != "extra_vacancy_next"]
    parts = attribution.split(*(flows[s][cols] for s in SCENARIOS))
    if s1_alt is not None:
        parts["occupancy"] = s1_alt[cols] - flows["S1"][cols]
        parts["total_S1"] = s1_alt[cols]
    return {c: pd.DataFrame({p: df[c] for p, df in parts.items()}) for c in cols}


def cumulative_split(result: RunResult, metric: str) -> dict:
    """Cumulative (2025-2049) split of S1 for one metric, with shares."""
    parts = {k: float(v.sum()) for k, v in result.attribution[metric].items()}
    return {"parts": parts, "shares": attribution.shares(parts)}
