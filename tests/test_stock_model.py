"""Dwelling stock: survival, inputs, the yearly stock loop (notebook 01)."""

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from nhsm import inputs, model, survival
from nhsm.stock import run_stock


def test_survival_starts_at_one_and_decreases():
    a = np.arange(0, 400)
    s = survival.survival(a, 2.95, 200.0)
    assert s[0] == 1.0
    assert np.all(np.diff(s) < 0)


def test_demolition_rate_matches_survival_ratio():
    a = np.array([0.0, 10, 60, 120, 225])
    k, lam = 2.95, 217.5
    direct = 1 - survival.survival(a + 1, k, lam) / survival.survival(a, k, lam)
    assert np.allclose(survival.demolition_rate(a, k, lam), direct, rtol=1e-12, atol=1e-15)


def test_survival_matches_closed_form():
    a = np.array([0.0, 50, 150, 300])
    assert np.allclose(survival.survival(a, 2.95, 217.5), np.exp(-(a / 217.5) ** 2.95), rtol=1e-14)


def test_mean_lifetime_matches_numeric_integral():
    k, lam = 2.95, 150.0
    a = np.linspace(0, 2000, 400_001)
    numeric = np.trapezoid(survival.survival(a, k, lam), a)   # E[T] = integral of S(a)
    assert math.isclose(survival.mean_lifetime(k, lam), numeric, rel_tol=1e-6)


def test_calibration_hits_target(cfg, central):
    coh = central.cohorts
    dem = survival.demolitions(coh.stock, coh.age_2025, central.settings.k, central.lam).sum()
    assert abs(dem / central.calib_target - 1) < cfg["pass_criteria"]["calibration_rel"]


def test_s2025_equals_exact_cbs_stock(data):
    x = inputs.stock_crosscheck(data)
    assert x["S2025_82550NED"] == x["eindstand2024_81955NED"]


def test_cohorts_add_up_to_s2025(data):
    coh = inputs.cohorts(data)
    assert math.isclose(coh.stock.sum(), inputs.dwelling_stock_2025(data), rel_tol=1e-12)


def test_floor_area_shares_sum_to_one(fa):
    assert math.isclose(sum(fa.w.values()), 1.0, rel_tol=1e-12)
    assert fa.a_low < fa.a_new < fa.a_high


def test_mass_balance_closes_every_year(cfg, central):
    tol = cfg["pass_criteria"]["mass_balance_abs_dwellings"]
    for res in central.stock.values():
        assert res.table["mass_balance_error"].abs().max() < tol


def test_required_stock_in_2025_equals_observed_stock(data, central):
    s2025 = inputs.dwelling_stock_2025(data)
    assert math.isclose(central.stock["S1"].required.iloc[0], s2025, rel_tol=1e-12)


def test_s0_builds_only_replacement(central):
    """S0 replaces what leaves the stock: demolitions plus other withdrawals."""
    t = central.stock["S0"].table
    assert np.allclose(t["new_dwellings"], t["demolitions"] + t["other_withdrawals"], rtol=1e-9)


def test_other_withdrawals_are_a_fixed_share_of_the_stock(data, central):
    o = inputs.withdrawal_rate(data)
    assert 0.0009 < o < 0.0011                     # about 7,900 of 8 million dwellings a year (CBS 2020-2024)
    for res in central.stock.values():
        assert np.allclose(res.table["other_withdrawals"], o * res.table["stock_1jan"], rtol=1e-12)


def test_surplus_becomes_extra_vacancy_not_negative_construction():
    years = pd.Index(range(2025, 2031))
    H = pd.Series([100.0, 90, 80, 85, 120, 121], index=years)
    res = run_stock(H, 1.0, [1950.0], [100.0], 2.95, 200.0, a_new=100.0)
    t = res.table
    assert (t["new_dwellings"] >= 0).all()
    assert t.loc[2025, "new_dwellings"] == 0 and t.loc[2025, "extra_vacancy_next"] > 0
    assert t["mass_balance_error"].abs().max() < 1e-9


def test_cohort_labels_are_summed():
    """Cohorts that share a label are reported together in demolitions_by_cohort."""
    years = pd.Index(range(2025, 2028))
    H = pd.Series([200.0, 200, 200], index=years)
    res = run_stock(H, 1.0, [1950.0, 1951.0], [100.0, 100.0], 2.95, 100.0, a_new=100.0, cohort_labels=["A", "A"])
    assert list(res.demolitions_by_cohort.columns) == ["A", "new (built 2025+)"]
    assert np.allclose(res.demolitions_by_cohort["A"] + res.demolitions_by_cohort["new (built 2025+)"],
                       res.table["demolitions"])


def test_single_year_cohorts_keep_class_totals_and_means(data):
    """Spreading a class over its build years keeps its stock and its mean build year."""
    coh = inputs.cohorts(data, single_year=True)
    by_class = coh.cohort.groupby("class", sort=False)
    t = coh.table.set_index("class")
    assert np.allclose(by_class["stock_2025"].sum(), t["stock_2025"], rtol=1e-12)
    mean_year = by_class.apply(lambda x: np.average(x["build_year"], weights=x["stock_2025"]))
    assert np.allclose(mean_year, t["build_year"], rtol=0, atol=1e-9)
    assert len(coh.cohort) == int((t["end"] - t["start"]).where(t["build_year_rule"] == "midpoint", 1).sum())


def test_conversions_split_additions(central, data):
    """N(t) = new build + conversions; floor area only for new build."""
    c = inputs.conversion_share(data)
    assert 0.23 < c < 0.25
    t = central.stock["S1"].table
    assert np.allclose(t["new_build"] + t["conversions"], t["new_dwellings"], rtol=1e-12)
    assert np.allclose(t["conversions"], c * t["new_dwellings"], rtol=1e-12)
    assert np.allclose(t["new_floor_area_m2"], t["new_build"] * central.floor_area.a_new, rtol=1e-12)


def test_fixed_lambda_skips_calibration(data):
    base = model.central_settings(data.cfg)
    res = model.run(data, replace(base, lam=70.82), with_materials=False)
    assert res.lam == 70.82 and 60 < res.mean_lifetime < 66


def test_stock_loop_matches_dynamic_stock_model():
    """Independent check with Pauliuk's dynamic_stock_model (stock-driven, Weibull), as used by Deetman et al.

    The DSM is run from 1900 on a given stock path; its age structure at the end of 2024 is the initial stock of
    run_stock. From 2025 on, both must give the same inflow (new construction) every year. Conventions: DSM
    inflow in year n = our construction in year n (cohort enters on 1 Jan n+1, build year n+1).
    dynamic_stock_model 1.0 has no correction for negative inflow; where the stock path falls faster than
    demolitions, DSM gives negative inflow and run_stock gives 0 plus extra vacancy of the same size (first year).
    """
    import dynamic_stock_model as dsm_mod      # in requirements.txt: the cross-check must run, not skip
    k, lam = 2.95, 80.0
    years = np.arange(1900, 2050)
    stock = 1000.0 * (1 + 0.02 * (years - 1900))                    # rising stock path
    stock[years >= 2040] = stock[years == 2039][0] - 200.0 * (years[years >= 2040] - 2039)   # falls after 2039
    dsm = dsm_mod.DynamicStockModel(t=years, s=stock, lt={"Type": "Weibull", "Shape": np.array([k]), "Scale": np.array([lam])})
    s_c, o_c, inflow, _ = dsm.compute_stock_driven_model()

    i24 = int(np.where(years == 2024)[0][0])
    init = s_c[i24, :i24 + 1]                                       # stock by cohort at the end of 2024
    build_year = years[:i24 + 1] + 1.0
    H = pd.Series(stock[i24:], index=years[i24:] + 1)                 # our D(t) on 1 Jan t = DSM stock at end of t-1
    ours = run_stock(H, 1.0, build_year, init, k, lam, a_new=1.0).table
    dsm_inflow = pd.Series(inflow[i24 + 1:], index=years[i24 + 1:])
    positive = dsm_inflow.index[dsm_inflow.index < 2040]
    assert np.allclose(ours.loc[positive, "new_dwellings"], dsm_inflow[positive], rtol=1e-9, atol=1e-9)
    first_neg = dsm_inflow.index[dsm_inflow < 0][0]
    assert ours.loc[first_neg, "new_dwellings"] == 0
    assert math.isclose(ours.loc[first_neg, "extra_vacancy_next"], -dsm_inflow[first_neg], rel_tol=1e-9)
