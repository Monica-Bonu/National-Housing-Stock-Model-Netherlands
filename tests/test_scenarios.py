"""S0-S3, the Shapley split and the sensitivity variants (notebook 04)."""

import math
from dataclasses import replace

import numpy as np

from nhsm import attribution, emissions, inputs, model
from nhsm.scenarios import SCENARIOS


def test_split_adds_up_to_s1(central):
    for metric, df in central.attribution.items():
        total = df["replacement"] + df["household_size"] + df["population"]
        assert np.allclose(total, df["total_S1"], rtol=0, atol=1e-6 * df["total_S1"].abs().max())


def test_split_identity_on_numbers():
    p = attribution.split(10.0, 100.0, 60.0, 40.0)
    assert p["replacement"] + p["household_size"] + p["population"] == 100.0
    assert p["interaction"] == 100 - 60 - 40 + 10


def test_doubling_mi_doubles_emissions_and_keeps_shares(central, fake_material_data):
    def split_for(scale):
        mat, ef = fake_material_data(scale)
        fl = {s: emissions.add_flows(f, mat, ef) for s, f in central.flows.items()}
        return attribution.split(*[fl[s]["emissions_tco2e"].sum() for s in SCENARIOS])

    one, two = split_for(1.0), split_for(2.0)
    assert math.isclose(two["total_S1"], 2 * one["total_S1"], rel_tol=1e-12)
    for p in attribution.MAIN_PARTS:
        assert math.isclose(two[p] / two["total_S1"], one[p] / one["total_S1"], rel_tol=1e-12)
    # and the emission shares equal the dwelling shares (a_new, MI, EF constant)
    d = attribution.split(*[central.flows[s]["new_dwellings"].sum() for s in SCENARIOS])
    for p in attribution.MAIN_PARTS:
        assert math.isclose(one[p] / one["total_S1"], d[p] / d["total_S1"], rel_tol=1e-9)


def test_r_drift_is_its_own_part(data, central):
    """With r drifting, S0 still builds only replacements and the drift is the 'occupancy' part."""
    base = model.central_settings(data.cfg)
    res = model.run(data, replace(base, r_drift=-0.02), with_materials=False)
    s0 = res.stock["S0"].table
    assert np.allclose(s0["new_dwellings"], s0["demolitions"] + s0["other_withdrawals"], rtol=1e-9)
    a = res.attribution["new_dwellings"]
    assert np.allclose(a[attribution.parts_of(a)].sum(axis=1), a["total_S1"], rtol=1e-12)
    assert np.allclose(a["occupancy"], res.flows["S1"]["new_dwellings"] - central.flows["S1"]["new_dwellings"], rtol=1e-9)
    assert a["occupancy"].sum() < 0


def test_household_interval_keeps_2025_and_widens(data):
    """Interval factors are 1 in 2025 (observed base year) and move away from 1 over time."""
    for v in ("h", "P"):
        lo, hi = inputs.household_interval(data, v, "low"), inputs.household_interval(data, v, "high")
        assert lo.iloc[0] == 1.0 and hi.iloc[0] == 1.0
        assert lo.iloc[-1] < 1 < hi.iloc[-1]
    base = model.central_settings(data.cfg)
    res = model.run(data, replace(base, h_bound="low"), with_materials=False)
    assert math.isclose(res.paths["S1"].iloc[0], inputs.households(data)["H"].iloc[0], rel_tol=1e-12)


def test_dwelling_size_variant_changes_emission_split_only(data):
    """Variant: the dwelling split stays, the floor-area split moves away from it."""
    base = model.central_settings(data.cfg)
    res = model.run(data, replace(base, size_by_household=True), with_materials=False)
    d = model.cumulative_split(res, "new_dwellings")["shares"]
    a = model.cumulative_split(res, "new_floor_area_m2")["shares"]
    assert a["household_size"] < d["household_size"]
    assert res.flows["S0"]["small_floor_area_m2"].sum() == 0
