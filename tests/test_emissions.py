"""Emission factors and emissions (notebook 03)."""

import copy
import math

import numpy as np
import pandas as pd
import pytest

from nhsm import DATA_SOURCES, emissions, oekobaudat


def test_emission_factors_are_complete_positive_and_ordered(data):
    ef = data.manual["ef"]
    inc = ef[ef["included"] == "yes"]
    for col in ("ef_value", "ef_low", "ef_high"):
        assert inc[col].notna().all() and (inc[col] > 0).all()
    assert (inc["ef_low"] <= inc["ef_value"] + 1e-12).all() and (inc["ef_value"] <= inc["ef_high"] + 1e-12).all()
    # stored biogenic carbon is a positive memo value for timber only
    assert inc.set_index("material").loc["hout", "biogenic_kgco2_per_kg"] > 0
    assert (inc.set_index("material").drop(index="hout")["biogenic_kgco2_per_kg"] == 0).all()


def test_emission_factor_datasets_convert_to_one_kg(data):
    ds = data.manual["ef_datasets"]
    per_kg = ds["factor"] * (ds["gwp_fossil_A1A3"] + ds["gwp_luluc_A1A3"]) / ds["kg_per_declared_unit"]
    assert np.allclose(per_kg, ds["ef_kgco2e_per_kg"], rtol=1e-12)
    assert (ds["conformity"].str.contains("15804\\+A2")).all()


def test_missing_emission_factor_raises(data):
    broken = copy.copy(data)
    broken.manual = {**data.manual, "ef": data.manual["ef"].copy()}
    broken.manual["ef"].loc[broken.manual["ef"]["material"] == "beton", "ef_high"] = np.nan
    with pytest.raises(ValueError, match="beton"):
        emissions.load_factors(broken, "high")
    emissions.load_factors(broken, "value")       # other variants still load


@pytest.mark.skipif(not (DATA_SOURCES / "oekobaudat_2024-III" / "OBD_2024_III.csv").exists(),
                    reason="OEKOBAUDAT export (52 MB) not in data/sources")
def test_oekobaudat_rebuild_reproduces_the_factor_file(data):
    """The factors in data/manual equal those rebuilt from the OEKOBAUDAT export and the selection file."""
    _, wide = oekobaudat.extract(cfg=data.cfg)
    stored = data.manual["ef"].set_index("material")
    wide = wide.set_index("material").loc[stored.index]
    for col in ("ef_value", "ef_low", "ef_high", "biogenic_kgco2_per_kg", "bound_low", "bound_high"):
        assert np.allclose(wide[col].astype(float), stored[col].astype(float), rtol=1e-12, equal_nan=True), col
    assert (wide["included"] == stored["included"]).all()


def test_emissions_arithmetic(fake_material_data):
    mat, ef = fake_material_data()
    flow = pd.DataFrame({"new_floor_area_m2": [1000.0], "new_dwellings": [10.0]})
    out = emissions.add_flows(flow, mat, ef)
    expected = sum(1000 * mat.mi[m] / 1000 * ef.ef[m] for m in mat.included)
    assert math.isclose(out["emissions_tco2e"].iloc[0], expected, rel_tol=1e-12)
    assert math.isclose(out["memo_biogenic_stored_tco2"].iloc[0], 1000 * mat.mi["hout"] / 1000 * 1.6, rel_tol=1e-12)


def test_long_flows_add_up_to_wide_totals(central_full):
    long = emissions.long_flows(central_full.flows, central_full.materials, central_full.factors)
    tot = long.groupby("scenario")[["mass_t", "emissions_tco2e", "emissions_low_tco2e", "emissions_high_tco2e"]].sum()
    for s, f in central_full.flows.items():
        assert math.isclose(tot.loc[s, "mass_t"], f["mass_t_all"].sum(), rel_tol=1e-12)
        assert math.isclose(tot.loc[s, "emissions_low_tco2e"], f["emissions_excluded_low_tco2e"].sum(), rel_tol=1e-12)
        assert math.isclose(tot.loc[s, "emissions_high_tco2e"], f["emissions_excluded_high_tco2e"].sum(), rel_tol=1e-12)
        assert math.isclose(tot.loc[s, "emissions_tco2e"], f["emissions_tco2e"].sum(), rel_tol=1e-12)


def test_excluded_groups_get_their_bounding_range(central_full):
    """Excluded groups: mass x bound_low/high; 'other' (no bound) stays at zero."""
    f, fac = central_full.flows["S1"], central_full.factors
    b = fac.bounds.fillna(0.0)
    for side in ("low", "high"):
        expected = sum(f[emissions.mass_col(m)] * b.loc[m, f"bound_{side}"] for m in b.index)
        assert np.allclose(f[f"emissions_excluded_{side}_tco2e"], expected, rtol=1e-12)
    assert b.loc["overig_metaal", "bound_low"] == fac.ef["staal"] and b.loc["overig_metaal", "bound_high"] == fac.ef["aluminium"]


def test_emission_factor_ranges_are_two_sided(data):
    """No included material has low = central = high."""
    ef = data.manual["ef"].set_index("material")
    inc = ef[ef["included"] == "yes"]
    assert (inc["ef_low"] < inc["ef_value"]).all() and (inc["ef_high"] > inc["ef_value"]).all()


def test_cem3_variant_changes_only_concrete(data):
    v, c = emissions.load_factors(data, "value"), emissions.load_factors(data, "cem3")
    assert c.ef["beton"] < v.ef["beton"]
    assert (c.ef.drop("beton") == v.ef.drop("beton")).all()


def test_total_uses_the_average_factor_for_groups_without_a_dataset(central_full):
    """Total = materials with a dataset + the two groups at the mean of their low and high factor."""
    fac = central_full.factors
    assert set(fac.averaged.index) == {"overig_metaal", "overige_constructiemineralen"}      # 'overig' has no factor
    for f in central_full.flows.values():
        mid = (f["emissions_excluded_low_tco2e"] + f["emissions_excluded_high_tco2e"]) / 2
        assert np.allclose(f["emissions_averaged_tco2e"], mid, rtol=1e-12)
        assert np.allclose(f["emissions_total_tco2e"], f["emissions_tco2e"] + mid, rtol=1e-12)


def test_low_and_high_variants_use_the_low_and_high_factor_of_the_averaged_groups(data):
    for v in ("low", "high"):
        fac = emissions.load_factors(data, v)
        assert (fac.averaged == fac.bounds.loc[fac.averaged.index, f"bound_{v}"]).all()
