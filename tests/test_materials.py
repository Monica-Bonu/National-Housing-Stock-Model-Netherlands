"""Material intensities and material demand (notebook 02)."""

import math

import numpy as np

from nhsm import materials


def test_type_weights_sum_to_one(data, fa):
    w = materials.type_weights(data, fa.w)
    assert math.isclose(w["w"].sum(), 1.0, rel_tol=1e-12)
    for _, grp in w.groupby("cbs_type"):
        assert math.isclose(grp["within_share"].sum(), 1.0, rel_tol=1e-12)


def test_transcribed_mi_rows_add_up_to_printed_totals(data):
    raw = data.manual["mi"].set_index("type")
    parts = raw.drop(columns="totaal").sum(axis=1)
    assert np.allclose(parts, raw["totaal"], atol=0.05)   # printed values are rounded to 0.01


def test_mi_low_value_high_are_ordered(data):
    lo, mid, hi = (materials.mi_table(data, v) for v in ("low", "value", "high"))
    assert (lo <= mid + 1e-12).all().all() and (mid <= hi + 1e-12).all().all()


def test_mi_range_is_two_sided(data):
    """Every material intensity above zero has low < central < high."""
    lo, mid, hi = (materials.mi_table(data, v) for v in ("low", "value", "high"))
    pos = mid > 0
    assert ((lo < mid) | ~pos).all().all() and ((hi > mid) | ~pos).all().all()


def test_every_material_is_either_included_or_excluded_with_a_reason(data):
    m = data.materials
    assert list(m.index) == [c for c in data.manual["mi"].columns if c not in ("type", "totaal")]
    assert m.loc[m["emission_factor"] == "excluded", "note"].notna().all()
    ef = data.manual["ef"].set_index("material")
    assert ((ef["included"] == "yes") == (m.loc[ef.index, "emission_factor"] == "dataset")).all()


def test_full_mass_covers_all_13_groups(central_full):
    f = central_full.flows["S1"]
    mat = central_full.materials
    assert math.isclose(f["mass_t_all"].sum(), f["new_floor_area_m2"].sum() * mat.mi.sum() / 1000, rel_tol=1e-12)
    assert f["mass_t_all"].sum() > f["mass_t_included"].sum()


def test_demand_by_dwelling_type_adds_up_to_total(central_full):
    """Demand by dwelling type, by material and by year give the same total in every scenario."""
    mat = central_full.materials
    for f in central_full.flows.values():
        d = materials.demand_by_type(mat, f["new_floor_area_m2"].sum())
        by_material = sum(f[f"mass_t_{m}"].sum() for m in mat.mi.index)
        assert math.isclose(d["mass_t"].sum(), f["mass_t_all"].sum(), rel_tol=1e-12)
        assert math.isclose(by_material, f["mass_t_all"].sum(), rel_tol=1e-12)
        assert math.isclose(d["share"].sum(), 1.0, rel_tol=1e-12)
