"""Shared fixtures: the inputs are read once per test session."""

import pandas as pd
import pytest

from nhsm import emissions, inputs, materials, model


@pytest.fixture(scope="session")
def data():
    return inputs.load_data()


@pytest.fixture(scope="session")
def cfg(data):
    return data.cfg


@pytest.fixture(scope="session")
def central(data):
    """Central run, dwelling stock only (fast)."""
    return model.run(data, with_materials=False)


@pytest.fixture(scope="session")
def central_full(data):
    """Central run with materials and emissions."""
    return model.run(data)


@pytest.fixture(scope="session")
def fa(data):
    return inputs.floor_area(data)


@pytest.fixture
def fake_material_data(data, fa):
    """Material data and emission factors with made-up values, to test the arithmetic on its own.

    Returns a function: fake(scale_mi) -> (MaterialData with three materials, EmissionFactors).
    """
    def make(scale_mi: float = 1.0):
        inc = ["beton", "staal", "hout"]
        table = data.materials.copy()
        table["emission_factor"] = ["dataset" if m in inc else "excluded" for m in table.index]
        w = materials.type_weights(data, fa.w)
        mi = materials.mi_table(data).mul(w.set_index("type")["w"], axis=0).sum() * scale_mi
        mat = materials.MaterialData(mi_by_type=materials.mi_table(data), type_weights=w, mi=mi, table=table,
                                     mi_variant="value", mi_multi=mi)
        bounds = pd.DataFrame({"bound_low": 0.0, "bound_high": 0.0}, index=table.index.difference(inc))
        ef = emissions.EmissionFactors(ef=pd.Series({"staal": 2.0, "hout": 0.3, "beton": 0.1}),
                                       biogenic=pd.Series({"staal": 0.0, "hout": 1.6, "beton": 0.0}),
                                       bounds=bounds, table=pd.DataFrame(), variant="value")
        return mat, ef
    return make
