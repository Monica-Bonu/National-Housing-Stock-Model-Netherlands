"""Snapshots of the result tables (pytest-regressions).

Every numeric column of every result table in outputs/tables is compared with the snapshot in
tests/test_regression/. A change in any result therefore shows up as a failing test that names the table and the
cells that moved. After an intended change (new input data, a model fix), accept the new results with

    python -m pytest tests/test_regression.py --force-regen
"""

import pytest

from nhsm import checks, outputs, sensitivity

# metadata and text tables, no model results
SKIP = {"run_info", "data_log", "decision_log", "parameter_register"}

NAMES = [
    "households_and_scenarios", "cohorts_2025", "calibration",
    "results_S0", "results_S1", "results_S2", "results_S3", "demolitions_by_cohort_S1",
    "summary_cumulative_2025_2049", "attribution_cumulative",
    "attribution_annual_new_dwellings", "attribution_annual_new_build", "attribution_annual_mass_t_all",
    "attribution_annual_mass_t_included", "attribution_annual_emissions_tco2e",
    "attribution_annual_emissions_total_tco2e",
    "materials", "material_flows_long", "mi_plausibility", "mi_literature_check", "dwelling_type_weights",
    "sensitivity", "checks",
]


@pytest.fixture(scope="module")
def all_tables(data, central_full):
    sens = sensitivity.run(data, central_full.settings)
    return outputs.tables(data, central_full, sens, checks.run_checks(data, central_full))


def test_every_result_table_has_a_snapshot(all_tables):
    assert set(all_tables) - SKIP == set(NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_result_table(name, all_tables, dataframe_regression):
    df, index = all_tables[name]
    if index:
        df = df.reset_index()
    numeric = df.select_dtypes("number").reset_index(drop=True)
    dataframe_regression.check(numeric, basename=name, default_tolerance=dict(rtol=1e-9, atol=1e-6))
