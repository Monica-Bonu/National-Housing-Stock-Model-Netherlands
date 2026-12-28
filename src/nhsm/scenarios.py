"""Household scenarios S0-S3. Only H(t) differs between scenarios."""

from __future__ import annotations

import pandas as pd

SCENARIOS = {
    "S0": "No change: H(2025) every year",
    "S1": "Reference: CBS forecast H(t)",
    "S2": "Constant household size: P(t) / h(2025)",
    "S3": "Constant population: P(2025) / h(t)",
}


def household_paths(hh: pd.DataFrame) -> dict[str, pd.Series]:
    """Household paths for S0-S3 from P(t) and h(t) = P(t)/H(t)."""
    t0 = hh.index[0]
    P, H, h = hh["P"], hh["H"], hh["h"]
    return {
        "S0": pd.Series(H.loc[t0], index=hh.index, name="H"),
        "S1": H.rename("H"),
        "S2": (P / h.loc[t0]).rename("H"),
        "S3": (P.loc[t0] / h).rename("H"),
    }
