"""Two-factor (Shapley) split of S1 into replacement, household-size and population effects.

    S1 = Replacement + Household-size effect + Population effect
    Replacement           = S0
    Household-size effect = 1/2 [(S1 - S2) + (S3 - S0)]
    Population effect     = 1/2 [(S1 - S3) + (S2 - S0)]

Works on scalars, NumPy arrays, Series and DataFrames (element by element).
"""

from __future__ import annotations


def split(x0, x1, x2, x3) -> dict:
    """Return the three-part split of x1 (S1) plus the supporting detail."""
    return {
        "replacement": x0,
        "household_size": 0.5 * ((x1 - x2) + (x3 - x0)),
        "population": 0.5 * ((x1 - x3) + (x2 - x0)),
        # supporting detail (not added to the split)
        "simple_household_size": x1 - x2,
        "simple_population": x1 - x3,
        "interaction": x1 - x2 - x3 + x0,
        "total_S1": x1,
    }


MAIN_PARTS = ("replacement", "household_size", "population")
EXTRA_PART = "occupancy"    # only in the r-drift test: S1 with drifting r minus S1 with constant r


def parts_of(parts) -> list:
    """The parts that add up to S1: the three main parts, plus 'occupancy' when present."""
    return list(MAIN_PARTS) + ([EXTRA_PART] if EXTRA_PART in parts else [])


def shares(parts: dict) -> dict:
    """Shares of S1 for the main parts (and 'occupancy' when present)."""
    total = parts["total_S1"]
    return {p: parts[p] / total for p in parts_of(parts)}
