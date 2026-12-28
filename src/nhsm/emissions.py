"""Emission factors, material demand and A1-A3 embodied emissions per construction year.

M_m(t) = A(t) * MI_m / 1000           tonnes of material m
E(t)   = sum_m M_m(t) * EF_m          t CO2e (fossil GWP, A1-A3)

Biogenic carbon stored in timber is NOT subtracted (module C, where it is released, is outside the
A1-A3 boundary). It is reported as a memo line.

Two groups have no single dataset (other construction minerals, other metals). They use the average of their
low and high factor. `emissions_tco2e` holds the materials with a single dataset,
`emissions_averaged_tco2e` the two averaged groups, and `emissions_total_tco2e` the sum of both: the headline result.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .inputs import InputData

EF_COLUMN = {"value": "ef_value", "low": "ef_low", "high": "ef_high"}


@dataclass
class EmissionFactors:
    ef: pd.Series            # included material -> kg CO2e/kg (A1-A3, excluding biogenic carbon)
    biogenic: pd.Series      # included material -> kg CO2 stored per kg (memo only)
    bounds: pd.DataFrame     # excluded material -> bound_low, bound_high (kg CO2e/kg); average = central
    table: pd.DataFrame      # data/manual emission factor file, indexed by material
    variant: str

    @property
    def included(self) -> list:
        return self.ef.index.tolist()

    @property
    def averaged(self) -> pd.Series:
        """Factor used for the groups without a single dataset (kg CO2e/kg): the average of low and high.
        In the 'low' and 'high' variants it is the low or high factor. Group 'other' has no factor (left out)."""
        b = self.bounds.dropna(how="any")
        if self.variant in ("low", "high"):
            return b[f"bound_{self.variant}"].astype(float)
        return b[["bound_low", "bound_high"]].astype(float).mean(axis=1)


def load_factors(data: InputData, variant: str = "value") -> EmissionFactors:
    """Emission factors for the included materials. Raises if any factor is missing.

    variant 'value', 'low' or 'high' must exist for every included material. Any other variant (e.g. 'cem3')
    is an extra column 'ef_<variant>' that replaces the central factor only where it is given.
    """
    t = data.manual["ef"].set_index("material")
    included = data.materials.index[data.materials["emission_factor"] == "dataset"]
    col = EF_COLUMN.get(variant, f"ef_{variant}")
    if col not in t:
        raise ValueError(f"No emission-factor column '{col}' in data/manual (variant '{variant}')")
    ef = t.loc[included, col].astype(float)
    if variant not in EF_COLUMN:
        ef = ef.fillna(t.loc[included, "ef_value"].astype(float))
    if ef.isna().any():
        raise ValueError(f"No '{variant}' emission factor for {ef.index[ef.isna()].tolist()}: "
                         "run `python run.py oekobaudat` to rebuild data/manual from OEKOBAUDAT")
    bounds = t.loc[t["included"] == "no", ["bound_low", "bound_high"]]
    return EmissionFactors(ef=ef, biogenic=t.loc[included, "biogenic_kgco2_per_kg"].fillna(0.0).astype(float),
                           bounds=bounds, table=t, variant=variant)


def mass_col(m: str) -> str:
    return f"mass_t_{m}"


def emis_col(m: str) -> str:
    return f"emissions_tco2e_{m}"


def add_flows(flow: pd.DataFrame, mat, ef: EmissionFactors | None = None, conversion_mi: float = 0.0) -> pd.DataFrame:
    """Add material masses (t) and, if factors are given, emissions (t CO2e) to a per-year flow table.

    Mass of every material group = floor area x MI_m (a matrix product); emissions = mass x EF_m for the
    included materials. The groups without a single dataset use the average of their low and high factor, and also
    get a low-high emission range. `emissions_total_tco2e` = included materials + averaged groups.
    Floor area that needs materials: new build, plus `conversion_mi` x the floor area of conversions.
    If the flow has 'small_floor_area_m2' (dwelling-size variant), that part uses multi-family MI.
    """
    area = flow["new_floor_area_m2"].to_numpy(float)
    if conversion_mi and "conversion_floor_area_m2" in flow:
        area = area + conversion_mi * flow["conversion_floor_area_m2"].to_numpy(float)
    mats = mat.mi.index.tolist()
    if "small_floor_area_m2" in flow:
        small = flow["small_floor_area_m2"].to_numpy(float)
        mass = (np.outer(area - small, mat.mi.to_numpy()) + np.outer(small, mat.mi_multi[mats].to_numpy())) / 1000.0
    else:
        mass = np.outer(area, mat.mi.to_numpy()) / 1000.0
    mass = pd.DataFrame(mass, index=flow.index, columns=mats)
    inc = mat.included
    out = flow.join(mass.rename(columns=mass_col))
    out["mass_t_included"] = mass[inc].sum(axis=1)
    out["mass_t_all"] = mass.sum(axis=1)
    if ef is None:
        return out
    emis = mass[inc] * ef.ef[inc]
    out = out.join(emis.rename(columns=emis_col))
    out["emissions_tco2e"] = emis.sum(axis=1)
    avg = ef.averaged
    out["emissions_averaged_tco2e"] = mass[avg.index] @ avg
    out["emissions_total_tco2e"] = out["emissions_tco2e"] + out["emissions_averaged_tco2e"]
    b = ef.bounds.reindex(mat.excluded["material"]).fillna(0.0)      # no bound (group 'other'): stays at zero
    out["emissions_excluded_low_tco2e"] = mass[b.index] @ b["bound_low"]
    out["emissions_excluded_high_tco2e"] = mass[b.index] @ b["bound_high"]
    out["memo_biogenic_stored_tco2"] = mass[inc] @ ef.biogenic[inc]
    return out


def long_flows(flows: dict, mat, ef: EmissionFactors | None = None) -> pd.DataFrame:
    """Tidy table, one row per scenario, year and material group (all 13): mass, emissions (included
    groups) and the low/high emissions of the excluded groups."""
    parts = []
    for s, f in flows.items():
        for m in mat.mi.index:
            row = {"scenario": s, "year": f.index, "material": m, "name": mat.name(m), "included": m in mat.included,
                   "mass_t": f[mass_col(m)].to_numpy(),
                   "emissions_tco2e": f[emis_col(m)].to_numpy() if emis_col(m) in f else np.nan}
            if ef is not None and m in ef.bounds.index:
                row["emissions_low_tco2e"] = row["mass_t"] * ef.bounds.loc[m, "bound_low"]
                row["emissions_high_tco2e"] = row["mass_t"] * ef.bounds.loc[m, "bound_high"]
            parts.append(pd.DataFrame(row))
    return pd.concat(parts, ignore_index=True)


def intensities(flow: pd.DataFrame, g: float) -> pd.DataFrame:
    """Emissions per new-built dwelling and per m2 (usable and gross = usable / g)."""
    gross = flow["new_floor_area_m2"] / g
    built = flow["new_build"] if "new_build" in flow else flow["new_dwellings"]
    return pd.DataFrame({
        "kgco2e_per_dwelling": flow["emissions_tco2e"] * 1000 / built,
        "kgco2e_per_m2_GO": flow["emissions_tco2e"] * 1000 / flow["new_floor_area_m2"],
        "kgco2e_per_m2_gross": flow["emissions_tco2e"] * 1000 / gross,
    })
