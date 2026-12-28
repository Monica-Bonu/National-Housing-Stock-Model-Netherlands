"""Material intensities.

MI_m   = sum_j w_j * MI_m,j          (kg per m2 usable floor area, GO)
M_m(t) = A(t) * MI_m                  (kg; reported in tonnes)

Dwelling types j are the four Van Oorschot et al. (2020) types (vrijstaand, serieel, appartement,
woonflat). Their floor-area shares w_j combine:
  * the CBS 82550NED split of new floor area between single- and multi-family dwellings, and
  * the split within each of those groups from Van Oorschot et al. (2020), Bijlage C
    (post-2000 stock: tonnes / kg per m2 = m2 GO).

The 13 material groups, their English names and whether they have an emission factor are listed in
data/manual/materials.csv. Emission factors themselves are in `emissions.EmissionFactors`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .inputs import InputData

MI_FALLBACK_RANGE = 0.25    # default +/- where the alternative source gives no range (config material_intensity.fallback)

# English display names; the data files and calculations keep the Dutch keys
TYPE_NAMES = {"vrijstaand": "Detached", "serieel": "Terraced", "appartement": "Apartment", "woonflat": "High-rise flat"}
CBS_TYPE_NAMES = {"single_family": "Single-family", "multi_family": "Multi-family"}


@dataclass
class MaterialData:
    mi_by_type: pd.DataFrame      # type x material, kg/m2 GO (variant applied)
    type_weights: pd.DataFrame    # type, cbs_type, w_cbs, within_share, w
    mi: pd.Series                 # material -> kg/m2 GO, weighted (all 13 materials)
    table: pd.DataFrame           # data/manual/materials.csv, indexed by material
    mi_variant: str
    mi_multi: pd.Series | None = None   # MI of multi-family dwellings only (dwelling-size variant)

    @property
    def included(self) -> list:
        """Materials with an emission-factor dataset (MI-table order)."""
        return self.table.index[self.table["emission_factor"] == "dataset"].tolist()

    @property
    def excluded(self) -> pd.DataFrame:
        """Mixed groups without a single dataset: intensity, share of mass and reason."""
        exc = self.table[self.table["emission_factor"] == "excluded"]
        return pd.DataFrame({"material": exc.index, "name": exc["name"].to_numpy(),
                             "mi_kg_per_m2": self.mi[exc.index].to_numpy(),
                             "share_of_mass": (self.mi[exc.index] / self.mi.sum()).to_numpy(),
                             "reason": exc["note"].to_numpy()})

    def name(self, m: str) -> str:
        return self.table.loc[m, "name"]


def type_weights(data: InputData, fa_w: dict) -> pd.DataFrame:
    """Floor-area shares w_j of the four dwelling types in new construction."""
    mi = data.manual["mi"].set_index("type")
    st = data.manual["stock_tonnes"].set_index("type")
    st["floor_area_m2"] = st["total_tonnes"] * 1000 / mi["totaal"]
    st["within_share"] = st["floor_area_m2"] / st.groupby("cbs_type")["floor_area_m2"].transform("sum")
    st["w_cbs"] = st["cbs_type"].map(fa_w)
    st["w"] = st["w_cbs"] * st["within_share"]
    return st.reset_index()[["type", "cbs_type", "total_tonnes", "floor_area_m2", "within_share", "w_cbs", "w"]]


def mi_table(data: InputData, variant: str = "value") -> pd.DataFrame:
    """MI by type and material (kg/m2 GO).

    'low' / 'high' = the lower / higher of Van Oorschot (Table B1) and Deetman/Marinova (Table B3).
    Where that is not lower (higher) than central, or B3 lacks the material: central -/+ fallback (25%).
    With config material_intensity.two_sided = false the fallback is used only where B3 lacks the material,
    so low or high can equal central.
    """
    vo = data.manual["mi"].set_index("type").drop(columns="totaal")
    if variant == "value":
        return vo
    if variant not in ("low", "high"):
        raise ValueError(variant)
    c = data.cfg.get("material_intensity", {})
    fb = c.get("fallback", MI_FALLBACK_RANGE)
    alt = data.manual["mi_alt"].set_index("type").reindex_like(vo)
    if variant == "low":
        out = np.minimum(vo, alt)
        return out.where(out < vo, vo * (1 - fb)) if c.get("two_sided", False) else out.fillna(vo * (1 - fb))
    out = np.maximum(vo, alt)
    return out.where(out > vo, vo * (1 + fb)) if c.get("two_sided", False) else out.fillna(vo * (1 + fb))


def plausibility(data: InputData, w: pd.DataFrame) -> pd.DataFrame:
    """Weighted MI of the six materials in Deetman/Marinova (Table B3) next to Van Oorschot (Table B1).

    Both in kg/m2 GO, weighted with the same floor-area shares w_j, so only the source differs.
    """
    vo = data.manual["mi"].set_index("type").drop(columns="totaal")
    alt = data.manual["mi_alt"].set_index("type")
    wj = w.set_index("type")["w"]
    cols = list(alt.columns)
    out = pd.DataFrame({"van_oorschot": vo[cols].mul(wj, axis=0).sum(),
                        "deetman_marinova": alt.reindex(vo.index)[cols].mul(wj, axis=0).sum()})
    out.loc["six materials"] = out.sum()
    out["ratio"] = out["deetman_marinova"] / out["van_oorschot"]
    return out


def literature_check(data: InputData, mi: pd.Series) -> pd.DataFrame:
    """Weighted MI of the model (Van Oorschot, post-2000 types) next to the measured averages of demolished Dutch
    residential buildings in Sprecher et al. (2022). The last row compares the total (all 13 groups) with the
    range of building-type averages in that study."""
    lit = data.cfg["material_intensity"]["literature"]["sprecher_2022_residential"]
    s = pd.Series(lit["kg_per_m2"], dtype=float)
    out = pd.DataFrame({"name": data.materials.loc[s.index, "name"], "model_van_oorschot": mi.reindex(s.index),
                        "sprecher_2022": s})
    out["ratio"] = out["sprecher_2022"] / out["model_van_oorschot"]
    lo, hi = lit["total_range"]
    out.loc["total"] = {"name": f"All groups (Sprecher: range of type averages {lo:,}-{hi:,})",
                        "model_van_oorschot": float(mi.sum()), "sprecher_2022": float(hi), "ratio": hi / float(mi.sum())}
    return out


def demand_by_type(mat: MaterialData, floor_area_m2: float) -> pd.DataFrame:
    """Material demand of the four dwelling types for a given new floor area (m2 GO), all 13 groups.

    mass_t = floor area * w_j * MI_total,j / 1000. The rows add up to floor area * sum(MI_m) / 1000.
    """
    out = pd.DataFrame({"w": mat.type_weights.set_index("type")["w"], "mi_kg_per_m2": mat.mi_by_type.sum(axis=1)})
    out["mass_t"] = floor_area_m2 * out["w"] * out["mi_kg_per_m2"] / 1000
    out["share"] = out["mass_t"] / out["mass_t"].sum()
    return out


def load(data: InputData, fa, mi_variant: str = "value") -> MaterialData:
    w = type_weights(data, fa.w)
    mi_types = mi_table(data, mi_variant)
    wj = w.set_index("type")
    mi = mi_types.mul(wj["w"], axis=0).sum()
    multi = wj.loc[wj["cbs_type"] == "multi_family", "within_share"]
    mi_multi = mi_types.loc[multi.index].mul(multi, axis=0).sum()
    return MaterialData(mi_by_type=mi_types, type_weights=w, mi=mi, table=data.materials, mi_variant=mi_variant,
                        mi_multi=mi_multi)
