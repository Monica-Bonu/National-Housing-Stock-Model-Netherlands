"""Emission factors (A1-A3, kg CO2e per kg) from OEKOBAUDAT.

Run once:  python run.py oekobaudat [path/to/OBD_2024_III.csv]

Reads the OEKOBAUDAT CSV export (data/sources/, file name in config `files: oekobaudat`), takes the
datasets listed in data/manual/emission_factor_selection.csv (by UUID, module A1-A3), converts each
declared unit (kg, m3 or m2) to 1 kg with the dataset's own bulk density or area weight, and writes the
two files named in config `files: manual`:

  ef_datasets   every dataset used, raw values and per-kg values (one row per material and role)
  ef            one row per material: central, low and high factor, bounds for excluded groups

Indicator: GWP-fossil + GWP-luluc (EN 15804+A2), i.e. GWP excluding biogenic carbon. Biogenic carbon
stored in timber (-GWP-biogenic, A1-A3) is kept as a memo value and never subtracted.
OEKOBAUDAT data are provided by the BMWSB free of charge and without restrictions; unmodified
redistribution is permitted with the source named (oekobaudat.de, data users page).
"""

from __future__ import annotations

import datetime as dt
import sys

import numpy as np
import pandas as pd

from . import DATA_MANUAL, DATA_SOURCES
from .inputs import load_config, read_table

RELEASE = "OEKOBAUDAT 2024-III"
SOURCE_PAGE = "https://www.oekobaudat.de (data stock OBD_2024_III, CSV export)"
GWP = {"fossil": "GWPfossil (A2)", "luluc": "GWPluluc (A2)", "biogenic": "GWPbiogenic (A2)", "total": "GWPtotal (A2)"}


def _kg_per_declared_unit(x: pd.DataFrame) -> pd.Series:
    """kg per declared unit: amount x (1, bulk density or area weight). Checked against OEKOBAUDAT's own factor."""
    unit = x["Bezugseinheit"]
    per_unit = np.select([unit == "kg", unit == "m3", unit == "qm"],
                         [1.0, x["Rohdichte (kg/m3)"].astype(float), x["Flaechengewicht (kg/m2)"].astype(float)],
                         np.nan)
    kg = x["Bezugsgroesse"].astype(float) * per_unit
    if kg.isna().any():
        raise ValueError(f"Unsupported declared unit or missing density: {x.loc[kg.isna(), 'Name (en)'].tolist()}")
    f = x["Umrechungsfaktor auf 1kg"].astype(float)
    bad = f.notna() & ((f * kg - 1).abs() > 0.02)
    if bad.any():
        raise ValueError(f"Conversion factor disagrees with kg per unit: {x.loc[bad, 'Name (en)'].tolist()}")
    return kg


def extract(csv_path=None, cfg: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (datasets, factors): the per-dataset table and the per-material table."""
    cfg = cfg or load_config()
    files = cfg["files"]
    obd = pd.read_csv(csv_path or DATA_SOURCES / files["oekobaudat"], sep=";", encoding="latin-1", low_memory=False)
    obd = obd[obd["Modul"] == "A1-A3"].drop_duplicates("UUID")
    sel = read_table(DATA_MANUAL / files["manual"]["ef_selection"])
    materials = read_table(DATA_MANUAL / files["manual"]["materials"]).set_index("material")

    x = sel.merge(obd, left_on="uuid", right_on="UUID", how="left", validate="m:1", indicator=True)
    missing = x[x["_merge"] != "both"]
    if len(missing):
        raise KeyError(f"UUIDs not in the OEKOBAUDAT export: {missing[['material', 'role', 'uuid']].to_dict('records')}")
    kg = _kg_per_declared_unit(x)
    gwp = {k: x[c].astype(float) for k, c in GWP.items()}
    factor = x["factor"].fillna(1.0).astype(float) if "factor" in x else pd.Series(1.0, index=x.index)
    long = pd.DataFrame({
        "source": RELEASE, "material": x["material"], "role": x["role"], "uuid": x["uuid"], "version": x["Version"],
        "name_en": x["Name (en)"], "name_de": x["Name (de)"], "type": x["Typ"], "country": x["Laenderkennung"],
        "reference_year": x["Referenzjahr"], "conformity": x["Konformitaet"],
        "declared_amount": x["Bezugsgroesse"], "declared_unit": x["Bezugseinheit"], "kg_per_declared_unit": kg,
        "gwp_fossil_A1A3": gwp["fossil"], "gwp_luluc_A1A3": gwp["luluc"], "gwp_biogenic_A1A3": gwp["biogenic"],
        "gwp_total_A1A3": gwp["total"],
        "factor": factor,
        "ef_kgco2e_per_kg": factor * (gwp["fossil"] + gwp["luluc"]) / kg,   # GWP excluding biogenic carbon
        "biogenic_kgco2_per_kg": gwp["biogenic"] / kg,
        "selection_note": x["note"].fillna(""), "downloaded_from": SOURCE_PAGE,
    })

    ef = long.pivot(index="material", columns="role", values="ef_kgco2e_per_kg")
    name = long.pivot(index="material", columns="role", values="name_en")
    central = long[long["role"] == "value"].set_index("material")
    inc = materials["emission_factor"] == "dataset"
    wide = pd.DataFrame(index=materials.index)
    wide["included"] = np.where(inc, "yes", "no")
    wide["ef_dataset"] = (central["name_en"] + " (" + central["type"] + ", " + central["country"] + ")").reindex(wide.index)
    for role in ("value", "low", "high"):
        wide[f"ef_{role}"] = ef[role].reindex(wide.index)
    wide["ef_low_dataset"] = name["low"].reindex(wide.index)
    wide["ef_high_dataset"] = name["high"].reindex(wide.index)
    for role in sorted(set(ef.columns) - {"value", "low", "high", "bound_low", "bound_high"}):
        wide[f"ef_{role}"] = ef[role].reindex(wide.index)           # extra variant, e.g. cem3 (concrete only)
        wide[f"ef_{role}_dataset"] = name[role].reindex(wide.index)
    # stored biogenic carbon (memo only): timber only; other materials carry only packaging traces
    bio = -central["biogenic_kgco2_per_kg"].reindex(wide.index)
    wide["biogenic_kgco2_per_kg"] = np.where(~inc, np.nan, np.where(wide.index == "hout", bio, 0.0))
    for b in ("bound_low", "bound_high"):
        wide[b] = ef[b].reindex(wide.index).where(~inc) if b in ef.columns else np.nan
    wide["notes"] = np.where(inc, central["selection_note"].reindex(wide.index), materials["note"])
    if wide.loc[inc, ["ef_value", "ef_low", "ef_high"]].isna().any().any():
        raise ValueError("An included material lacks a value, low or high dataset in the selection file")
    return long, wide.reset_index()


def _write(path, head: str, df: pd.DataFrame) -> None:
    # '\n' line ends: pandas' default plus write_text on Windows would give '\r\r\n' (blank rows in Excel).
    path.write_text(head + df.to_csv(index=False, lineterminator="\n"), encoding="utf-8", newline="")


def main(argv=None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    cfg = load_config()
    long, wide = extract(argv[0] if argv else None, cfg)
    m = cfg["files"]["manual"]
    head = (f"# Emission factors, A1-A3, kg CO2e per kg (GWP-fossil + GWP-luluc, EN 15804+A2), from {RELEASE} (BMWSB/BBSR),\n"
            f"# {SOURCE_PAGE}. Written by nhsm.oekobaudat on {dt.date.today().isoformat()} from "
            f"data/manual/{m['ef_selection']}.\n"
            "# biogenic_kgco2_per_kg = carbon stored in timber (memo, not subtracted). bound_low/high: bounding only.\n")
    _write(DATA_MANUAL / m["ef"], head, wide)
    _write(DATA_MANUAL / m["ef_datasets"], head, long)
    print(wide[["material", "ef_value", "ef_low", "ef_high", "biogenic_kgco2_per_kg", "bound_low", "bound_high"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
