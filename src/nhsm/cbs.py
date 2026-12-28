"""Download CBS StatLine tables through the CBS OData v3 API and log each download.

Run once with ``python run.py cbs``. Every table is saved to data/raw under the file name given in
config/parameters.yaml (``files: cbs``; ``<id>.csv`` if not listed), with only the rows the model needs
(e.g. the national row), together with ``data/raw/<id>_columns.csv`` (CBS column definitions and units).
The model and the notebooks only read these files; this module is the one download step. Each download
is appended to ``data/raw/data_log.csv`` with the CBS table version ("Modified"),
the reason for the last CBS delivery and the download time.

CBS open data are published under CC BY 4.0.
"""

from __future__ import annotations

import csv
import datetime as dt
from dataclasses import dataclass

import pandas as pd
import requests

from . import DATA_RAW
from .inputs import load_config

BASE = "https://opendata.cbs.nl/ODataApi/odata"


@dataclass(frozen=True)
class TableSpec:
    table_id: str
    odata_filter: str | None = None
    note: str = ""


# Tables used by the model. National rows only.
TABLES = [
    TableSpec("86030NED", None, "Household forecast 2025-2070: P(t), H(t)"),
    TableSpec("82235NED", None, "Dwelling stock and mutations since 1921: sloop, nieuwbouw, overige toevoeging"),
    TableSpec("82550NED", "RegioS eq 'NL01  '",
              "Dwelling stock by type and construction class, with mean usable floor area (GO); national row"),
    TableSpec("81955NED", "RegioS eq 'NL01  ' and Gebruiksfunctie eq 'A045364'",
              "Dwelling stock mutations (dwellings only); national row; exact stock counts"),
    TableSpec("86036NED", None, "Household forecast intervals 2025-2070: low/high paths for the sensitivity test"),
]


def _get(url: str, params: dict | None = None) -> dict:
    r = requests.get(url, params=params, timeout=120)
    r.raise_for_status()
    return r.json()


def _dimension_titles(table_id: str, props: list[dict]) -> dict[str, dict[str, str]]:
    """Map each dimension's codes to titles, e.g. {'Bouwjaarklasse': {'ZW10401': '1000 tot 1850'}}."""
    out = {}
    for p in props:
        if p.get("Type") in ("Dimension", "GeoDimension", "TimeDimension"):
            key = p["Key"]
            vals = _get(f"{BASE}/{table_id}/{key}")["value"]
            out[key] = {v["Key"]: v["Title"] for v in vals}
    return out


def download(spec: TableSpec, file_name: str | None = None) -> pd.DataFrame:
    tid = spec.table_id
    info = _get(f"{BASE}/{tid}/TableInfos")["value"][0]
    props = _get(f"{BASE}/{tid}/DataProperties")["value"]
    params = {"$filter": spec.odata_filter} if spec.odata_filter else None
    rows = _get(f"{BASE}/{tid}/TypedDataSet", params)["value"]
    if len(rows) >= 10_000:
        raise RuntimeError(f"{tid}: 10,000-row API limit reached; narrow the filter")
    df = pd.DataFrame(rows).drop(columns=["ID"], errors="ignore")

    # Add a readable title column next to each dimension code (codes are kept: they are stable).
    for dim, mapping in _dimension_titles(tid, props).items():
        if dim in df.columns:
            df[dim] = df[dim].str.strip()
            df.insert(df.columns.get_loc(dim) + 1, f"{dim}_title",
                      df[dim].map({k.strip(): v for k, v in mapping.items()}))

    DATA_RAW.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_RAW / (file_name or f"{tid}.csv"), index=False)
    cols = pd.DataFrame(props)[[c for c in ["Type", "Key", "Title", "Unit", "Decimals", "Description"]
                                if c in pd.DataFrame(props).columns]]
    cols.to_csv(DATA_RAW / f"{tid}_columns.csv", index=False)

    log_path = DATA_RAW / "data_log.csv"
    new = not log_path.exists()
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["table_id", "title", "cbs_modified", "cbs_reason_delivery", "cbs_period",
                        "downloaded_utc", "url", "odata_filter", "rows", "used_for"])
        w.writerow([tid, info.get("Title"), info.get("Modified"), info.get("ReasonDelivery"),
                    info.get("Period"), dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                    f"{BASE}/{tid}/TypedDataSet", spec.odata_filter or "", len(df), spec.note])
    return df


def main(tables: list[str] | None = None) -> None:
    """Download all tables, or only those whose id is in `tables`."""
    names = load_config()["files"]["cbs"]
    for spec in TABLES:
        if tables and spec.table_id not in tables:
            continue
        df = download(spec, names.get(spec.table_id))
        print(f"{spec.table_id}: {len(df)} rows saved")


if __name__ == "__main__":
    main()
