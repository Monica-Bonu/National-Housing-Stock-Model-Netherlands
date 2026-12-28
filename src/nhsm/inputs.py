"""Read every model input once and check it.

`load_data()` reads the parameter register (config/parameters.yaml), the four CBS tables in data/raw and
the tables in data/manual, checks them with pandera schemas, and returns one `InputData` object. All
other functions take that object, so no file is read twice and the file names live only in the config.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa
import yaml

from . import CONFIG, DATA_MANUAL, DATA_RAW


def load_config(path=None) -> dict:
    with open(path or CONFIG / "parameters.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_table(path) -> pd.DataFrame:
    """Read a CSV whose first lines may be notes starting with '#'.

    Only whole lines starting with '#' are notes, so a '#' inside a value (a colour code) is kept.
    Empty rows, which Excel adds as ',,,', are dropped.
    """
    text = Path(path).read_text(encoding="utf-8-sig")
    lines = [ln for ln in text.splitlines() if not ln.startswith("#")]
    return pd.read_csv(io.StringIO("\n".join(lines))).dropna(how="all").reset_index(drop=True)


def _with_year(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(year=df["Perioden"].str[:4].astype(int))


# ----------------------------------------------------------------------------- schemas
_COUNT = pa.Column(float, pa.Check.ge(0), nullable=True, coerce=True)
_PERIOD = pa.Column(str, pa.Check.str_matches(r"^\d{4}(JJ00|MM\d\d|KW\d\d)$"))


def _cbs_schema(cfg: dict, table: str) -> pa.DataFrameSchema:
    h = cfg["households"]
    cols = {
        "86030NED": {h["P_column"]: pa.Column(float, pa.Check.gt(0), coerce=True),
                     h["H_column"]: pa.Column(float, pa.Check.gt(0), coerce=True),
                     "Eenpersoonshuishouden_10": pa.Column(float, pa.Check.gt(0), coerce=True)},
        "82550NED": {"Woningtype": pa.Column(str), "Bouwjaarklasse": pa.Column(str),
                     "Bouwjaarklasse_title": pa.Column(str), "BeginstandWoningvoorraad_1": _COUNT,
                     "GemiddeldeOppervlakte_2": _COUNT},
        "82235NED": {c: _COUNT for c in ("BeginstandVoorraad_1", "Nieuwbouw_2", "OverigeToevoeging_3",
                                         "OverigeOnttrekking_4", "Sloop_6")},
        "81955NED": {"EindstandVoorraad_8": _COUNT},
        "86036NED": {"Geslacht": pa.Column(str), "PrognoseInterval": pa.Column(str),
                     h["P_column"]: pa.Column(float, pa.Check.gt(0), coerce=True),
                     # households are given for 'men and women' only (empty for the sex-specific rows)
                     h["H_column"]: pa.Column(float, pa.Check.gt(0), nullable=True, coerce=True),
                     "GemiddeldeHuishoudensgrootte_10": pa.Column(float, pa.Check.gt(0), nullable=True, coerce=True)},
    }[table]
    return pa.DataFrameSchema({"Perioden": _PERIOD, **cols}, strict=False)


_POSITIVE = pa.Column(float, pa.Check.ge(0), coerce=True)


def _manual_schemas(materials: list) -> dict:
    """Schemas for data/manual. `materials` = the 13 groups from materials.csv, in MI-table order."""
    return {
        "materials": pa.DataFrameSchema({
            "material": pa.Column(str, unique=True), "name": pa.Column(str),
            "emission_factor": pa.Column(str, pa.Check.isin(["dataset", "excluded"])),
            "colour": pa.Column(str, pa.Check.str_matches(r"^#[0-9a-fA-F]{6}$"))}, strict=False),
        "mi": pa.DataFrameSchema({"type": pa.Column(str, unique=True),
                                  **{m: _POSITIVE for m in materials}, "totaal": _POSITIVE}, strict=True),
        "stock_tonnes": pa.DataFrameSchema({"type": pa.Column(str, unique=True),
                                            "cbs_type": pa.Column(str, pa.Check.isin(["single_family", "multi_family"])),
                                            "total_tonnes": pa.Column(float, pa.Check.gt(0), coerce=True)},
                                           strict=False),
        "mi_alt": pa.DataFrameSchema({"type": pa.Column(str, unique=True)}, strict=False),
        "ef": pa.DataFrameSchema({
            "material": pa.Column(str, pa.Check.isin(materials), unique=True),
            "included": pa.Column(str, pa.Check.isin(["yes", "no"])),
            **{c: pa.Column(float, pa.Check.gt(0), nullable=True, coerce=True)
               for c in ("ef_value", "ef_low", "ef_high", "bound_low", "bound_high")},
            "biogenic_kgco2_per_kg": pa.Column(float, pa.Check.ge(0), nullable=True, coerce=True)}, strict=False),
        "decision_log": pa.DataFrameSchema({c: pa.Column(str) for c in ("Decision", "Choice", "Reason")}, strict=True),
    }


# ----------------------------------------------------------------------------- all inputs
@dataclass
class InputData:
    """Everything the model reads, read once."""
    cfg: dict
    cbs: dict          # CBS table id -> DataFrame (national rows, with a 'year' column)
    manual: dict       # role (config files.manual) -> DataFrame from data/manual
    data_log: pd.DataFrame

    @property
    def materials(self) -> pd.DataFrame:
        """The 13 material groups (data/manual/materials.csv), indexed by key."""
        return self.manual["materials"].set_index("material")


def load_data(cfg: dict | None = None) -> InputData:
    """Read and check every input file named in config `files:`. Raises if a check fails."""
    cfg = cfg or load_config()
    files = cfg["files"]
    cbs = {}
    for table, name in files["cbs"].items():
        df = pd.read_csv(DATA_RAW / name)
        cbs[table] = _with_year(_cbs_schema(cfg, table).validate(df, lazy=True))

    manual = {role: read_table(DATA_MANUAL / name) for role, name in files["manual"].items()}
    materials = manual["materials"]["material"].tolist()
    for role, schema in _manual_schemas(materials).items():
        manual[role] = schema.validate(manual[role], lazy=True)

    # Checks across files: one list of materials everywhere.
    mi_cols = [c for c in manual["mi"].columns if c not in ("type", "totaal")]
    if mi_cols != materials:
        raise ValueError(f"MI table columns {mi_cols} differ from materials.csv {materials}")
    ef = manual["ef"].set_index("material")
    flag = manual["materials"].set_index("material")["emission_factor"]
    if set(ef.index) != set(materials) or ((ef["included"] == "yes") != (flag.reindex(ef.index) == "dataset")).any():
        raise ValueError("emission factor file and materials.csv disagree on the included materials")

    data = InputData(cfg=cfg, cbs=cbs, manual=manual, data_log=pd.read_csv(DATA_RAW / files["data_log"]))
    households(data)      # checks the years and H(2025)
    return data


# ----------------------------------------------------------------------------- households
def households(data: InputData) -> pd.DataFrame:
    """P(t), H(t) and h(t) = P/H for t = start..end (unrounded counts, CBS 86030NED)."""
    cfg = data.cfg
    c = cfg["households"]
    t0, t1 = cfg["time"]["start"], cfg["time"]["end"]
    df = data.cbs[c["table"]]
    df = df[df["Perioden"].str.endswith("JJ00") & df["year"].between(t0, t1)].set_index("year")
    out = pd.DataFrame({"P": df[c["P_column"]], "H": df[c["H_column"]], "h_cbs_rounded": df[c["h_cbs_column"]]},
                       dtype=float)
    out["h"] = out["P"] / out["H"]
    if list(out.index) != list(range(t0, t1 + 1)):
        raise ValueError("Household forecast does not cover every year")
    if int(out.loc[t0, "H"]) != c["H2025_expected"]:
        raise ValueError("H(2025) differs from the value in the register")
    return out


# ----------------------------------------------------------------------------- dwelling stock
def dwelling_stock_2025(data: InputData) -> float:
    """S2025: exact national dwelling stock on 1 January 2025 (CBS 82550NED)."""
    s = data.cfg["stock"]
    d = data.cbs[s["table"]]
    row = d[(d.year == s["edition_year"]) & (d.Woningtype == s["total_type"]) & (d.Bouwjaarklasse == s["total_class"])]
    return float(row["BeginstandWoningvoorraad_1"].iloc[0])


def mutations(data: InputData) -> pd.DataFrame:
    """CBS 82235NED dwelling stock mutations per year (sloop, nieuwbouw, overige toevoeging, ...)."""
    m = data.cbs[data.cfg["demolition"]["calibration"]["table"]]
    return m.set_index("year").drop(columns=["Perioden", "Perioden_title"])


def stock_crosscheck(data: InputData) -> dict:
    """Compare S2025 with 81955NED (exact) and 82235NED (thousands)."""
    s2025 = dwelling_stock_2025(data)
    w = data.cbs[data.cfg["stock"]["crosscheck_table"]]
    end2024 = float(w.loc[w.Perioden == "2024JJ00", "EindstandVoorraad_8"].iloc[0])
    m = mutations(data)
    return {
        "S2025_82550NED": s2025,
        "eindstand2024_81955NED": end2024,
        "beginstand2025_82235NED_x1000": float(m.loc[2025, "BeginstandVoorraad_1"]) * 1000,
        "difference_81955NED": s2025 - end2024,
    }


@dataclass
class Cohorts:
    table: pd.DataFrame      # one row per construction class (as published, with its midpoint)
    cohort: pd.DataFrame     # one row per model cohort: class, build_year, stock_2025, age_2025, end

    @property
    def build_year(self) -> np.ndarray:
        return self.cohort["build_year"].to_numpy()

    @property
    def stock(self) -> np.ndarray:
        return self.cohort["stock_2025"].to_numpy()

    @property
    def age_2025(self) -> np.ndarray:
        return self.cohort["age_2025"].to_numpy()

    @property
    def label(self) -> list:
        return self.cohort["class"].tolist()


def cohorts(data: InputData, oldest_build_year: float | None = None, single_year: bool | None = None) -> Cohorts:
    """Cohorts from 82550NED construction classes, 1 Jan 2025, scaled to S2025.

    Each class 'YYYY tot ZZZZ' covers build years YYYY .. ZZZZ-1. With `single_year` (config default) the
    class is spread evenly over those years, each at mid-year (y + 0.5); otherwise it is one cohort at the
    class midpoint. The oldest class is one cohort at an assumed build year.
    """
    cfg = data.cfg
    c, s = cfg["cohorts"], cfg["stock"]
    single_year = c.get("single_year", False) if single_year is None else single_year
    d = data.cbs[s["table"]]
    d = d[(d.year == s["edition_year"]) & (d.Woningtype == s["total_type"])
          & (d.Bouwjaarklasse != s["total_class"]) & ~d.Bouwjaarklasse.isin(c["exclude_classes"])]
    label = d["Bouwjaarklasse_title"].str.strip()
    years = label.str.extract(r"^(\d{4}) tot (\d{4})$")
    if years.isna().any().any():
        raise ValueError(f"Unexpected construction class: {label[years.isna().any(axis=1)].tolist()}")
    oldest = d["Bouwjaarklasse"].eq(c["oldest_class"]).to_numpy()
    obj = oldest_build_year if oldest_build_year is not None else c["oldest_build_year"]["value"]
    start, end = years[0].astype(int).to_numpy(), years[1].astype(int).to_numpy()
    t = pd.DataFrame({
        "class_code": d["Bouwjaarklasse"].to_numpy(), "class": label.to_numpy(), "start": start, "end": end,
        "build_year": np.where(oldest, float(obj), (start + end) / 2),
        "build_year_rule": np.where(oldest, "assumed (oldest class)", "midpoint"),
        "stock_cbs": d["BeginstandWoningvoorraad_1"].to_numpy(float),
    }).sort_values("start").reset_index(drop=True)
    t["scale"] = dwelling_stock_2025(data) / t["stock_cbs"].sum()
    t["stock_2025"] = t["stock_cbs"] * t["scale"]
    t["age_2025"] = cfg["time"]["start"] - t["build_year"]

    if single_year:
        n = np.where(t["build_year_rule"] == "midpoint", t["end"] - t["start"], 1)
        coh = t.loc[t.index.repeat(n), ["class", "start", "end", "build_year", "build_year_rule", "stock_2025"]]
        offset = coh.groupby(level=0).cumcount().to_numpy()
        spread = (coh["build_year_rule"] == "midpoint").to_numpy()
        coh["build_year"] = np.where(spread, coh["start"] + offset + 0.5, coh["build_year"])
        coh["stock_2025"] = coh["stock_2025"] / np.repeat(n, n)
        t["n_cohorts"] = n
    else:
        coh = t[["class", "start", "end", "build_year", "build_year_rule", "stock_2025"]].copy()
    coh = coh.reset_index(drop=True)
    coh["age_2025"] = cfg["time"]["start"] - coh["build_year"]
    return Cohorts(table=t, cohort=coh)


# ----------------------------------------------------------------------------- conversions
def conversion_share(data: InputData, which: str = "value") -> float:
    """Share of CBS additions that are conversions (overige toevoeging), over the configured years.

    value: sum(OT) / sum(NB + OT); min / max: lowest / highest single-year value of `value`.
    """
    c = data.cfg["conversions"]
    m = mutations(data).loc[c["years"][0]:c["years"][1]]
    nb, ot = (m[c[k]].astype(float) for k in ("new_build_column", "other_additions_column"))
    yearly = ot / (nb + ot)
    return {"value": ot.sum() / (nb + ot).sum(), "min": yearly.min(), "max": yearly.max()}[which]


# ----------------------------------------------------------------------------- other withdrawals
def withdrawal_rate(data: InputData) -> float:
    """Other withdrawals (overige onttrekking) per year as a share of the stock on 1 January, configured years."""
    c = data.cfg["other_withdrawals"]
    m = mutations(data).loc[c["years"][0]:c["years"][1]]
    return float(m[c["column"]].sum() / (m[c["stock_column"]].sum() * 1000))      # CBS gives the stock in thousands


# ----------------------------------------------------------------------------- household forecast intervals
def household_interval(data: InputData, variable: str, bound: str) -> pd.Series:
    """Factor on the central forecast of h (variable 'h') or P ('P') at a 67% interval bound (86036NED).

    The bound/central ratio is normalised to 1 in the start year (the 2025 values are observed) and, for h,
    whose bounds CBS rounds to 2 decimals, smoothed with a quadratic in (t - start) through 1 at the start.
    """
    cfg = data.cfg
    c, hcfg = cfg["household_intervals"], cfg["households"]
    t0, t1 = cfg["time"]["start"], cfg["time"]["end"]
    d = data.cbs[c["table"]]
    d = d[(d["Geslacht"] == c["sex"]) & d["year"].between(t0, t1)]
    col = c["h_column"] if variable == "h" else hcfg["P_column"]
    x = d.pivot(index="year", columns="PrognoseInterval", values=col)
    ratio = x[c[bound]] / x[c["central"]]
    ratio = ratio / ratio.loc[t0]
    if variable == "h":
        dt = (ratio.index - t0).to_numpy(float)
        coef, *_ = np.linalg.lstsq(np.column_stack([dt, dt ** 2]), ratio.to_numpy() - 1, rcond=None)
        ratio = pd.Series(1 + coef[0] * dt + coef[1] * dt ** 2, index=ratio.index)
    return ratio.rename(f"{variable}_{bound}_factor")


# ----------------------------------------------------------------------------- floor area
@dataclass
class FloorArea:
    a_new: float                 # m2 usable floor area (GO) per new dwelling
    w: dict                      # floor-area share per dwelling type
    detail: pd.DataFrame         # counts and mean areas behind a_new and w
    a_low: float
    a_high: float


def _class_area(d: pd.DataFrame, year: int, class_code: str, types: dict) -> pd.DataFrame:
    x = d[(d.year == year) & (d.Bouwjaarklasse == class_code) & d.Woningtype.isin(list(types))]
    x = pd.DataFrame({"type": x.Woningtype.map(types), "type_cbs": x["Woningtype_title"],
                      "class": x["Bouwjaarklasse_title"], "n": x["BeginstandWoningvoorraad_1"],
                      "a_m2": x["GemiddeldeOppervlakte_2"]}).reset_index(drop=True)
    x["floor_area_m2"] = x["n"] * x["a_m2"]
    return x


def _a_mean(x: pd.DataFrame) -> float:
    return float(x["floor_area_m2"].sum() / x["n"].sum())


def floor_area(data: InputData) -> FloorArea:
    f = data.cfg["floor_area"]
    d = data.cbs[f["table"]]
    main = _class_area(d, f["edition_year"], f["class"], f["types"])
    main["w_floor_area"] = main["floor_area_m2"] / main["floor_area_m2"].sum()
    main["w_dwellings"] = main["n"] / main["n"].sum()
    low = _class_area(d, f["edition_year"], f["low_class"], f["types"])
    high = _class_area(d, f["edition_year"], f["high_class"], f["types"])
    return FloorArea(a_new=_a_mean(main), w=dict(zip(main["type"], main["w_floor_area"])),
                     detail=main, a_low=_a_mean(low), a_high=_a_mean(high))


def gross_ratio(data: InputData, type_weights: pd.DataFrame | None = None) -> dict:
    """Usable/gross floor-area ratio g: PBL (RUDIFUN) and the one implied by Van Oorschot's form factors.

    Van Oorschot: g = sum_j w_j / sum_j (w_j / f_j) with w_j the usable floor-area shares of new construction
    and f_j = GO/BVO per type (Tabel 3.2). `use` (config) says which one the benchmark check uses.
    """
    g = data.cfg["gross_floor_area"]
    out = {"pbl": float(g["g"]), "van_oorschot": np.nan}
    if type_weights is not None:
        w = type_weights.set_index("type")["w"]
        f = pd.Series(g["van_oorschot_form_factors"]).reindex(w.index)
        out["van_oorschot"] = float(w.sum() / (w / f).sum())
    out["used"] = out[g.get("use", "pbl")]
    return out


def calibration_target(data: InputData, which: str = "value") -> float:
    """Demolitions (sloop) target for the lambda calibration: mean, or min/max single year."""
    c = data.cfg["demolition"]["calibration"]
    y0, y1 = c["years"]
    s = mutations(data).loc[y0:y1, c["column"]].astype(float)
    return {"value": s.mean(), "low": s.min(), "high": s.max()}[which]
