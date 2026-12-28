"""One-at-a-time sensitivity tests.

The tests are listed in config/parameters.yaml (`sensitivity:`). Each test sets one model setting to a
low and a high value; S0-S3 are rerun and the split is recalculated. Notebook 04 reports the change in cumulative
S1 emissions (all materials, average factors included); the table in outputs/ also holds the shares.
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from . import inputs, model, survival
from .attribution import EXTRA_PART, MAIN_PARTS
from .inputs import InputData


def _calculated(data: InputData) -> dict:
    """Values a test can refer to as 'calc:<name>'."""
    fa = inputs.floor_area(data)
    yang = data.cfg["demolition"]["literature"]["yang_2022_netherlands"]
    return {"target_low": inputs.calibration_target(data, "low"), "target_high": inputs.calibration_target(data, "high"),
            "a_low": fa.a_low, "a_high": fa.a_high,
            "lam_yang": yang["mean"] / (survival.mean_lifetime(yang["k"], 1.0)),
            "conversion_min": inputs.conversion_share(data, "min"), "conversion_max": inputs.conversion_share(data, "max")}


def _resolve(value, cfg: dict, calc: dict):
    if isinstance(value, str) and value.startswith("cfg:"):
        node = cfg
        for key in value[4:].split("."):
            node = node[key]
        return node
    if isinstance(value, str) and value.startswith("calc:"):
        return calc[value[5:]]
    return value


def cases(data: InputData) -> list[dict]:
    """The sensitivity cases from the config, with values resolved and labels filled in."""
    cfg = data.cfg
    calc = _calculated(data)
    y0, y1 = cfg["demolition"]["calibration"]["years"]
    out = []
    for test in cfg["sensitivity"]:
        for case, spec in test["cases"].items():
            value = _resolve(spec["value"], cfg, calc)
            out.append({"input": test["input"], "symbol": test["symbol"], "case": case,
                        "setting": {test["setting"]: value}, "extra": bool(test.get("extra", False)),
                        "value": spec["label"].format(value=value, y0=y0, y1=y1)})
    return out


PARTS = (*MAIN_PARTS, EXTRA_PART)


def _summary(res: model.RunResult, metric: str) -> dict:
    cs = model.cumulative_split(res, metric)
    return {"total": cs["parts"]["total_S1"], **{f"share_{p}": cs["shares"].get(p, 0.0) for p in PARTS}}


def _row(res: model.RunResult, metric: str, **label) -> dict:
    em, dw = _summary(res, metric), _summary(res, "new_dwellings")
    surplus = {s: int((r.table["extra_vacancy_next"] > 0).sum()) for s, r in res.stock.items()}
    return {**label, "lambda": res.lam, "mean_lifetime": res.mean_lifetime,
            "S1_new_dwellings": dw["total"], "S1_metric_total": em["total"],
            **{f"share_{p}": em[f"share_{p}"] for p in PARTS},
            "dwellings_share_household_size": dw["share_household_size"],
            "years_with_surplus_S0": surplus["S0"], "years_with_surplus_S1": surplus["S1"],
            # implied demolitions in the first construction year (a lifetime must also fit the data)
            "demolitions_2025": float(res.stock["S1"].table["demolitions"].iloc[0])}


def run(data: InputData, base: model.Settings, with_materials: bool = True, n_jobs: int = 1) -> pd.DataFrame:
    """Central run plus every case. `n_jobs` > 1 runs the cases in parallel (joblib)."""
    central = model.run(data, base, with_materials=with_materials)
    cols = central.flows["S1"].columns
    metric = ("emissions_total_tco2e" if "emissions_total_tco2e" in cols
              else "mass_t_included" if "mass_t_included" in cols else "new_dwellings")
    todo = cases(data)
    settings = [replace(base, label=f"{c['input']} {c['case']}", **c["setting"]) for c in todo]
    if n_jobs == 1:
        results = [model.run(data, s, with_materials=with_materials) for s in settings]
    else:
        from joblib import Parallel, delayed
        results = Parallel(n_jobs=n_jobs)(delayed(model.run)(data, s, with_materials) for s in settings)

    rows = [_row(central, metric, input="Central", symbol="", case="central", value="", extra=False)]
    rows += [_row(res, metric, input=c["input"], symbol=c["symbol"], case=c["case"], value=c["value"], extra=c["extra"])
             for c, res in zip(todo, results)]
    df = pd.DataFrame(rows)
    c_em = df.iloc[0]
    df["metric"] = metric
    df["change_S1_metric_pct"] = 100 * (df["S1_metric_total"] / c_em["S1_metric_total"] - 1)
    df["change_share_household_size_pp"] = 100 * (df["share_household_size"] - c_em["share_household_size"])
    # ratio to the observed CBS demolitions (mean sloop over the calibration years, the central target)
    df["demolitions_2025_vs_cbs"] = df["demolitions_2025"] / central.calib_target
    return df
