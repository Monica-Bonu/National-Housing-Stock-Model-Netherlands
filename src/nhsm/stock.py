"""Stock-driven dynamic dwelling stock model.

Timing: the stock is measured on 1 January of year t. Demolitions and new construction happen during
year t. New construction N(t) is what is needed to reach the required stock D(t+1) on 1 January of the
next year, and enters the stock as a new cohort aged 0 on 1 January t+1:

    N(t) = max(0, D(t+1) - [S(t) - demolitions(t) - other withdrawals(t)])

Other withdrawals (CBS 'overige onttrekking': dwellings merged or given another use) are a fixed share of the
stock, spread evenly over the cohorts. With withdrawal_rate = 0 only demolitions leave the stock.

A surplus (surviving stock above D(t+1)) is kept as extra vacancy, never demolished early.

N(t) are all additions to the stock. A share c of them are conversions of existing non-residential buildings
(CBS 'overige toevoeging'); the rest, (1 - c) N(t), is new build. Only new build gets floor area a_new
(materials follow floor area). With c = 0 every addition is new build.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .survival import demolitions


@dataclass
class StockResult:
    table: pd.DataFrame           # one row per construction year t (2025..2049)
    stock: pd.Series              # stock on 1 January, 2025..2050
    required: pd.Series           # D(t) = r(t) * H(t), 2025..2050
    demolitions_by_cohort: pd.DataFrame  # rows: year t; columns: 2025 cohort labels + 'new (built 2025+)'


def run_stock(H: pd.Series, r, build_year, stock_2025, k: float, lam: float,
              a_new: float, cohort_labels=None, never_demolish=None, conversion_share: float = 0.0,
              withdrawal_rate: float = 0.0) -> StockResult:
    """Run the yearly stock loop for one household path H(t).

    H : households on 1 January, indexed by year (2025..2050)
    r : dwellings per household; a constant or a Series indexed like H
    build_year, stock_2025 : build years and stocks on 1 January 2025 of the existing cohorts
    k, lam : Weibull shape and scale
    a_new : usable floor area (m2 GO) per new dwelling
    cohort_labels : label per existing cohort; cohorts with the same label are summed in
                    `demolitions_by_cohort` (e.g. single-year cohorts reported by construction class)
    never_demolish : optional boolean mask over the existing cohorts (variant only)
    conversion_share : share c of the additions N(t) that are conversions, not new build
    withdrawal_rate : other withdrawals per year, as a share of the stock on 1 January
    """
    years = H.index.to_numpy()
    r_t = pd.Series(r, index=H.index) if np.isscalar(r) else r.reindex(H.index)
    D = (r_t * H).to_numpy(float)

    n0, n_years = len(stock_2025), len(years) - 1
    # One slot per existing cohort plus one per construction year (filled as the loop runs).
    by = np.concatenate([np.asarray(build_year, float), years[:-1] + 1.0])
    st = np.concatenate([np.asarray(stock_2025, float), np.zeros(n_years)])
    protect = np.zeros(n0 + n_years, bool)
    if never_demolish is not None:
        protect[:n0] = np.asarray(never_demolish, bool)

    rows, dem_rows = [], np.zeros((n_years, n0 + 1))
    stock_series = [st.sum()]
    for i, t in enumerate(years[:-1]):
        live = n0 + i                                   # cohorts that exist on 1 January t
        stock_t = st[:live].sum()
        dem_c = demolitions(st[:live], t - by[:live], k, lam, protect[:live])
        dem = dem_c.sum()
        withdrawn_c = withdrawal_rate * st[:live]
        withdrawn = withdrawn_c.sum()
        surviving = stock_t - dem - withdrawn
        n_new = max(0.0, D[i + 1] - surviving)
        st[:live] -= dem_c + withdrawn_c
        st[live] = n_new                                # new cohort, aged 0 on 1 January t+1
        stock_next = st[:live + 1].sum()
        rows.append({
            "year": t, "stock_1jan": stock_t, "required_1jan": D[i],
            "demolitions": dem, "other_withdrawals": withdrawn, "surviving": surviving, "required_next": D[i + 1],
            "new_dwellings": n_new, "new_build": (1 - conversion_share) * n_new,
            "conversions": conversion_share * n_new, "new_floor_area_m2": (1 - conversion_share) * n_new * a_new,
            "extra_vacancy_next": max(0.0, surviving - D[i + 1]), "stock_next": stock_next,
            "mass_balance_error": stock_next - (stock_t + n_new - dem - withdrawn),
        })
        dem_rows[i, :n0] = dem_c[:n0]
        dem_rows[i, n0] = dem_c[n0:].sum()
        stock_series.append(stock_next)

    table = pd.DataFrame(rows).set_index("year")
    labels = list(cohort_labels) if cohort_labels is not None else [f"c{i}" for i in range(n0)]
    dem_by = pd.DataFrame(dem_rows[:, :n0], index=table.index, columns=labels)
    dem_by = dem_by.T.groupby(level=0, sort=False).sum().T       # sum cohorts that share a label
    dem_by["new (built 2025+)"] = dem_rows[:, n0]
    return StockResult(table=table, stock=pd.Series(stock_series, index=years, name="stock"),
                       required=pd.Series(D, index=H.index, name="required"), demolitions_by_cohort=dem_by)
