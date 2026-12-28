"""Weibull survival and calibration of the scale parameter lambda.

S(a) = exp(-(a / lambda)^k) is scipy's `weibull_min(c=k, scale=lambda)`; the functions below are thin
wrappers that add the yearly demolition rate and the calibration.
"""

from __future__ import annotations

import numpy as np
from scipy import optimize, stats


def survival(age, k: float, lam: float):
    """S(a) = exp(-(a / lambda)^k), for a >= 0."""
    return stats.weibull_min.sf(np.maximum(np.asarray(age, dtype=float), 0.0), k, scale=lam)


def demolition_rate(age, k: float, lam: float):
    """Share of a cohort aged a that is demolished during the year: 1 - S(a+1)/S(a).

    Computed as -expm1(log S(a+1) - log S(a)), which stays accurate for very old cohorts where S(a) is tiny.
    """
    a = np.maximum(np.asarray(age, dtype=float), 0.0)
    w = stats.weibull_min(k, scale=lam)
    return -np.expm1(w.logsf(a + 1) - w.logsf(a))


def mean_lifetime(k: float, lam: float) -> float:
    """Mean of the Weibull distribution: lambda * Gamma(1 + 1/k)."""
    return float(stats.weibull_min.mean(k, scale=lam))


def demolitions(stock, age, k: float, lam: float, never_demolish=None) -> np.ndarray:
    """Demolitions per cohort in one year. `never_demolish` is an optional boolean mask."""
    d = np.asarray(stock, float) * demolition_rate(age, k, lam)
    if never_demolish is not None:
        d = np.where(never_demolish, 0.0, d)
    return d


def calibrate_lambda(stock, age, k: float, target: float, never_demolish=None,
                     lo: float = 1.0, hi: float = 10_000.0) -> float:
    """Find lambda so that total demolitions in the base year equal `target` (Brent's method).

    For a fixed age the demolition rate falls as lambda rises, so total demolitions are monotonic
    in lambda and there is one root in [lo, hi].
    """
    def gap(lam):
        return demolitions(stock, age, k, lam, never_demolish).sum() - target

    if not gap(hi) < 0 < gap(lo):
        raise ValueError("Calibration target outside the bracket; widen lo/hi")
    return optimize.brentq(gap, lo, hi, xtol=1e-12, rtol=1e-15)
