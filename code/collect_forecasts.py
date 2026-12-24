"""Collects the forecasts of all methods. The unit of analysis is a dataset (mean over the algorithms), and intervals
and tests are based on groups of related datasets."""

import os, json, warnings, numpy as np
from forecasting_task import *

R = DT.ROOT + "/results/"
FAMILY_CHART, LIGHT_VERSION, LIGHT_WITHOUT_SIBLINGS, SINGLE_CURVE = (
    "Family chart",
    "Light version",
    "Light version without siblings",
    "Single-curve model",
)
FEW_CURVES = [None]


def load_forecasts():
    """Forecasts P and quantiles Z of every method, with shape [dataset, algorithm, current size, factor]."""
    P, Z = {}, {}
    lw = np.load(R + "forecasts_laws.npz")
    lm = np.load(R + "forecasts_laws_lm.npz")
    for m in ("Last value", "POW3", "POW4", "LOG2", "ILOG2", "EXPD3", "MMF4", "WBL4", "EXP4", "VAP3", "LOGPOWER3"):
        P[m] = lm[m] if m in ("MMF4", "WBL4", "EXP4", "LOGPOWER3") else lw[m]
    a = np.load(R + "forecasts_reference_curve_methods.npz")
    for m, n in (
        ("median_gain", "Median gain"),
        ("nearest_curves", "Nearest curves"),
        ("ridge", "Ridge"),
        ("boosted_trees", "Boosted trees"),
        ("boosted_trees_pooled", "Boosted trees, pooled"),
    ):
        P[n] = a[m]
    for f, n in (
        ("lc_pfn", "LC-PFN"),
        ("chronos2", "Chronos-2"),
        ("real_lc_pfn", "Real-LC-PFN"),
        ("ctx_lc_pfn", "CTX-LC-PFN"),
    ):
        if os.path.exists(R + f"forecasts_{f}.npz"):
            a = np.load(R + f"forecasts_{f}.npz")
            Z[n] = a["Z"]
            P[n] = a["Z"][..., 3]
    for f, n in (
        ("light_without_siblings", LIGHT_WITHOUT_SIBLINGS),
        ("light_complete", LIGHT_VERSION),
        ("single_curve", SINGLE_CURVE),
        ("family_chart", FAMILY_CHART),
    ):
        if os.path.exists(R + f"forecasts_{f}.npz"):
            a = np.load(R + f"forecasts_{f}.npz")
            P[n] = a["P"]
            Z[n] = a["Z"]
    if SINGLE_CURVE in P:
        h = ~np.isfinite(P[SINGLE_CURVE]) & np.isfinite(P["Boosted trees, pooled"])
        P[SINGLE_CURVE] = np.where(
            h, P["Boosted trees, pooled"], P[SINGLE_CURVE]
        )  # boosted trees for algorithms with fewer than five reference curves
    if FAMILY_CHART in P:
        h = np.isfinite(P[FAMILY_CHART]) & (Z[FAMILY_CHART][..., 6] - Z[FAMILY_CHART][..., 0] < 1e-6)
        FEW_CURVES[0] = h
        P[FAMILY_CHART] = np.where(h, P[LIGHT_VERSION], P[FAMILY_CHART])
        Z[FAMILY_CHART] = np.where(
            h[..., None], Z[LIGHT_VERSION], Z[FAMILY_CHART]
        )  # light version for algorithms with fewer than five reference curves
    return P, Z


def methods():
    """Forecasts and quantiles of every method, with the adjusted quantiles of the family chart and of the single-
    curve model (interval_calibration.py)."""
    P, Z = load_forecasts()
    from interval_calibration import calibrated

    if os.path.exists(R + "interval_calibration.json"):
        for n, s in json.load(open(R + "interval_calibration.json")).items():
            h = (Z[n][..., 6] - Z[n][..., 0] > 1e-6) & (~FEW_CURVES[0] if n == FAMILY_CHART else True)
            Z[n] = np.where(h[..., None], calibrated(Z[n], s), Z[n])
    return P, Z


def evaluated_errors(L):
    """Future errors of the 26 target algorithms. TabNet is a sibling but not a target, because its curves in LCDB 1.1
    are flat below the batch size of 1,024 examples."""
    Y = future_errors(L)
    Y[:, L["algorithms"].index("TabNet")] = np.nan
    return Y


def error_per_dataset(P, Y, sel):
    """Mean absolute error in percentage points over the algorithms: [dataset, current size, factor]."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmean(np.where(np.isfinite(Y), 100 * np.abs(P - Y), np.nan)[sel], 1)
