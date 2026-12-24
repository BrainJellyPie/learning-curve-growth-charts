"""Forecast error by input from the target algorithm and its siblings. All inputs are
compared on the same cases."""

import json, warnings, numpy as np

warnings.filterwarnings("ignore")
from collect_forecasts import *
from main_statistics import bootstrap_mean, group_test

if __name__ == "__main__":
    L = load()
    Y = evaluated_errors(L)[:, :, 1:4, 2]
    te = ~L["development"]
    group = L["group"][te]
    P, Z = methods()
    X = {}
    for v in (
        "single_error",
        "single_error_fast_siblings",
        "single_error_siblings",
        "smoothed_level",
        "smoothed_level_siblings",
        "whole_curve_siblings",
        "without_tabnet",
    ):
        X[v] = np.stack([np.load(R + f"analyses/forecast_{v}_{k}.npy") for k in (24, 32, 40)], -1)
    X["without_siblings"] = np.load(R + "forecasts_without_siblings.npz")["P"][:, :, 1:4, 2]
    X["pooled_scores"] = np.load(R + "forecasts_pooled_scores.npz")["P"][:, :, 1:4, 2]
    X["family_chart"] = P[FAMILY_CHART][:, :, 1:4, 2]
    X["whole_curve"] = P[SINGLE_CURVE][:, :, 1:4, 2]
    for m in ("POW3", "POW4", "LOG2", "ILOG2", "EXPD3", "MMF4", "WBL4", "EXP4", "VAP3", "LOGPOWER3", "Last value"):
        X[m] = P[m][:, :, 1:4, 2]
    ok = np.isfinite(Y) & np.all([np.isfinite(x) for x in X.values()], 0)
    fast = np.isin(
        np.arange(28),
        [
            L["algorithms"].index(x)
            for x in ("GaussianNB", "NearestCentroid", "KNN", "Decision Tree", "RidgeClassifier")
        ],
    )
    O = {}
    for name, o in (("26", ok), ("21 without the five fast algorithms", ok & ~fast[None, :, None])):
        E = {v: np.nanmean(np.nanmean(np.where(o, 100 * np.abs(x - Y), np.nan)[te], 1), 1) for v, x in X.items()}
        f = E["family_chart"]
        base = np.nanmean(f)
        pair = lambda a, b: dict(
            change=[round(100 * z / np.nanmean(E[a]), 6) for z in bootstrap_mean(E[b] - E[a], group)[:3]],
            test=group_test(E[a], E[b], group),
        )
        O[name] = dict(
            mean={v: [round(z, 6) for z in bootstrap_mean(e, group)[:3]] for v, e in E.items()},
            sets=int(np.isfinite(f).sum()),
            added={v: [round(100 * z / base, 6) for z in bootstrap_mean(e - f, group)[:3]] for v, e in E.items()},
            tests={v: list(group_test(e, f, group)) for v, e in E.items() if v != "family_chart"},
            pairs={
                "current error, then siblings": pair("single_error", "single_error_siblings"),
                "current error, then five fast siblings": pair("single_error", "single_error_fast_siblings"),
                "curve of the algorithm, then siblings": pair("without_siblings", "family_chart"),
                "whole curve, then siblings": pair("whole_curve", "whole_curve_siblings"),
                "curve of the algorithm, or current error and siblings": pair(
                    "without_siblings", "single_error_siblings"
                ),
                "level, then siblings": pair("smoothed_level", "smoothed_level_siblings"),
            },
            share=round(
                100
                * float(
                    (np.nanmean(E["single_error"]) - np.nanmean(E["single_error_siblings"]))
                    / (np.nanmean(E["single_error"]) - np.nanmean(E["without_siblings"]))
                ),
                6,
            ),
        )
    json.dump(O, open(R + "input_comparison.json", "w"), indent=1)
