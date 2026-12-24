"""Forecasts at eight times 128, 256 and 512 labels for different inputs of the same network and the same reference data.
Usage: forecast_by_input.py <input> <part> <parts>
single_error                  validation error at the current size
single_error_siblings         validation error at the current size and the scores of all siblings
single_error_fast_siblings    validation error at the current size and the scores of the five fast siblings
smoothed_level                current level of the curve
smoothed_level_siblings       current level of the curve and the scores of all siblings
whole_curve_siblings          input of the single-curve model and the family features
without_tabnet                family chart without TabNet in the families
development_family_chart      family chart on the development data
development_single_curve      single-curve model on the development data"""

import sys, os, warnings, numpy as np

warnings.filterwarnings("ignore")
from forecasting_task import *
import growth_chart as CH, tabular_network
from reference_curve_methods import features


def siblings_only(Z, vis=None):
    """Family features from the scores of the siblings alone: mean of each score, mean of the three lowest level
    scores, mean latest change of the five algorithms with the lowest level scores, and standard deviations of the
    level scores and of the latest changes."""
    out = np.full((*Z.shape[:2], 10), np.nan)
    keep = np.ones(Z.shape[1], bool)
    if vis is not None:
        keep[:] = False
        keep[vis] = True
    for l in range(Z.shape[1]):
        j = keep.copy()
        j[l] = False
        z = Z[:, j]
        o = np.argsort(np.where(np.isfinite(z[..., 0]), z[..., 0], np.inf), 1)
        s = np.take_along_axis(z, o[..., None], 1)
        out[:, l] = np.c_[
            np.nanmean(z, 1),
            np.nanmean(s[:, :3, 0], 1),
            np.nanmean(s[:, :5, 1], 1),
            np.nanstd(z[..., 0], 1),
            np.nanstd(z[..., 1], 1),
        ]
    return out


def table(L, v, ref, k, f):
    """Input, target and the chart values that convert a score to an error."""
    if v == "single_curve":
        X = features(L, k)
        g = CH.log_odds(np.nan_to_num(L["Y"][:, :, k + 8 * f])) - X[..., 0]
        g[~np.isfinite(L["Y"][:, :, k + 8 * f])] = np.nan
        return X, g, X[..., 0], np.zeros(28), np.ones(28)
    if v.startswith("single_error"):
        now = CH.log_odds(L["V"][:, :, k])
        have = np.isfinite(L["Y"][:, :, k + 8 * f]) & np.isfinite(now)
        g = np.where(have, CH.log_odds(np.nan_to_num(L["Y"][:, :, k + 8 * f])) - now, np.nan)
        mu, sd = CH.chart_values(now[..., None], ref)
        mg, sg = CH.chart_values(g[..., None], ref)
        X = (now[..., None] - mu) / sd
        if v != "single_error":
            F = CH.curve_features(L["V"], L["T"], k)
            m_, s_ = CH.chart_values(F, ref)
            vis = (
                None
                if v == "single_error_siblings"
                else [
                    L["algorithms"].index(x)
                    for x in ("GaussianNB", "NearestCentroid", "KNN", "Decision Tree", "RidgeClassifier")
                ]
            )
            X = np.concatenate([X, siblings_only((F - m_) / s_, vis)], -1)
        return X, (g - mg[:, 0]) / sg[:, 0], now, mg[:, 0], sg[:, 0]
    X, t, now, mg, sg = CH.chart_table(L["V"], L["T"], L["Y"], ref, k, f)
    if v == "smoothed_level":
        X = X[..., :1]
    if v == "smoothed_level_siblings":
        X = np.concatenate([X[..., :1], X[..., 6:16]], -1)  # without the rank of the target algorithm
    if v == "whole_curve_siblings":
        A, g, now, mg, sg = table(L, "single_curve", ref, k, f)
        return np.concatenate([A, X[..., 6:]], -1), g, now, mg, sg
    return X, t, now, mg, sg


if __name__ == "__main__":
    v, me, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    L = load()
    fo, dv = L["fold"], L["development"]
    D = DT.ROOT + "/results/analyses"
    dev = v.startswith("development_")
    u = v[len("development_") :] if dev else v
    if v == "without_tabnet":
        for a in "VTY":
            L[a][:, L["algorithms"].index("TabNet")] = np.nan
    for k in (24, 32, 40)[me::n]:
        p = f"{D}/forecast_{v}_{k}.npy"
        if os.path.exists(p):
            continue
        P = np.full((265, 28), np.nan)
        for q in range(NF):
            ref, new = (fo != q) & (dv if dev else True), (fo == q) & (dv if dev else ~dv)
            X, t, now, mg, sg = table(L, u, ref, k, 3)
            ok = np.isfinite(X).all(-1)
            for l in range(28):
                r, a = (
                    np.where(ref & ok[:, l] & np.isfinite(t[:, l]))[0],
                    np.where(new & ok[:, l] & np.isfinite(L["Y"][:, l, k + 24]))[0],
                )
                if len(a) and len(r) >= 5:
                    P[a, l] = CH.inverse_log_odds(
                        now[a, l] + mg[l] + sg[l] * tabular_network.predict_quantiles(X[r, l], t[r, l], X[a, l])[:, 3]
                    )
        np.save(p, P)
        print(v, k, flush=True)
