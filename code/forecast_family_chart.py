"""Forecasts of the family chart, of its variants and of the single-curve model with TabPFN v2.
Usage: forecast_family_chart.py <variant> <part> <parts> [three]
family_chart        scores of the target algorithm and family features
without_siblings    scores of the target algorithm alone
single_curve        single-curve model
pooled_scores       family chart with one shared chart for all algorithms
The option three limits the forecasts to eight times 128, 256 and 512 labels. One table is formed for each target algorithm, current size and factor. Algorithms with fewer than five reference curves are forecast by boosted trees over all algorithms.
"""

import sys, os, warnings, numpy as np

warnings.filterwarnings("ignore")
from forecasting_task import *
import growth_chart as CH
from reference_curve_methods import features

TMP = DT.ROOT + "/results/analyses"
VAR = {"family_chart": dict(), "without_siblings": dict(siblings=False), "pooled_scores": dict(separate_charts=False)}


def table(L, v, ref, k, f):
    """Input, target and the chart values that convert a score to an error."""
    if v == "single_curve":
        X = features(L, k)
        g = CH.log_odds(np.nan_to_num(L["Y"][:, :, k + CH.step(f)])) - X[..., 0]
        g[~np.isfinite(L["Y"][:, :, k + CH.step(f)])] = np.nan
        return X, g, X[..., 0], np.zeros(X.shape[1]), np.ones(X.shape[1])
    return CH.chart_table(L["V"], L["T"], L["Y"], ref, k, f, **VAR[v])


def forecast(L, v, ref, new, k, f, only=None):
    """Quantiles of the future error [dataset, algorithm, level]."""
    import tabular_network

    X, t, now, mg, sg = table(L, v, ref, k, f)
    ok = np.isfinite(X).all(-1)
    Z = np.full((*t.shape, 7), np.nan)
    for l in range(t.shape[1]) if only is None else only:
        r, a = np.where(ref & ok[:, l] & np.isfinite(t[:, l]))[0], np.where(new & ok[:, l])[0]
        if len(a) and len(r) >= 5:
            Z[a, l] = np.sort(
                CH.inverse_log_odds(
                    now[a, l][:, None] + mg[l] + sg[l] * tabular_network.predict_quantiles(X[r, l], t[r, l], X[a, l])
                ),
                -1,
            )
    q = new[:, None] & ok & ~np.isfinite(Z[..., 3])
    if only is not None:
        q &= np.isin(np.arange(t.shape[1]), only)[None]
    if q.any():  # algorithms with fewer than five reference curves
        if v == "single_curve":
            import light_version_analyses as RX

            p = RX.pooled(L["V"], L["T"], L["Y"], ref, new, k, f)
        else:
            p = CH.forecast(L["V"], L["T"], L["Y"], ref, new, k, f, models=("trees",), **VAR[v])
        Z[q] = p[q][:, None]
    return Z


def merge(v):
    """Joins the forecasts of all sizes and factors."""
    Z = np.full((265, 28, len(CURRENT), len(FACTORS), 7), np.nan, np.float32)
    for i, k in enumerate(CURRENT):
        for j, f in enumerate(FACTORS):
            p = f"{TMP}/{v}_{k}_{f}.npy"
            if os.path.exists(p):
                Z[:, :, i, j] = np.load(p)
    np.savez_compressed(DT.ROOT + f"/results/forecasts_{v}.npz", P=Z[..., 3], Z=Z)
    return Z


if __name__ == "__main__":
    v, me, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    os.makedirs(TMP, exist_ok=True)
    L = load()
    fo = L["fold"]
    jobs = [(k, f) for f in FACTORS for k in CURRENT]
    if sys.argv[4:] == ["three"]:
        jobs = [(k, 3) for k in (24, 32, 40)]
    for k, f in jobs[me::n]:
        p = f"{TMP}/{v}_{k}_{f}.npy"
        if os.path.exists(p):
            continue
        Z = np.full((265, 28, 7), np.nan)
        for q in range(NF):
            new = fo == q
            z = forecast(L, v, ~new, new, k, f)
            Z[new] = z[new]
        np.save(p, Z.astype(np.float32))
        print(v, k, f, flush=True)
    merge(v)
