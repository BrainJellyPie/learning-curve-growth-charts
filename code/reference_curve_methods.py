"""Methods that learn from the reference curves of single algorithms: median gain, nearest curves, ridge regression
and boosted trees, with one model for each algorithm or one shared model for all algorithms
(pooled)."""

import warnings, numpy as np

warnings.filterwarnings("ignore")
from forecasting_task import *
import growth_chart as CH


def features(L, k):
    """Input of the single-curve methods: six curve features and the validation errors at two sizes per doubling."""
    n = np.arange(k, -1, -4)[::-1]
    U = CH.log_odds(L["V"][:, :, n])
    F = CH.curve_features(L["V"], L["T"], k)
    return np.concatenate([F, U], -1)


def run(L, names, tasks=None, use=None, log=True):
    P = {m: np.full((265, 28, len(CURRENT), len(FACTORS)), np.nan, np.float32) for m in names}
    fo = L["fold"]
    base = np.ones(265, bool) if use is None else use
    Y = future_errors(L)
    if "boosted trees" in names or "boosted trees pooled" in names:
        import lightgbm as lgb
    if "ridge" in names:
        from sklearn.linear_model import RidgeCV
    for i, k in enumerate(CURRENT):
        X = features(L, k)
        V = L["V"][:, :, : k + 1]
        now = X[..., 0]
        s = complete_curves(L, k)
        for j, f in enumerate(FACTORS):
            if tasks and (k, f) not in tasks:
                continue
            y = Y[:, :, i, j]
            g = CH.log_odds(np.nan_to_num(y)) - now
            h = np.isfinite(y) & s
            for q in range(NF):
                ref, new = h & (base & (fo != q))[:, None], s & (base & (fo == q))[:, None]
                if "boosted trees pooled" in names:
                    d, l = np.where(ref)
                    a, b = np.where(new)
                    m = lgb.LGBMRegressor(
                        n_estimators=300,
                        learning_rate=0.04,
                        num_leaves=15,
                        min_child_samples=25,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.5,
                        reg_lambda=5,
                        verbose=-1,
                        n_jobs=1,
                        random_state=0,
                    )
                    if len(a) and len(d) > 50:
                        P["boosted trees pooled"][a, b, i, j] = CH.inverse_log_odds(
                            now[a, b]
                            + m.fit(np.c_[X[d, l], l], g[d, l], categorical_feature=[X.shape[-1]]).predict(
                                np.c_[X[a, b], b]
                            )
                        )
                for l in range(28):
                    r, a = np.where(ref[:, l])[0], np.where(new[:, l])[0]
                    if len(a) == 0 or len(r) < 5:
                        continue
                    A, B, gr, nb = X[r, l], X[a, l], g[r, l], now[a, l]
                    if "median gain" in names:
                        P["median gain"][a, l, i, j] = CH.inverse_log_odds(nb + np.median(gr))
                    if "nearest curves" in names:  # five nearest curves, rescaled to the observed curve
                        va, vb = 1 - V[r, l], 1 - V[a, l]
                        D = ((va[None] - vb[:, None]) ** 2).sum(-1)
                        nn = np.argsort(D, 1)[:, :5]
                        c = (va[nn] * vb[:, None]).sum(-1) / ((va[nn] ** 2).sum(-1) + 1e-12)
                        P["nearest curves"][a, l, i, j] = 1 - np.clip(((1 - y[r, l])[nn] * c).mean(1), 0, 1)
                    if "ridge" in names:
                        mu, sd = A.mean(0), A.std(0) + 1e-6
                        P["ridge"][a, l, i, j] = CH.inverse_log_odds(
                            nb + RidgeCV(np.logspace(-1, 4, 20)).fit((A - mu) / sd, gr).predict((B - mu) / sd)
                        )
                    if "boosted trees" in names:
                        P["boosted trees"][a, l, i, j] = CH.inverse_log_odds(
                            nb
                            + lgb.LGBMRegressor(
                                n_estimators=150,
                                learning_rate=0.05,
                                num_leaves=7,
                                min_child_samples=max(2, min(5, len(r) // 4)),
                                verbose=-1,
                                n_jobs=1,
                            )
                            .fit(A, gr)
                            .predict(B)
                        )
            if log:
                print(k, f, flush=True)
    return P


if __name__ == "__main__":
    L = load()
    names = ("median gain", "nearest curves", "ridge", "boosted trees", "boosted trees pooled")
    P = run(L, names)
    np.savez_compressed(
        DT.ROOT + "/results/forecasts_reference_curve_methods.npz", **{m.replace(" ", "_"): p for m, p in P.items()}
    )
    Y = future_errors(L)
    dv = L["development"]
    for m, p in P.items():
        e = 100 * np.abs(p - Y)[dv]
        print(m.ljust(14), [round(float(np.nanmean(np.nanmean(e[:, :, i, 2], 1))), 2) for i in range(6)])
