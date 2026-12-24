"""Further analyses of the light version.
Usage: light_version_analyses.py <reference_groups|reference_groups_pooled_scores|without_reference_curves|number_of_siblings|components_10_groups|performance_measures|random_splits>
"""

import sys, numpy as np, pandas as pd
from forecasting_task import *
import growth_chart as CH, parametric_laws as BL

OUT = DT.ROOT + "/results"
THREE_SIZES = ((24, 3), (32, 3), (40, 3))


def pooled(V, T, Y, ref, new, k, f):
    """Boosted trees over all algorithms on the features of a single curve."""
    import lightgbm as lgb

    n = np.arange(k, -1, -4)[::-1]
    F = CH.curve_features(V, T, k)
    X = np.concatenate([F, CH.log_odds(V[:, :, n])], -1)
    y = Y[:, :, k + 8 * f]
    s = np.isfinite(F[..., 0])
    d, l = np.where(ref[:, None] & s & np.isfinite(y))
    a, b = np.where(new[:, None] & s)
    P = np.full(y.shape, np.nan)
    m = lgb.LGBMRegressor(
        n_estimators=300,
        learning_rate=0.04,
        num_leaves=15,
        min_child_samples=min(25, max(5, len(d) // 40)),
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        reg_lambda=5,
        verbose=-1,
        n_jobs=1,
        random_state=0,
    )
    P[a, b] = CH.inverse_log_odds(
        X[a, b, 0]
        + m.fit(np.c_[X[d, l], l], CH.log_odds(y[d, l]) - X[d, l, 0], categorical_feature=[X.shape[-1]]).predict(
            np.c_[X[a, b], b]
        )
    )
    return P


def simple(V, T, Y, ref, new, k, f):
    """Median gain, ridge regression and nearest curves for each algorithm."""
    from sklearn.linear_model import RidgeCV

    n = np.arange(k, -1, -4)[::-1]
    F = CH.curve_features(V, T, k)
    X = np.concatenate([F, CH.log_odds(V[:, :, n])], -1)
    y = Y[:, :, k + 8 * f]
    s = np.isfinite(F[..., 0])
    g = CH.log_odds(np.nan_to_num(y)) - F[..., 0]
    A, B, C = [np.full(y.shape, np.nan) for _ in range(3)]
    for l in range(V.shape[1]):
        r, a = np.where(ref & s[:, l] & np.isfinite(y[:, l]))[0], np.where(new & s[:, l])[0]
        if len(a) == 0 or len(r) < 3:
            continue
        A[a, l] = CH.inverse_log_odds(F[a, l, 0] + np.median(g[r, l]))
        m, sd = X[r, l].mean(0), X[r, l].std(0) + 1e-6
        B[a, l] = CH.inverse_log_odds(
            F[a, l, 0] + RidgeCV(np.logspace(-1, 4, 20)).fit((X[r, l] - m) / sd, g[r, l]).predict((X[a, l] - m) / sd)
        )
        va, vb = 1 - V[r, l, : k + 1], 1 - V[a, l, : k + 1]
        D = ((va[None] - vb[:, None]) ** 2).sum(-1)
        nn = np.argsort(D, 1)[:, :5]
        c = (va[nn] * vb[:, None]).sum(-1) / ((va[nn] ** 2).sum(-1) + 1e-12)
        C[a, l] = 1 - np.clip(((1 - y[r, l])[nn] * c).mean(1), 0, 1)
    return A, B, C


def error(P, Y, k, f, sel):
    """Mean absolute error of each dataset over the algorithms."""
    e = 100 * np.abs(P - Y[:, :, k + 8 * f])
    e = np.where(np.isfinite(P), e, np.nan)[sel]
    return np.nanmean(e, 1)


def reference_groups(L):
    """Selections of m reference groups."""
    V, T, Y, group, fo = L["V"], L["T"], L["Y"], L["group"], L["fold"]
    V, T, Y = [np.where(np.arange(28)[None, :, None] == CONSTANT, np.nan, a) for a in (V, T, Y)]
    rows = []
    for m in (5, 10, 20, 40, 80, 155):
        for selection in range(3 if m < 155 else 1):
            for k, f in THREE_SIZES:
                P = {
                    n: np.full(V.shape[:2], np.nan)
                    for n in (
                        "Light version",
                        "Light version without siblings",
                        "Boosted trees, pooled",
                        "Median gain",
                        "Ridge",
                        "Nearest curves",
                    )
                }
                for q in range(NF):
                    new = fo == q
                    U = np.unique(group[~new])
                    big = [u for u in U if np.isfinite(Y[group == u][:, :, k + 8 * f]).any()]
                    use = np.random.default_rng(1000 * selection + q).permutation(big)[:m]
                    ref = np.isin(group, use)
                    P["Light version"][new] = CH.forecast(V, T, Y, ref, new, k, f)[new]
                    P["Light version without siblings"][new] = CH.forecast(V, T, Y, ref, new, k, f, siblings=False)[
                        new
                    ]
                    P["Boosted trees, pooled"][new] = pooled(V, T, Y, ref, new, k, f)[new]
                    for n, p in zip(("Median gain", "Ridge", "Nearest curves"), simple(V, T, Y, ref, new, k, f)):
                        P[n][new] = p[new]
                for n, p in P.items():
                    e = error(p, Y, k, f, ~L["development"])
                    p2 = p.copy()
                    p2[:, L["algorithms"].index("TabNet")] = np.nan
                    e2 = error(p2, Y, k, f, ~L["development"])
                    rows += [
                        dict(
                            m=m,
                            selection=selection,
                            k=k,
                            f=f,
                            method=n,
                            dataset=int(d),
                            error=v,
                            error_without_tabnet=v2,
                        )
                        for d, v, v2 in zip(L["ids"][~L["development"]], e, e2)
                        if np.isfinite(v)
                    ]
        print(
            m,
            pd.DataFrame([r for r in rows if r["m"] == m]).groupby("method").error.mean().round(3).to_dict(),
            flush=True,
        )
    pd.DataFrame(rows).to_csv(OUT + "/reference_groups_light.csv", index=False)


def reference_groups_pooled_scores(L, sizes=(5, 10, 20, 40, 80, 155)):
    """The same selections with one shared chart in place of separate charts."""
    V, T, Y, group, fo = L["V"], L["T"], L["Y"], L["group"], L["fold"]
    V, T, Y = [np.where(np.arange(28)[None, :, None] == CONSTANT, np.nan, a) for a in (V, T, Y)]
    rows = []
    for m in sizes:
        for selection in range(3 if m < 155 else 1):
            for k, f in THREE_SIZES:
                P = np.full(V.shape[:2], np.nan)
                for q in range(NF):
                    new = fo == q
                    U = np.unique(group[~new])
                    big = [u for u in U if np.isfinite(Y[group == u][:, :, k + 8 * f]).any()]
                    use = np.random.default_rng(1000 * selection + q).permutation(big)[:m]
                    P[new] = CH.forecast(V, T, Y, np.isin(group, use), new, k, f, separate_charts=False)[new]
                e = error(P, Y, k, f, ~L["development"])
                P[:, L["algorithms"].index("TabNet")] = np.nan
                e2 = error(P, Y, k, f, ~L["development"])
                rows += [
                    dict(
                        m=m,
                        selection=selection,
                        k=k,
                        f=f,
                        method="Light version with pooled scores",
                        dataset=int(d),
                        error=v,
                        error_without_tabnet=v2,
                    )
                    for d, v, v2 in zip(L["ids"][~L["development"]], e, e2)
                    if np.isfinite(v)
                ]
        print(m, round(np.mean([r["error"] for r in rows if r["m"] == m]), 3), flush=True)
    pd.DataFrame(rows).to_csv(OUT + "/reference_groups_light_pooled_scores.csv", index=False)


def without_reference_curves(L):
    """Forecasts for an algorithm without reference curves of its own."""
    V, T, Y, fo = L["V"], L["T"], L["Y"], L["fold"]
    V, T, Y = [np.where(np.arange(28)[None, :, None] == CONSTANT, np.nan, a) for a in (V, T, Y)]
    rows = []
    for l in [x for x in range(28) if x != CONSTANT]:
        for k, f in THREE_SIZES:
            P = np.full(V.shape[:2], np.nan)
            for q in range(NF):
                new = fo == q
                V1, T1, Y1 = V.copy(), T.copy(), Y.copy()
                for a in (V1, T1, Y1):
                    a[~new, l] = np.nan
                P[new, l] = CH.forecast(V1, T1, Y1, ~new, new, k, f)[new, l]
            e = 100 * np.abs(P[:, l] - Y[:, l, k + 8 * f])
            rows += [
                dict(l=l, k=k, f=f, dataset=int(d), error=v)
                for d, v, c in zip(L["ids"], e, ~L["development"])
                if c and np.isfinite(v)
            ]
        print(
            L["algorithms"][l],
            round(np.mean([r["error"] for r in rows if r["l"] == l]), 3),
            flush=True,
        )
    pd.DataFrame(rows).to_csv(OUT + "/without_reference_curves_light.csv", index=False)


def number_of_siblings(L):
    """Forecasts for ten target algorithms with 0 to 26 siblings, for six random selections of target algorithms and
    siblings."""
    V, T, Y, fo = L["V"], L["T"], L["Y"], L["fold"]
    V, T, Y = [np.where(np.arange(28)[None, :, None] == CONSTANT, np.nan, a) for a in (V, T, Y)]
    rows = []
    A = np.array([x for x in range(28) if x != CONSTANT])
    nm = L["algorithms"]
    fast = [nm.index(x) for x in ("GaussianNB", "NearestCentroid", "KNN", "Decision Tree", "RidgeClassifier")]
    for r in range(6):
        p = np.random.default_rng(r).permutation([a for a in A if a not in fast])
        ask, rest = p[:10], np.random.default_rng(50 + r).permutation(np.r_[p[10:], fast])
        for s, vis in [
            (0, None),
            (1, rest[:1]),
            (2, rest[:2]),
            (4, rest[:4]),
            (8, rest[:8]),
            (16, rest[:16]),
            (26, A),
            ("five fast", fast),
        ]:
            for k, f in THREE_SIZES:
                P = np.full(V.shape[:2], np.nan)
                for q in range(NF):
                    new = fo == q
                    P[new] = CH.forecast(
                        V, T, Y, ~new, new, k, f, siblings=s != 0, visible=vis if s not in (0, 26) else None
                    )[new]
                e = 100 * np.abs(P - Y[:, :, k + 8 * f])
                d, l = np.where(np.isfinite(e) & ~L["development"][:, None] & np.isin(np.arange(28), ask)[None])
                rows += [
                    dict(s=str(s), selection=r, k=k, f=f, dataset=int(L["ids"][a]), l=int(b), error=e[a, b])
                    for a, b in zip(d, l)
                ]
        x = pd.DataFrame([q for q in rows if q["selection"] == r])
        print(
            r,
            x.groupby(["s", "l"])
            .error.mean()
            .unstack(0)
            .pipe(lambda z: (1 - z.div(z["0"], axis=0)).mean() * 100)
            .round(1)
            .to_dict(),
            flush=True,
        )
    pd.DataFrame(rows).to_csv(OUT + "/number_of_siblings_light.csv", index=False)


def components_10_groups(L):
    """Variants of the light version with 10 reference groups."""
    V, T, Y, group, fo = L["V"], L["T"], L["Y"], L["group"], L["fold"]
    V, T, Y = [np.where(np.arange(28)[None, :, None] == CONSTANT, np.nan, a) for a in (V, T, Y)]
    rows = []
    for v, kw in {
        "complete": {},
        "pooled_scores_without_siblings": dict(separate_charts=False, siblings=False),
        "pooled_scores": dict(separate_charts=False),
        "without_siblings": dict(siblings=False),
        "trees_only": dict(models=("trees",)),
        "ridge_only": dict(models=("ridge",)),
        "current_size_only": dict(size_shifts=(0,)),
    }.items():
        for selection in range(1):
            for k, f in THREE_SIZES:
                P = np.full(V.shape[:2], np.nan)
                for q in range(NF):
                    new = fo == q
                    U = np.unique(group[~new])
                    big = [u for u in U if np.isfinite(Y[group == u][:, :, k + 8 * f]).any()]
                    use = np.random.default_rng(1000 * selection + q).permutation(big)[:10]
                    P[new] = CH.forecast(V, T, Y, np.isin(group, use), new, k, f, **kw)[new]
                e = error(P, Y, k, f, ~L["development"])
                P[:, L["algorithms"].index("TabNet")] = np.nan
                e2 = error(P, Y, k, f, ~L["development"])
                rows += [
                    dict(part=v, selection=selection, k=k, f=f, dataset=int(d), error=x, error_without_tabnet=x2)
                    for d, x, x2 in zip(L["ids"][~L["development"]], e, e2)
                    if np.isfinite(x)
                ]
        print(v, round(np.mean([r["error"] for r in rows if r["part"] == v]), 3), flush=True)
    pd.DataFrame(rows).to_csv(OUT + "/components_10_groups_light.csv", index=False)


def performance_measures(L0):
    """Accuracy, F1 score, AUC and log-loss in LCDB 1.0."""
    import lcdb10_data as D10

    rows = []
    n = DT.SIZES.astype(float)
    for m in ("accuracy", "f1", "auc", "logloss"):
        L = D10.table(m)
        V, T, Y, fo = L["V"], L["T"], L["Y"], DT.folds(L["group"], NF)
        for k, f in THREE_SIZES:
            P = {
                x: np.full(V.shape[:2], np.nan)
                for x in (
                    "Light version",
                    "Light version without siblings",
                    "Boosted trees, pooled",
                    "Median gain",
                    "Ridge",
                    "Nearest curves",
                    "POW3",
                    "MMF4",
                    "Last value",
                )
            }
            s = np.isfinite(V[:, :, : k + 1]).all(2) & np.isfinite(T[:, :, : k + 1]).all(2)
            P["Last value"][s] = V[s][:, k]
            for x in ("POW3", "MMF4"):
                P[x][s] = 1 - np.clip(
                    BL.fit_predict(x, n[: k + 1 : 4], 1 - V[s][:, : k + 1 : 4], n[[k + 8 * f]])[:, 0], 0, 1
                )
            for q in range(NF):
                new = fo == q
                P["Light version"][new] = CH.forecast(V, T, Y, ~new, new, k, f)[new]
                P["Light version without siblings"][new] = CH.forecast(V, T, Y, ~new, new, k, f, siblings=False)[new]
                P["Boosted trees, pooled"][new] = pooled(V, T, Y, ~new, new, k, f)[new]
                for x, p in zip(("Median gain", "Ridge", "Nearest curves"), simple(V, T, Y, ~new, new, k, f)):
                    P[x][new] = p[new]
            for x, p in P.items():
                e = error(p, Y, k, f, slice(None))
                rows += [
                    dict(metric=m, k=k, f=f, method=x, dataset=int(d), error=v)
                    for d, v in zip(L["ids"], e)
                    if np.isfinite(v)
                ]
        print(
            m,
            pd.DataFrame([r for r in rows if r["metric"] == m]).groupby("method").error.mean().round(3).to_dict(),
            flush=True,
        )
    pd.DataFrame(rows).to_csv(OUT + "/performance_measures_light.csv", index=False)


def random_splits(L0):
    """Observed curves averaged over 1, 2, 5 or 25 random splits."""
    import lcdb10_data as D10

    rows = []
    n = DT.SIZES.astype(float)
    R = D10.table("accuracy")
    fo = DT.folds(R["group"], NF)
    for r in (1, 2, 5, 25):
        for sd in range(2 if r < 25 else 1):
            N = R if r == 25 else D10.table("accuracy", r, sd)
            for k, f in THREE_SIZES:
                P = {
                    x: np.full(R["V"].shape[:2], np.nan)
                    for x in (
                        "Light version",
                        "Light version without siblings",
                        "Boosted trees, pooled",
                        "POW3",
                        "MMF4",
                        "Last value",
                    )
                }
                s = np.isfinite(N["V"][:, :, : k + 1]).all(2) & np.isfinite(N["T"][:, :, : k + 1]).all(2)
                P["Last value"][s] = N["V"][s][:, k]
                for x in ("POW3", "MMF4"):
                    P[x][s] = 1 - np.clip(
                        BL.fit_predict(x, n[: k + 1 : 4], 1 - N["V"][s][:, : k + 1 : 4], n[[k + 8 * f]])[:, 0], 0, 1
                    )
                for q in range(NF):
                    new = fo == q
                    V, T = np.where(new[:, None, None], N["V"], R["V"]), np.where(new[:, None, None], N["T"], R["T"])
                    a = (V, T, R["Y"], ~new, new, k, f)
                    P["Light version"][new] = CH.forecast(*a)[new]
                    P["Light version without siblings"][new] = CH.forecast(*a, siblings=False)[new]
                    P["Boosted trees, pooled"][new] = pooled(*a)[new]
                for x, p in P.items():
                    e = error(p, R["Y"], k, f, slice(None))
                    rows += [
                        dict(r=r, selection=sd, k=k, f=f, method=x, dataset=int(d), error=v)
                        for d, v in zip(R["ids"], e)
                        if np.isfinite(v)
                    ]
        print(
            r,
            pd.DataFrame([q for q in rows if q["r"] == r]).groupby("method").error.mean().round(3).to_dict(),
            flush=True,
        )
    pd.DataFrame(rows).to_csv(OUT + "/random_splits_light.csv", index=False)


if __name__ == "__main__":
    globals()[sys.argv[1]](load())
