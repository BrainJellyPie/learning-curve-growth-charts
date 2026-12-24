"""The family growth chart and its light version.

curve_features           six features of a curve on the log-odds scale: level, changes over the last four doublings, gap between validation and training error
chart_values             mean and standard deviation of each feature for each algorithm
family_features          eleven features that summarize the scores of the family
forecast                 forecast of the light version, the mean of boosted trees and ridge regression
forecast_with_interval   forecast and prediction intervals of the light version"""

import warnings, numpy as np, lightgbm as lgb
from sklearn.linear_model import RidgeCV

EPS = 0.003
log_odds = lambda e: np.log((np.clip(e, 0, 1) + EPS) / (1 - np.clip(e, 0, 1) + EPS))


def inverse_log_odds(u):
    s = 1 / (1 + np.exp(-u))
    return np.clip(s * (1 + 2 * EPS) - EPS, 0, 1)


def step(f):
    """Number of size indices in f doublings."""
    return int(round(8 * f))  # eight sizes for each doubling


def curve_features(V, T, k):
    """V, T: validation and training error [..., sizes]. k: index of the current size. The features are missing where
    the curve is incomplete."""
    U = log_odds(V[..., : k + 1])
    win = lambda c, h=2: U[..., max(0, c - h) : min(k, c + h) + 1].mean(-1)
    w = np.linalg.pinv(np.c_[np.ones(5), np.arange(-4, 1)])[0]
    now = 0.5 * U[..., k - 4 :] @ w + 0.5 * U[..., k - 2 :].mean(
        -1
    )  # level: mean of a line through the last five sizes and the average of the last three
    p = [now] + [win(k - 8 * i) for i in range(1, min(4, k // 8) + 1)]
    step = [p[i] - p[i + 1] for i in range(len(p) - 1)]
    step += [step[-1]] * (4 - len(step))
    gap = log_odds(V[..., k - 7 : k + 1].mean(-1)) - log_odds(T[..., k - 7 : k + 1].mean(-1))
    F = np.stack([now] + step + [gap], -1)
    F[~(np.isfinite(V[..., : k + 1]).all(-1) & np.isfinite(T[..., : k + 1]).all(-1))] = np.nan
    return F


def chart_values(F, ref, kappa=8):
    """Mean and standard deviation of the features F [dataset, algorithm, feature] over the reference datasets,
    combined with the statistics over all algorithms with weight kappa."""
    R = F[ref]
    M, S = np.nanmean(R, (0, 1)), np.nanstd(R, (0, 1)) + 1e-6
    n = np.isfinite(R).sum(0)
    with np.errstate(all="ignore"):
        m = np.where(n > 0, np.nansum(R, 0) / np.maximum(n, 1), 0)
        v = np.where(n > 0, np.nansum((R - m) ** 2, 0) / np.maximum(n, 1), 0)
    return (n * m + kappa * M) / (n + kappa), np.sqrt((n * v + kappa * S**2) / (n + kappa))


def family_features(Z, visible=None):
    """Mean scores of the siblings, mean of the three lowest level scores, mean latest change of the five algorithms
    with the lowest level scores, two standard deviations and the rank of the algorithm. `visible` limits the
    siblings."""
    if visible is not None:
        return family_features_of(Z, visible)
    ok = np.isfinite(Z[..., 0])
    n = ok.sum(1, keepdims=True)
    T = np.nansum(Z, 1, keepdims=True)
    Z0 = np.where(ok[..., None], Z, 0)
    M = (T - Z0) / np.maximum(n - 1, 1)[..., None]
    a = np.where(ok, Z[..., 0], np.inf)
    o = np.argsort(a, 1)
    srt = np.take_along_axis(a, o, 1)
    b1 = np.take_along_axis(np.where(ok, Z[..., 1], np.nan), o, 1)
    srt = np.where(np.isfinite(srt), srt, np.nan)
    with np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        c = [
            np.nanmean(srt[:, :3], 1),
            np.nanmean(b1[:, :5], 1),
            np.nanstd(srt, 1),
            np.nanstd(np.where(ok, Z[..., 1], np.nan), 1),
        ]
    place = (np.argsort(o, 1) + 0.5) / np.maximum(n, 1)
    X = np.concatenate(
        [M] + [np.broadcast_to(np.nan_to_num(q)[:, None, None], (*Z.shape[:2], 1)) for q in c] + [place[..., None]],
        -1,
    )
    X = X.copy()
    X[~ok] = np.nan
    return X


def family_features_of(Z, visible):
    """Family features when only the algorithms in `visible` are available as siblings."""
    out = np.full((*Z.shape[:2], Z.shape[2] + 5), np.nan)
    vis = np.zeros(Z.shape[1], bool)
    vis[list(visible)] = True
    for l in range(Z.shape[1]):
        k = vis.copy()
        k[l] = True
        out[:, l] = family_features(Z[:, k])[:, np.where(np.where(k)[0] == l)[0][0]]
    return out


def boosted_trees(X, t, w, Q, seed=0, jobs=1, cat=None):
    """Boosted trees over all algorithms."""
    return (
        lgb.LGBMRegressor(
            n_estimators=300,
            learning_rate=0.04,
            num_leaves=15,
            min_child_samples=min(25, max(5, len(X) // 40)),
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.5,
            reg_lambda=5,
            verbose=-1,
            n_jobs=jobs,
            random_state=seed,
        )
        .fit(X, t, sample_weight=w)
        .predict(Q)
    )


def ridge_regressions(X, t, ref, new):
    """One ridge regression for each algorithm with at least five reference curves. X [dataset, algorithm, score], t
    [dataset, algorithm]."""
    out = np.full(t.shape, np.nan)
    ok = np.isfinite(X).all(-1)
    for l in range(t.shape[1]):
        r, a = np.where(ref & ok[:, l] & np.isfinite(t[:, l]))[0], np.where(new & ok[:, l])[0]
        if len(a) and len(r) >= 5:
            out[a, l] = RidgeCV(np.logspace(-1, 4, 16)).fit(X[r, l], t[r, l]).predict(X[a, l])
    return out


def chart_table(V, T, Y, ref, k, f, siblings=True, separate_charts=True, visible=None):
    """Scores of all algorithms at size index k and the score of the future change over f doublings."""
    F = curve_features(V, T, k)
    have = np.isfinite(Y[:, :, k + step(f)])
    mu, sd = (
        chart_values(F, ref) if separate_charts else (np.nanmean(F[ref], (0, 1)), np.nanstd(F[ref], (0, 1)) + 1e-6)
    )
    Z = (F - mu) / sd
    g = np.where(have, log_odds(np.nan_to_num(Y[:, :, k + step(f)])), np.nan) - F[..., 0]
    mg, sg = (
        chart_values(g[..., None], ref)
        if separate_charts
        else (np.full((V.shape[1], 1), np.nanmean(g[ref])), np.full((V.shape[1], 1), np.nanstd(g[ref]) + 1e-6))
    )
    X = np.concatenate([Z, family_features(Z, visible)], -1) if siblings else Z
    return X, (g - mg[:, 0]) / sg[:, 0], F[..., 0], mg[:, 0], sg[:, 0]


def forecast(
    V,
    T,
    Y,
    ref,
    new,
    k,
    f,
    siblings=True,
    separate_charts=True,
    size_shifts=(0, -8, 8),
    shift_weight=0.5,
    models=("trees", "ridge"),
    detail=False,
    jobs=1,
    seed=0,
    visible=None,
):
    """Forecast of the error f doublings above size index k for the datasets in `new` from the datasets in `ref`. The
    boosted trees also learn from half and twice the current size. Algorithms with fewer than five reference curves
    are forecast by the boosted trees alone."""
    Xs, ts, ws = [], [], []
    for a in size_shifts:
        if k + a < 8 or k + a + step(f) >= Y.shape[2]:
            continue
        X, t, now, mg, sg = chart_table(V, T, Y, ref, k + a, f, siblings, separate_charts, visible)
        r = ref[:, None] & np.isfinite(t) & np.isfinite(X[..., 0])
        if a == 0:
            Q, now0, mg0, sg0, t0 = X, now, mg, sg, t
        elif r.sum() < 20:
            continue
        Xs.append(X[r])
        ts.append(t[r])
        ws.append(np.full(r.sum(), 1.0 if a == 0 else shift_weight))
    q = new[:, None] & np.isfinite(Q[..., 0])
    d, l = np.where(q)
    out = np.full(q.shape, np.nan)
    if len(d) == 0:
        return (out, None) if detail else out
    p = (
        [boosted_trees(np.concatenate(Xs), np.concatenate(ts), np.concatenate(ws), Q[q], seed, jobs)]
        if "trees" in models
        else []
    )
    if "ridge" in models:
        v = ridge_regressions(Q, t0, ref, new)[q]
        p.append(np.where(np.isfinite(v), v, p[0]) if p else v)
    p = np.array(p)
    u = now0[q] + mg0[l] + sg0[l] * p.mean(0)
    out[q] = inverse_log_odds(u)
    return (out, dict(d=d, l=l, z=p, sg=sg0[l], mg=mg0[l], now=now0[q], X=Q[q])) if detail else out


LEVELS = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])


def weighted_quantiles(x, w, q):
    """Weighted quantiles with a correction for finite samples."""
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = np.cumsum(w)
    W = c[-1]
    new = w.max()
    out = []
    for v in q:
        if v >= 0.5:
            i = np.searchsorted(c, v * (W + new))
            out.append(x[min(i, len(x) - 1)])
        else:
            i = np.searchsorted(c, v * (W + new) - new)
            out.append(x[max(min(i, len(x) - 1), 0)])
    return np.array(out)


def scale_inputs(D):
    """Inputs of the scale of the prediction interval."""
    X = D["X"]
    return (
        np.c_[
            np.ones(len(X)),
            np.log(np.abs(D["z"][0] - D["z"][-1]) + 0.05),
            np.abs(X[:, 1]),
            np.abs(X[:, 0]),
            X[:, 0],
            X[:, 1],
        ]
        if len(D["z"]) > 1
        else np.c_[np.ones(len(X)), np.abs(X[:, 1]), np.abs(X[:, 0]), X[:, 0], X[:, 1]]
    )


def forecast_with_interval(V, T, Y, group, ref, new, k, f, inner=4, seed=0, **kw):
    """Forecast and quantiles. Each part of the reference groups is forecast from the other parts, and the scaled
    errors give the quantiles, with equal weight for groups."""
    P, D = forecast(V, T, Y, ref, new, k, f, detail=True, seed=seed, **kw)
    if D is None:
        return P, None, None
    U = np.unique(group[ref])
    r = np.random.default_rng(seed)
    g = dict(zip(r.permutation(U).tolist(), np.arange(len(U)) % inner))
    h = np.array([g.get(x, -1) for x in group])
    R, X, G = [], [], []
    for i in range(inner):
        q, E = forecast(V, T, Y, ref & (h != i), ref & (h == i), k, f, detail=True, seed=seed, **kw)
        if E is None:
            continue
        y = Y[E["d"], E["l"], k + step(f)]
        ok = np.isfinite(y)
        R.append(((log_odds(np.nan_to_num(y)) - E["now"] - E["mg"]) / E["sg"] - E["z"].mean(0))[ok])
        X.append(scale_inputs(E)[ok])
        G.append(group[E["d"]][ok])
    R, X, G = np.concatenate(R), np.concatenate(X), np.concatenate(G)
    u, n = np.unique(G, return_inverse=True)
    w = 1 / np.bincount(n)[n]
    m, s = X.mean(0), X.std(0)
    s[0], m[0] = 1, 0
    s = np.where(s > 1e-9, s, 1)
    A = (X - m) / s
    b = np.linalg.solve(
        A.T @ (A * w[:, None]) + np.diag([1e-6] + [2.0] * (A.shape[1] - 1)), A.T @ (w * np.log(np.abs(R) + 0.05))
    )
    width = lambda Q: np.exp(np.clip((Q - m) / s @ b, *np.quantile(A @ b, [0.01, 0.99])))
    c = weighted_quantiles(R / width(X), w, LEVELS)
    sd = width(scale_inputs(D))
    Z = np.full((*P.shape, len(LEVELS)), np.nan)
    Z[D["d"], D["l"]] = inverse_log_odds(
        (D["now"] + D["mg"])[:, None] + D["sg"][:, None] * (D["z"].mean(0)[:, None] + sd[:, None] * c)
    )
    Z[..., 3] = np.where(np.isfinite(P), P, np.nan)
    return P, np.sort(Z, -1), dict(res=R, width=width(X), group=G)
