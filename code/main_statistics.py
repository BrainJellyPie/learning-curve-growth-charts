"""Statistics of the main comparisons, calculated from the forecasts."""

import json, warnings, numpy as np, pandas as pd

warnings.filterwarnings("ignore")
from scipy.stats import wilcoxon
from collect_forecasts import *

OUT = DT.ROOT + "/results/"


def bootstrap_mean(x, group, B=4000, seed=0):
    """Mean over datasets with a 95% bootstrap interval over groups."""
    ok = np.isfinite(x)
    x, group = x[ok], group[ok]
    u, i = np.unique(group, return_inverse=True)
    s, n = np.bincount(i, x), np.bincount(i)
    r = np.random.default_rng(seed).integers(0, len(u), (B, len(u)))
    m = s[r].sum(1) / n[r].sum(1)
    return float(x.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975)), int(ok.sum())


def group_test(a, b, group):
    """Two-sided Wilcoxon signed-rank test on the means of the groups."""
    ok = np.isfinite(a) & np.isfinite(b)
    A, B = [pd.Series(x[ok]).groupby(group[ok]).mean().values for x in (a, b)]
    return int((B < A).sum()), int((B > A).sum()), float(wilcoxon(A, B).pvalue)


def holm(p):
    """Holm correction."""
    p = np.array(p)
    o = np.argsort(p)
    q = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    r = np.empty_like(q)
    r[o] = q
    return r


def labels_needed(path, now, target):
    """Number of doublings at which the predicted error reaches the target, with one doubling more than the largest
    factor when the predicted error stays above the target."""
    p = np.concatenate([now[:, None], path], 1)
    p = np.minimum.accumulate(p, 1)
    hit = p <= target[:, None] + 1e-12
    j = np.where(hit.any(1), hit.argmax(1), p.shape[1])
    out = np.full(len(p), p.shape[1] * 1.0)
    a = (j > 0) & (j < p.shape[1])
    i = np.where(a)[0]
    hi, lo_ = p[i, j[i] - 1], p[i, j[i]]
    out[i] = j[i] - 1 + (hi - target[i]) / np.maximum(hi - lo_, 1e-12)
    out[j == 0] = 0
    return out


if __name__ == "__main__":
    L = load()
    Y = evaluated_errors(L)
    te = ~L["development"]
    group = L["group"]
    P, Z = methods()
    S = {}
    full = FAMILY_CHART
    E = {n: error_per_dataset(p, Y, te) for n, p in P.items()}
    f8 = {n: np.nanmean(e[:, :, 2], 1) for n, e in E.items()}  # mean over the current sizes at eight times the labels
    common = np.isfinite(np.array(list(f8.values()))).all(0)
    S["mean_error"] = {n: bootstrap_mean(np.where(common, f8[n], np.nan), group[te]) for n in f8}
    S["by_size"] = {n: np.nanmean(e, 0).tolist() for n, e in E.items()}
    S["n_sets"] = np.isfinite(E[full]).sum(0).tolist()
    T = {n: group_test(f8[n], f8[full], group[te]) for n in f8 if n != full}
    q = holm([v[2] for v in T.values()])
    S["tests_8x"] = {n: [*v, float(h)] for (n, v), h in zip(T.items(), q)}
    # differences from the family chart, results with TabNet, median over the algorithms
    S["paired"] = {n: bootstrap_mean(np.where(common, f8[n] - f8[full], np.nan), group[te]) for n in f8 if n != full}
    Yn = future_errors(L)
    g8 = {n: np.nanmean(error_per_dataset(p, Yn, te)[:, :, 2], 1) for n, p in P.items()}
    S["mean_error_with_tabnet"] = {n: bootstrap_mean(np.where(common, g8[n], np.nan), group[te]) for n in g8}
    T = {n: group_test(g8[n], g8[full], group[te]) for n in g8 if n != full}
    q = holm([v[2] for v in T.values()])
    S["tests_with_tabnet"] = {n: [*v, float(h)] for (n, v), h in zip(T.items(), q)}
    h8 = {
        n: np.nanmean(np.nanmedian(np.where(np.isfinite(Y), 100 * np.abs(p - Y), np.nan)[te][..., 2], 1), 1)
        for n, p in P.items()
    }
    S["mean_error_median"] = {n: bootstrap_mean(np.where(common, h8[n], np.nan), group[te]) for n in h8}
    S["tests_median"] = {n: list(group_test(h8[n], h8[full], group[te])) for n in h8 if n != full}
    # algorithm with the lowest current validation error
    win = np.full((len(te), 6), -1)
    for i, k in enumerate(CURRENT):
        v = np.where(np.isfinite(Y[:, :, i, 2]), L["V"][:, :, k], np.inf)
        b = np.isfinite(v).sum(1) >= 15
        win[b, i] = v[b].argmin(1)

    def at_best(A):
        return np.array(
            [[A[d, win[d, i], i] if win[d, i] >= 0 else np.nan for i in range(6)] for d in range(len(te))]
        )[te]

    w8 = {n: np.nanmean(at_best(100 * np.abs(p - Y)[..., 2]), 1) for n, p in P.items()}
    S["lowest_current_error"] = {n: bootstrap_mean(v, group[te]) for n, v in w8.items()}
    S["lowest_current_error_tests"] = {
        n: list(group_test(v, w8[full], group[te])) for n, v in w8.items() if n != full
    }
    # mean decision error for the expansion of the training set
    TH = np.arange(0, 20.5, 0.5)
    now = np.stack([L["V"][:, :, k] for k in CURRENT], -1)
    gt = 100 * (now - Y[..., 2])
    Dl = {}
    for n in list(P) + ["never", "always"]:
        gp = (
            -np.inf * np.ones_like(gt)
            if n == "never"
            else np.inf * np.ones_like(gt) if n == "always" else 100 * (now - P[n][..., 2])
        )
        Dl[n] = np.stack(
            [
                np.nanmean(
                    np.nanmean(
                        np.where(np.isfinite(gt), np.where((gp > t) != (gt > t), np.abs(gt - t), 0.0), np.nan)[te], 1
                    ),
                    1,
                )
                for t in TH
            ],
            1,
        )
    S["decision"] = {
        n: dict(mean=bootstrap_mean(v.mean(1), group[te]), by_threshold=np.nanmean(v, 0).tolist())
        for n, v in Dl.items()
    }
    S["decision_thresholds"] = TH.tolist()
    S["decision_tests"] = {
        n: list(group_test(v.mean(1), Dl[full].mean(1), group[te])) for n, v in Dl.items() if n != full
    }
    grid = {n: np.nanmean(e.reshape(len(e), -1), 1) for n, e in E.items()}
    S["grid_mean"] = {n: bootstrap_mean(g, group[te]) for n, g in grid.items()}
    T = {n: group_test(g, grid[full], group[te]) for n, g in grid.items() if n != full}
    q = holm([v[2] for v in T.values()])
    S["tests_grid"] = {n: [*v, float(h)] for (n, v), h in zip(T.items(), q)}
    S["by_algorithm"] = {
        n: [float(np.nanmean(100 * np.abs(p - Y)[te][:, l, :, 2])) for l in range(28)] for n, p in P.items()
    }
    # prediction intervals
    lev = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
    B = {}
    for n, z in Z.items():
        ok = np.isfinite(Y) & np.isfinite(z[..., 0])
        ok[~te] = False
        d = np.where(ok)[0]
        y, zz = Y[ok], z[ok].astype(float)
        w = 1 / np.bincount(d, minlength=265)[d]
        av = lambda v: float((v * w).sum() / w.sum())
        pin = 100 * np.mean(
            [np.where(y >= zz[:, i], v * (y - zz[:, i]), (1 - v) * (zz[:, i] - y)) for i, v in enumerate(lev)], 0
        )
        B[n] = dict(
            coverage={
                "50": av((y >= zz[:, 2]) & (y <= zz[:, 4])),
                "80": av((y >= zz[:, 1]) & (y <= zz[:, 5])),
                "90": av((y >= zz[:, 0]) & (y <= zz[:, 6])),
            },
            below=[av(y <= zz[:, i]) for i in range(7)],
            quantile_loss=av(pin),
            width90=av(100 * (zz[:, 6] - zz[:, 0])),
        )
        c = np.full((6, 5), np.nan)
        for i in range(6):
            for j in range(5):
                k = ok[:, :, i, j]
                x = np.where(k, (Y[:, :, i, j] >= z[:, :, i, j, 0]) & (Y[:, :, i, j] <= z[:, :, i, j, 6]), np.nan)
                c[i, j] = np.nanmean(np.nanmean(x, 1))
        B[n]["coverage90_grid"] = c.tolist()
        bl = []
        for l in range(28):
            k = ok[:, l]
            bl.append(
                float(((Y[:, l] >= z[:, l, ..., 0]) & (Y[:, l] <= z[:, l, ..., 6]))[k].mean()) if k.any() else None
            )
        B[n]["coverage90_algorithm"] = bl
    S["intervals"] = B
    pq = {}
    for n, z in Z.items():
        ok = np.isfinite(Y) & np.isfinite(z[..., 0])
        q_ = np.where(
            ok,
            100
            * np.mean(
                [np.where(Y >= z[..., i], v * (Y - z[..., i]), (1 - v) * (z[..., i] - Y)) for i, v in enumerate(lev)],
                0,
            ),
            np.nan,
        )[te]
        pq[n] = np.nanmean(q_.reshape(len(q_), -1), 1)
    S["quantile_loss"] = {n: bootstrap_mean(v, group[te]) for n, v in pq.items()}
    pn = {
        n: np.nanmean(
            np.nanmean(
                np.where(
                    np.isfinite(Yn) & np.isfinite(z[..., 0]),
                    100
                    * np.mean(
                        [
                            np.where(Y >= z[..., i], v * (Y - z[..., i]), (1 - v) * (z[..., i] - Y))
                            for i, v in enumerate(lev)
                        ],
                        0,
                    ),
                    np.nan,
                )[te],
                1,
            ).reshape(int(te.sum()), -1),
            1,
        )
        for n, z in Z.items()
    }
    S["quantile_loss_all"] = {n: bootstrap_mean(v, group[te]) for n, v in pn.items()}
    S["quantile_loss_all_tests"] = {n: list(group_test(v, pn[full], group[te])) for n, v in pn.items() if n != full}
    S["quantile_loss_tests"] = {n: group_test(v, pq[full], group[te]) for n, v in pq.items() if n != full}
    # forecast error by width of the interval
    z = Z[full]
    ok = np.isfinite(Y) & np.isfinite(z[..., 0])
    ok[~te] = False
    wd, er = 100 * (z[..., 6] - z[..., 0])[ok], 100 * np.abs(P[full] - Y)[ok]
    o = np.argsort(wd)
    S["width_error"] = [
        [float(wd[i].mean()), float(er[i].mean()), float(np.quantile(er[i], 0.9))] for i in np.array_split(o, 10)
    ]
    # number of labels for a target error
    D = {n: {g: [] for g in range(1, 5)} for n in P}
    for i, k in enumerate(CURRENT):
        now = L["Y"][:, :, k]
        for g in range(1, 5):
            tg = Y[:, :, i, g - 1]
            ok = np.isfinite(Y[:, :, i, :]).all(-1) & (now - tg >= 0.01) & te[:, None]
            d, l = np.where(ok)
            for n in D:
                h = labels_needed(P[n][d, l, i].astype(float), L["V"][d, l, k], tg[d, l])
                D[n][g].append(pd.DataFrame(dict(dataset=d, h=h, g=g, k=k, l=l)))
    N = {n: pd.concat([pd.concat(v) for v in x.values()]) for n, x in D.items()}
    S["number_of_labels"] = {}
    for n, x in N.items():
        x["ae"] = (x.h - x.g).abs()
        m = x.groupby("dataset").ae.mean()
        s = pd.Series(np.nan, index=np.where(te)[0])
        s[m.index] = m
        f2 = x.assign(w=(x.ae <= 1) * 1.0).groupby("dataset").w.mean()
        sf = pd.Series(np.nan, index=np.where(te)[0])
        sf[f2.index] = f2
        S["number_of_labels"][n] = dict(
            log2=bootstrap_mean(s.values, group[te]),
            within2=bootstrap_mean(sf.values, group[te]),
            med={g: x[x.g == g].h.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).tolist() for g in range(1, 5)},
            never=float((x.h >= 6).mean()),
        )
        N[n] = s.values
    S["number_of_labels_tests"] = {n: group_test(v, N[full], group[te]) for n, v in N.items() if n != full}
    # choice of the best algorithm
    G = {}
    for n in [m for m in P]:
        r = []
        for i in range(6):
            y, p = Y[:, :, i, 2], P[n][:, :, i, 2]
            ok = np.isfinite(y) & np.isfinite(p) & te[:, None]
            e = ok.sum(1) >= 15
            pp = np.where(ok, p, np.inf)
            c = pp.argmin(1)
            v = 100 * (y[np.arange(265), c] - np.where(ok, y, np.inf).min(1))
            r.append(np.where(e, v, np.nan))
        G[n] = np.nanmean(np.array(r), 0)[te]
    S["excess_error"] = {n: bootstrap_mean(v, group[te]) for n, v in G.items()}
    S["excess_error_tests"] = {n: group_test(v, G[full], group[te]) for n, v in G.items() if n != full}
    json.dump(S, open(OUT + "main_statistics.json", "w"), indent=1)
