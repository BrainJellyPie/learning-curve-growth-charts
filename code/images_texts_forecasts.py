"""Forecasts of the light version and of the comparison methods for the image and text sets, and for the detection of
corrupted data."""

import warnings, numpy as np, pandas as pd

warnings.filterwarnings("ignore")
from forecasting_task import *
import growth_chart as CH, parametric_laws as BL, parametric_laws_lm as LM, light_version_analyses as RX
from images_texts_features import OUT as EM
from images_texts_curves import SETS, DETECTION, SPL

OUT = DT.ROOT + "/results/"


def fill(a):
    """Linear interpolation between the measured sizes."""
    x = np.arange(a.shape[-2])
    b = a.copy()
    for i in np.ndindex(a.shape[:-2]):
        for c in range(a.shape[-1]):
            v = a[i][:, c]
            ok = np.isfinite(v)
            b[i][:41, c] = np.interp(x[:41], x[ok], v[ok]) if ok.sum() > 5 else np.nan
    return b


def load_images_texts():
    """Learning curves of the image and text sets."""
    C = np.array([np.load(f"{EM}/curves_{s}.npz")["C"] for s in SETS]).astype(float)
    C[:, 0, :, 49:] = np.nan
    F = np.array([np.load(f"{EM}/curves_{s}.npz")["F"] for s in SETS]).astype(float)
    return C, F  # C [set, algorithm, split, size, part]; F [set, algorithm, split, corruption, size, part]


def join(L, new):
    """Reference data (LCDB 1.1) and the image and text sets in one array, with the algorithms that both contain."""
    have = np.isfinite(new[:, :, :41]).any((0, 2, 3))
    V, T, Y = [np.where(have[None, :, None], a, np.nan) for a in (L["V"], L["T"], L["Y"])]
    q = np.full((len(new), 28, 137, 3), np.nan)
    q[:, :, :73] = new
    return (
        np.concatenate([V, q[..., 1]]),
        np.concatenate([T, q[..., 0]]),
        np.concatenate([Y, q[..., 2]]),
        np.r_[np.ones(265, bool), np.zeros(len(new), bool)],
        np.r_[np.zeros(265, bool), np.ones(len(new), bool)],
    )


def images_texts(L, C):
    """Forecasts from 128, 256 and 512 labels."""
    m = fill(np.nanmean(C, 2))
    V, T, Y, ref, new = join(L, m)
    group = np.r_[L["group"], 1000 + np.arange(len(m))]
    rows = []
    n = DT.SIZES.astype(float)
    tk = [(k, f) for k in (24, 32, 40) for f in (1, 2, 3, 4) if k + 8 * f in (40, 48, 56, 64, 72)]
    for k, f in tk:
        P = {}
        P["Light version"], Z, _ = CH.forecast_with_interval(V, T, Y, group, ref, new, k, f)
        P["Light version without siblings"] = CH.forecast(V, T, Y, ref, new, k, f, siblings=False)
        P["Boosted trees, pooled"] = RX.pooled(V, T, Y, ref, new, k, f)
        P["Median gain"], P["Ridge"], P["Nearest curves"] = RX.simple(V, T, Y, ref, new, k, f)
        s = np.isfinite(V[:, :, : k + 1]).all(2) & new[:, None]
        q = np.full(s.shape, np.nan)
        q[s] = V[s][:, k]
        P["Last value"] = q
        for x in ("POW3", "POW4", "ILOG2"):
            q = np.full(s.shape, np.nan)
            q[s] = 1 - np.clip(BL.fit_predict(x, n[: k + 1], 1 - V[s][:, : k + 1], n[[k + 8 * f]])[:, 0], 0, 1)
            P[x] = q
        q = np.full(s.shape, np.nan)
        q[s] = [
            1 - LM.one((n[: k + 1], 1 - v, n[[k + 8 * f]]))[list(LM.M).index("MMF4"), 0] for v in V[s][:, : k + 1]
        ]
        P["MMF4"] = q
        y = Y[:, :, k + 8 * f]
        for d in range(len(m)):
            for l in range(28):
                a = 265 + d
                if np.isfinite(y[a, l]) and s[a, l]:
                    rows.append(
                        dict(
                            set=SETS[d],
                            l=l,
                            k=k,
                            f=f,
                            y=y[a, l],
                            q05=Z[a, l, 0],
                            q10=Z[a, l, 1],
                            q90=Z[a, l, 5],
                            q95=Z[a, l, 6],
                            **{x: p[a, l] for x, p in P.items()},
                        )
                    )
        print(k, f, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT + "images_texts_light.csv", index=False)
    np.savez_compressed(OUT + "images_texts_curves.npz", m=m, sets=SETS)
    return d


def corrupted_data(L, C, F):
    """Forecasts from 256 clean examples for streams with up to 512 examples, and standardized differences of the
    observed errors."""
    detection = [L["algorithms"].index(x) for x in DETECTION]
    S = [(d, r) for d in range(len(SETS)) for r in range(SPL)]
    new = fill(np.array([C[d, :, r] for d, r in S]))
    mask = np.zeros(28, bool)
    mask[detection] = True
    new[:, ~mask] = np.nan
    V, T, Y, ref, nw = join(L, new)
    group = np.r_[L["group"], 1000 + np.array([d for d, r in S])]
    k = 32
    rows = []
    n = DT.SIZES.astype(float)
    Yv = V.copy()
    for j in (2, 4, 6, 8):
        f = j / 8
        P, Z, _ = CH.forecast_with_interval(V, T, Yv, group, ref, nw, k, f)
        Q, Z1, _ = CH.forecast_with_interval(V, T, Yv, group, ref, nw, k, f, siblings=False)
        lo = CH.log_odds
        pw = np.full(P.shape, np.nan)
        s = np.isfinite(V[:, :, : k + 1]).all(2) & nw[:, None]
        pw[s] = 1 - np.clip(BL.fit_predict("POW3", n[: k + 1], 1 - V[s][:, : k + 1], n[[k + j]])[:, 0], 0, 1)
        for i, (d, r) in enumerate(S):
            a = 265 + i
            for c in range(4):  # 0 clean, 1 wrong labels, 2 copied examples, 3 examples from another dataset
                for l in detection:
                    o = C[d, l, r, k + j, 1] if c == 0 else F[d, l, r, c - 1, k + j, 1]
                    if not np.isfinite(o) or not np.isfinite(P[a, l]):
                        continue
                    z = lambda p, q: (lo(o) - lo(p)) / max((lo(q[6]) - lo(q[0])) / 3.29, 0.02)
                    rows.append(
                        dict(
                            set=SETS[d],
                            split=r,
                            corruption=c,
                            j=j,
                            l=l,
                            observed_error=o,
                            z_light_version=z(P[a, l], Z[a, l]),
                            z_light_version_without_siblings=z(Q[a, l], Z1[a, l]),
                            change=lo(o) - lo(V[a, l, k]),
                            law=lo(o) - lo(pw[a, l]),
                        )
                    )
        print("corrupted data", j, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT + "corrupted_data_light.csv", index=False)
    return d


if __name__ == "__main__":
    L = load()
    C, F = load_images_texts()
    print(C.shape, np.isfinite(C[..., 1]).any((0, 2, 3)).sum(), "algorithms")
    d = images_texts(L, C)
    M = [c for c in d.columns if c not in ("set", "l", "k", "f", "y", "q05", "q10", "q90", "q95")]
    e = d.assign(**{m: 100 * (d[m] - d.y).abs() for m in M})
    print(e.groupby("f")[M].mean().round(2).T.to_string())
    print(e.groupby("set")[M].mean().round(2).to_string())
    print(
        "coverage90",
        ((d.y >= d.q05) & (d.y <= d.q95)).groupby(d.f).mean().round(3).to_dict(),
        ((d.y >= d.q05) & (d.y <= d.q95)).groupby(d.set).mean().round(3).to_dict(),
    )
    a = corrupted_data(L, C, F)
    from sklearn.metrics import roc_auc_score

    for j in (2, 4, 6, 8):
        g = (
            a[a.j == j]
            .groupby(["set", "split", "corruption"])[
                ["z_light_version", "z_light_version_without_siblings", "change", "law"]
            ]
            .mean()
            .reset_index()
        )
        print(
            j,
            {
                c: {
                    s: round(
                        roc_auc_score((g[g.corruption.isin([0, c])].corruption > 0), g[g.corruption.isin([0, c])][s]),
                        3,
                    )
                    for s in ("z_light_version", "z_light_version_without_siblings", "change", "law")
                }
                for c in (1, 2, 3)
            },
        )
