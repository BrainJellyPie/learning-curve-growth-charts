"""Further analyses of the family chart and the single-curve model, with the same selections of reference data as light_version_analyses.py.
Usage: family_chart_analyses.py <reference_groups|components|performance_measures|images_texts|corrupted_data> [arguments]
"""

import sys, os, warnings, numpy as np, pandas as pd

warnings.filterwarnings("ignore")
from forecasting_task import *
import growth_chart as CH, forecast_family_chart as RT
from light_version_analyses import error, THREE_SIZES, OUT

NAME = {
    "family_chart": "Family chart",
    "single_curve": "Single-curve model",
    "without_siblings": "Family chart without siblings",
    "pooled_scores": "Family chart with pooled scores",
}


def select_groups(L, m, selection, k, f, q):
    """Selection of m reference groups."""
    group, fo = L["group"], L["fold"]
    U = np.unique(group[fo != q])
    big = [u for u in U if np.isfinite(L["Y"][group == u][:, :, k + 8 * f]).any()]
    return np.isin(group, np.random.default_rng(1000 * selection + q).permutation(big)[:m])


def small_reference_data(L, v, ms, selections, name, tag=""):
    """Forecast error with a selection of m reference groups."""
    p = f"{OUT}/analyses/{name}_{v}{tag}.csv"
    rows = []
    tb = L["algorithms"].index("TabNet")
    te = ~L["development"]
    for m in ms:
        for selection in selections:
            for k, f in THREE_SIZES:
                P = np.full(L["V"].shape[:2], np.nan)
                for q in range(NF):
                    new = (L["fold"] == q) & te
                    P[new] = RT.forecast(L, v, select_groups(L, m, selection, k, f, q), new, k, f)[new][..., 3]
                e = error(P, L["Y"], k, f, te)
                P[:, tb] = np.nan
                e2 = error(P, L["Y"], k, f, te)
                rows += [
                    dict(
                        m=m,
                        selection=selection,
                        k=k,
                        f=f,
                        method=NAME[v],
                        dataset=int(d),
                        error=a,
                        error_without_tabnet=b,
                    )
                    for d, a, b in zip(L["ids"][te], e, e2)
                    if np.isfinite(a)
                ]
            x = pd.DataFrame(rows)
            x.to_csv(p, index=False)
            print(
                v,
                m,
                selection,
                x[x.m == m][["error", "error_without_tabnet"]].mean().round(3).to_dict(),
                flush=True,
            )


def performance_measures(v, metric):
    """Four performance measures in LCDB 1.0. For accuracy, observed curves averaged over 1, 2 or 5 random splits are
    also forecast."""
    import lcdb10_data as D10

    R = D10.table(metric)
    n = len(R["ids"])
    B = [(25, 0, R)] + (
        [(r, s, D10.table("accuracy", r, s)) for r in (1, 2, 5) for s in (0, 1)] if metric == "accuracy" else []
    )
    b = len(B)
    L = dict(
        V=np.concatenate([x["V"] for _, _, x in B]),
        T=np.concatenate([x["T"] for _, _, x in B]),
        Y=np.concatenate([R["Y"]] * b),
    )
    fo = np.tile(DT.folds(R["group"], NF), b)
    first = np.arange(n * b) < n
    rows = []
    for k, f in THREE_SIZES:
        P = np.full(L["Y"].shape[:2], np.nan)
        for q in range(NF):
            P[fo == q] = RT.forecast(L, v, (fo != q) & first, fo == q, k, f)[fo == q][..., 3]
        for i, (r, s, _) in enumerate(B):
            e = error(P[i * n : (i + 1) * n], R["Y"], k, f, slice(None))
            rows += [
                dict(metric=metric, r=r, seed=s, k=k, f=f, method=NAME[v], dataset=int(d), error=a)
                for d, a in zip(R["ids"], e)
                if np.isfinite(a)
            ]
        print(
            v,
            metric,
            k,
            pd.DataFrame(rows).groupby("r").error.mean().round(3).to_dict(),
            flush=True,
        )
    pd.DataFrame(rows).to_csv(f"{OUT}/analyses/performance_measures_{metric}_{v}.csv", index=False)


def images_texts(L0):
    """Forecasts for the image and text sets."""
    import images_texts_forecasts as FE

    C, F = FE.load_images_texts()
    m = FE.fill(np.nanmean(C, 2))
    V, T, Y, ref, new = FE.join(L0, m)
    L = dict(V=V, T=T, Y=Y)
    rows = []
    for k, f in [(k, f) for k in (24, 32, 40) for f in (1, 2, 3, 4) if k + 8 * f in (40, 48, 56, 64, 72)]:
        Z = {v: RT.forecast(L, v, ref, new, k, f)[265:] for v in ("family_chart", "single_curve")}
        y = Y[265:, :, k + 8 * f]
        for d, l in zip(*np.where(np.isfinite(y) & np.isfinite(Z["family_chart"][..., 3]))):
            rows.append(
                dict(
                    set=FE.SETS[d],
                    l=l,
                    k=k,
                    f=f,
                    y=y[d, l],
                    family_chart=Z["family_chart"][d, l, 3],
                    single_curve=Z["single_curve"][d, l, 3],
                    **{
                        f"q{int(100 * c):02d}": x
                        for c, x in zip((0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95), Z["family_chart"][d, l])
                    },
                )
            )
        x = pd.DataFrame(rows)
        print(
            k,
            f,
            (100 * (x.family_chart - x.y).abs()).mean().round(3),
            (100 * (x.single_curve - x.y).abs()).mean().round(3),
            flush=True,
        )
        x.to_csv(OUT + "/images_texts_family_chart.csv", index=False)


def corrupted_data(L0):
    """Standardized difference between observed and forecast error in the data streams."""
    import images_texts_forecasts as FE

    C, F = FE.load_images_texts()
    detection = [L0["algorithms"].index(x) for x in FE.DETECTION]
    S = [(d, r) for d in range(len(FE.SETS)) for r in range(FE.SPL)]
    nw = FE.fill(np.array([C[d, :, r] for d, r in S]))
    mask = np.zeros(28, bool)
    mask[detection] = True
    nw[:, ~mask] = np.nan
    V, T, Y, ref, new = FE.join(L0, nw)
    L = dict(V=V, T=T, Y=V)
    k = 32
    rows = []
    lo = CH.log_odds
    for j in (2, 4, 6, 8):
        Z = RT.forecast(L, "family_chart", ref, new, k, j / 8, only=detection)[265:]
        for i, (d, r) in enumerate(S):
            for c in range(4):
                for l in detection:
                    o = C[d, l, r, k + j, 1] if c == 0 else F[d, l, r, c - 1, k + j, 1]
                    if np.isfinite(o) and np.isfinite(Z[i, l, 3]):
                        rows.append(
                            dict(
                                set=FE.SETS[d],
                                split=r,
                                corruption=c,
                                j=j,
                                l=l,
                                z_family_chart=(lo(o) - lo(Z[i, l, 3]))
                                / max((lo(Z[i, l, 6]) - lo(Z[i, l, 0])) / 3.29, 0.02),
                            )
                        )
        print("corrupted data", j, flush=True)
    pd.DataFrame(rows).to_csv(OUT + "/corrupted_data_family_chart.csv", index=False)


if __name__ == "__main__":
    w, a = sys.argv[1], sys.argv[2:]
    L = load() if w != "performance_measures" else None
    os.makedirs(OUT + "/analyses", exist_ok=True)
    if w == "reference_groups":
        small_reference_data(
            L,
            a[0],
            [int(x) for x in a[1].split(",")],
            [int(x) for x in a[2].split(",")],
            "reference_groups",
            "" if a[2] == "0" else "_2",
        )
    if w == "components":
        small_reference_data(L, a[0], [10], range(int(a[1])), "components")
    if w == "performance_measures":
        performance_measures(a[0], a[1])
    if w == "images_texts":
        images_texts(L)
    if w == "corrupted_data":
        corrupted_data(L)
