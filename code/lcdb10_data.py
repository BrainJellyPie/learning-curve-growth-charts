"""LCDB 1.0 in the format of LCDB 1.1. Accuracy, F1 score and AUC are subtracted from one, and the log-loss L is converted to 1 - exp(-L).
The errors are interpolated from two to eight sizes for each doubling, linearly in the logarithm of the size."""

import os, numpy as np, pandas as pd, lcdb11_data as DT


def table(metric, repeats=None, seed=0):
    """Learning curves for one performance measure. `repeats` limits the observed curves to the mean over 1, 2 or 5
    random splits."""
    p = DT.D + f'/lcdb10_{metric}{"" if repeats is None else f"_r{repeats}_{seed}"}.npz'
    if not os.path.exists(p):
        a = pd.read_csv(
            f"{DT.SRC10}/database-{metric}.csv",
            usecols=[
                "openmlid",
                "learner",
                "size_train",
                "outer_seed",
                "inner_seed",
                "score_train",
                "score_valid",
                "score_test",
            ],
        )
        e = (lambda x: 1 - np.exp(-x.clip(0, 50))) if metric == "logloss" else (lambda x: 1 - x)
        for c in ("score_train", "score_valid", "score_test"):
            a[c] = e(a[c])
        full = a.groupby(["openmlid", "learner", "size_train"], as_index=False)[
            ["score_train", "score_valid", "score_test"]
        ].mean()
        obs = full
        if repeats is not None:  # random splits of the observed curves, the same for all algorithms of a dataset
            u = a[["openmlid", "outer_seed", "inner_seed"]].drop_duplicates()
            r = np.random.default_rng(seed)
            u["o"] = r.random(len(u))
            u = u.sort_values(["openmlid", "o"])
            u["c"] = u.groupby("openmlid").cumcount()
            obs = (
                a.merge(u[u.c < repeats][["openmlid", "outer_seed", "inner_seed"]])
                .groupby(["openmlid", "learner", "size_train"], as_index=False)[
                    ["score_train", "score_valid", "score_test"]
                ]
                .mean()
            )
        ids, ln = np.unique(full.openmlid), sorted(full.learner.unique())
        E = np.full((len(ids), len(ln), 137, 3), np.nan)
        i0, l0 = {d: i for i, d in enumerate(ids)}, {l: i for i, l in enumerate(ln)}
        near = lambda n: int(np.argmin(np.abs(np.log(DT.SIZES / n))))
        for src, cols in ((obs, (0, 1)), (full, (2,))):
            ks = src.size_train.map(near).values
            ok = np.abs(np.log(DT.SIZES[ks] / src.size_train.values)) < 0.03
            for c in cols:
                E[src.openmlid.map(i0).values[ok], src.learner.map(l0).values[ok], ks[ok], c] = src[
                    ["score_train", "score_valid", "score_test"][c]
                ].values[ok]
        for k in range(136):  # interpolation between the measured sizes
            if k % 4:
                a_, b_ = k - k % 4, k - k % 4 + 4
                E[:, :, k, :2] = E[:, :, a_, :2] + (k % 4) / 4 * (E[:, :, b_, :2] - E[:, :, a_, :2])
        np.savez_compressed(p, E=E.astype(np.float32), ids=ids, algorithms=ln)
    z = np.load(p)
    E = z["E"].astype(float)
    s = (
        pd.read_csv(DT.SRC10 + "/datasets.csv")
        .set_index("openmlid")
        .reindex(z["ids"])
    )
    s = pd.DataFrame(
        {
            "Name": s["Name"].fillna(pd.Series(z["ids"].astype(str), index=s.index)),
            "#Features": s["NumberOfFeatures"].fillna(-1),
            "#Samples": s["NumberOfInstances"].fillna(pd.Series(-np.arange(len(s)), index=s.index)),
        }
    )
    return dict(
        ids=z["ids"],
        algorithms=[str(x) for x in z["algorithms"]],
        T=E[..., 0],
        V=E[..., 1],
        Y=E[..., 2],
        group=DT.dataset_groups(s),
    )


if __name__ == "__main__":
    for m in ("accuracy", "f1", "auc", "logloss"):
        L = table(m)
        print(
            m,
            L["V"].shape,
            len(set(L["group"])),
            [
                int((np.isfinite(L["V"][:, :, : k + 1]).all(2) & np.isfinite(L["Y"][:, :, k + 24])).any(1).sum())
                for k in (24, 32, 40)
            ],
            flush=True,
        )
    for r in (1, 2, 5):
        table("accuracy", r)
        print(r, flush=True)
