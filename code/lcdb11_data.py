"""Learning curves of the public databases LCDB 1.1 and LCDB 1.0.

LCDB 1.1 (Yan, Mohr and Viering, 2025): error rates of 28 algorithms on 265 classification datasets at the sizes ceil(16 * 2^(k/8)), as means over 25 random
splits, for the training, validation and test data.
LCDB 1.0 (Mohr et al., 2023): accuracy, F1 score, AUC and log-loss of 20 algorithms."""

import os, json, re, numpy as np, pandas as pd

ROOT = os.path.relpath(os.path.join(os.path.dirname(__file__), ".."))
D = ROOT + "/data"
SRC11 = os.environ.get("LCDB11", ROOT + "/external/LCDB-1.1")
SRC10 = os.environ.get("LCDB10", ROOT + "/external/lcdb")
for folder in (D, ROOT + "/results/analyses"):
    os.makedirs(folder, exist_ok=True)
SIZES = np.ceil(16 * 2 ** (np.arange(137) / 8)).astype(int)  # training sizes


def lcdb11():
    """ids (265), algorithms (28), E [dataset, algorithm, size, part] with the parts training, validation and test, SE
    (standard error), group (265)."""
    p = D + "/lcdb11.npz"
    if not os.path.exists(p):
        meta = json.load(open(SRC11 + "/docs/data/meta.json"))
        ids = meta["dataset_ids"]
        A = np.full((len(ids), 28, 2, 137, 3), np.nan)
        assert meta["anchors"] == SIZES.tolist()
        for i, d in enumerate(ids):
            for l, S in enumerate(json.load(open(f"{SRC11}/docs/data/er/{d}.json"))):
                for s, V in enumerate(S or []):
                    for k, t in enumerate(V or []):
                        if t is not None:
                            A[i, l, s, k] = [np.nan if x is None else x for x in t]
        np.savez_compressed(
            p, ids=ids, algorithms=meta["learners"], E=A[:, :, 0].astype(np.float32), SE=A[:, :, 1].astype(np.float32)
        )
    z = np.load(p, allow_pickle=False)
    s = pd.read_csv(SRC11 + "/metadata/datasets_FULL_summary.csv")
    s = s.set_index("OpenML_ID").loc[z["ids"]]
    return dict(
        ids=z["ids"],
        algorithms=[str(x) for x in z["algorithms"]],
        E=z["E"].astype(float),
        SE=z["SE"].astype(float),
        info=s,
        group=dataset_groups(s),
    )


def dataset_groups(s):
    """Groups of related datasets, which have the same base name or the same numbers of rows and features."""
    stem = [
        re.sub(
            r"(_seed_\d+.*|[-_ ]?(v|ver|version)?\.?\d+$|\(\d+\)|[-_](small|big|full|reduced|clean|binary|bin)$)",
            "",
            str(n).lower(),
        ).strip("-_ ")
        for n in s["Name"]
    ]
    stem = [
        "mfeat" if t.startswith("mfeat") else "ova" if t.startswith("ova_") else t for t in stem
    ]  # sets with several versions of the same examples
    lab = np.arange(len(s))

    def root(i):
        while lab[i] != i:
            i = lab[i]
        return i

    for key in (stem, list(zip(s["#Features"], s["#Samples"]))):
        first = {}
        for i, k in enumerate(key):
            if k in first:
                a, b = root(first[k]), root(i)
                lab[max(a, b)] = min(a, b)
            else:
                first[k] = i
    return np.array([root(i) for i in range(len(s))])


def split(L, share=0.4, seed=0):
    """Development data, selected at random by group."""
    U = np.unique(L["group"])
    r = np.random.default_rng(seed)
    dev = set(r.permutation(U)[: round(share * len(U))].tolist())
    return np.array([f in dev for f in L["group"]])


def folds(group, k=10, seed=0):
    """Folds of groups."""
    U = np.unique(group)
    r = np.random.default_rng(seed)
    f = dict(zip(r.permutation(U).tolist(), np.arange(len(U)) % k))
    return np.array([f[x] for x in group])


if __name__ == "__main__":
    os.makedirs(D, exist_ok=True)
    L = lcdb11()
    print(L["E"].shape, len(set(L["group"])), "groups")
