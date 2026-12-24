"""Learning curves of 16 algorithms with the default settings of scikit-learn on the image and text sets.
C: training, validation and test errors for up to 8,192 examples (three random splits, one split at 8,192 examples).
F: errors in corrupted data streams with 256 clean examples and up to 256 added examples (wrong labels, copied examples, examples from another dataset).
"""

import sys, os, warnings, numpy as np

warnings.filterwarnings("ignore")
import lcdb11_data as DT
from images_texts_features import OUT, IMG, TXT

SETS = list(IMG) + list(TXT)
NV = 1500
K0 = np.array([0, 1, 2] + list(range(6, 11)) + list(range(14, 41)))
KT = np.array([48, 56, 64, 72])
SPL = 3


def algorithms(names=None):
    """The 16 algorithms."""
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier
    from sklearn.linear_model import (
        LogisticRegression,
        PassiveAggressiveClassifier,
        Perceptron,
        RidgeClassifier,
        SGDClassifier,
    )
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.naive_bayes import BernoulliNB, GaussianNB
    from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

    M = {
        "SVM_Linear": lambda: SVC(kernel="linear"),
        "SVM_RBF": lambda: SVC(),
        "Decision Tree": DecisionTreeClassifier,
        "ExtraTree": ExtraTreeClassifier,
        "LogisticRegression": LogisticRegression,
        "PassiveAggressive": PassiveAggressiveClassifier,
        "Perceptron": Perceptron,
        "RidgeClassifier": RidgeClassifier,
        "SGDClassifier": SGDClassifier,
        "LDA": LinearDiscriminantAnalysis,
        "BernoulliNB": BernoulliNB,
        "GaussianNB": GaussianNB,
        "KNN": KNeighborsClassifier,
        "NearestCentroid": NearestCentroid,
        "ens.ExtraTrees": ExtraTreesClassifier,
        "ens.RandomForest": RandomForestClassifier,
    }
    return M if names is None else {k: M[k] for k in names}


DETECTION = (
    "Decision Tree",
    "LogisticRegression",
    "RidgeClassifier",
    "SGDClassifier",
    "LDA",
    "GaussianNB",
    "KNN",
    "NearestCentroid",
    "SVM_RBF",
    "ens.ExtraTrees",
)


def fit_score(mk, X, y, parts):
    """Trains an algorithm and returns its errors."""
    if len(np.unique(y)) < 2:
        c = y[0]
        return [float((v != c).mean()) for _, v in parts], float((y != y[0]).mean())
    try:
        m = mk().fit(X, y)
        return [float((m.predict(a) != b).mean()) for a, b in parts], float((m.predict(X[:1500]) != y[:1500]).mean())
    except Exception:
        return [np.nan] * len(parts), np.nan


def one(s):
    """Learning curves of one set."""
    z = np.load(f"{OUT}/{s}.npz")
    X, y = z["X"], z["y"]
    other = np.load(f"{OUT}/{SETS[(SETS.index(s) + 1) % 6 + (0 if s in IMG else 6)]}.npz")
    XO, yO = other["X"], other["y"]
    ln = DT.lcdb11()["algorithms"]
    C = np.full((28, SPL, 73, 3), np.nan, np.float32)
    Fa = np.full((28, SPL, 3, 41, 2), np.nan, np.float32)
    M = algorithms()
    for r in range(SPL):
        g = np.random.default_rng(100 + r)
        i = g.permutation(len(X))
        va, te, tr = i[:NV], i[NV : 2 * NV], i[2 * NV :]
        parts = [(X[va], y[va]), (X[te], y[te])]
        for k in np.r_[K0, KT]:
            n = DT.SIZES[k]
            if n > len(tr) or (k == 72 and r > 0):
                continue
            for nm, mk in M.items():
                if nm == "SVM_Linear" and k > 48:
                    continue  # curve up to 1,024 examples
                e, a = fit_score(mk, X[tr[:n]], y[tr[:n]], parts)
                C[ln.index(nm), r, k] = [a, e[0], e[1]]
        b, m = tr[:256], tr[256:512]
        h = np.random.default_rng(900 + r)
        nc = y.max() + 1
        Xf, yf = [X[m]] * 3, [y[m].copy() for _ in range(3)]
        w = h.random(256) < 0.3
        yf[0] = np.where(w, (y[m] + h.integers(1, max(nc, 2), 256)) % nc, y[m])
        c = h.integers(0, 256, 256)
        Xf[1], yf[1] = X[b[c]], y[b[c]]
        w = h.random(256) < 0.5
        o = h.permutation(len(XO))[:256]
        Xf[2] = np.where(w[:, None], XO[o], X[m])
        yf[2] = np.where(w, yO[o] % nc, y[m])
        for f in range(3):
            A, B = np.concatenate([X[b], Xf[f]]), np.concatenate([y[b], yf[f]])
            for k in range(33, 41):
                for nm in DETECTION:
                    e, a = fit_score(M[nm], A[: DT.SIZES[k]], B[: DT.SIZES[k]], parts[:1])
                    Fa[ln.index(nm), r, f, k] = [a, e[0]]
        print(s, r, flush=True)
    np.savez_compressed(f"{OUT}/curves_{s}.npz", C=C, F=Fa)


if __name__ == "__main__":
    a, b = int(sys.argv[1]), int(sys.argv[2])
    for q, s in enumerate(SETS):
        if q % b != a or os.path.exists(f"{OUT}/curves_{s}.npz"):
            continue
        one(s)
