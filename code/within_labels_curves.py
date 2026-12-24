"""Learning curves with validation within n available labels, for two random sets of n = 128, 256 and 512 labels from each image and text set. In each of five random
divisions, the algorithms are trained on a part of the n examples and validated on the remaining examples."""

import sys, os, warnings, numpy as np

warnings.filterwarnings("ignore")
import lcdb11_data as DT
from images_texts_features import OUT
from images_texts_curves import SETS, algorithms, fit_score, NV

DR, B, KN = 2, 5, (24, 32, 40)


def sizes(k):
    return (
        sorted(
            {j for i in range(1, 5) for j in range(k - 8 * i - 2, k - 8 * i + 3)} | set(range(k - 7, k + 1)) - {-1}
        )
        if k >= 0
        else []
    )


def one(s):
    z = np.load(f"{OUT}/{s}.npz")
    X, y = z["X"], z["y"]
    ln = DT.lcdb11()["algorithms"]
    M = algorithms()
    A = np.full((28, DR, 3, 41, B, 2), np.nan, np.float32)
    for r in range(DR):
        g = np.random.default_rng(100 + r)
        tr = g.permutation(len(X))[2 * NV :]  # the same training examples as in images_texts_curves.py
        for i, kn in enumerate(KN):
            n = int(DT.SIZES[kn])
            L_ = tr[:n]
            for k in [j for j in sizes(kn - 3) if j >= 0]:
                m = int(DT.SIZES[k])
                for b in range(B):
                    p = np.random.default_rng(10000 * r + 100 * i + b).permutation(n)
                    a, v = L_[p[:m]], L_[p[m:]]
                    for nm, mk in M.items():
                        e, tr_ = fit_score(mk, X[a], y[a], [(X[v], y[v])])
                        A[ln.index(nm), r, i, k, b] = [tr_, e[0]]
        print(s, r, flush=True)
    np.savez_compressed(f"{OUT}/within_labels_{s}.npz", A=np.nanmean(A, 4))


if __name__ == "__main__":
    a, b = int(sys.argv[1]), int(sys.argv[2])
    for q, s in enumerate(SETS):
        if q % b == a and not os.path.exists(f"{OUT}/within_labels_{s}.npz"):
            one(s)
