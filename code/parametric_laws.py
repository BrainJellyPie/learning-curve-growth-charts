"""Ten mathematical laws of learning curves, fitted by least squares to the observed curve. The fit combines a search over the nonlinear parameters with
linear least squares for the linear parameters."""

import warnings, numpy as np
from forecasting_task import *

warnings.filterwarnings("ignore", category=RuntimeWarning)

E = np.exp
c_ = np.geomspace(0.02, 3, 60)
d_ = np.r_[0, np.geomspace(1, 2000, 24)]


def shapes(name):
    """Basis functions g(n; q) of the laws a + b*g, with the constraints on a and b."""
    if name == "POW3":
        return [lambda n, c=c: n**-c for c in c_], "free"
    if name == "POW4":
        return [lambda n, c=c, d=d: (n + d) ** -c for c in np.geomspace(0.05, 3, 24) for d in d_], "free"
    if name == "LOG2":
        return [lambda n: np.log(n)], "free"
    if name == "ILOG2":
        return [lambda n: 1 / np.log(n)], "free"
    if name == "EXPD3":
        return [lambda n, c=c: E(-n / c) for c in np.geomspace(4, 20000, 60)], "free"
    if name == "MMF4":
        return [
            lambda n, b=b, d=d: 1 / (1 + (n / b) ** d)
            for b in np.geomspace(2, 50000, 28)
            for d in np.geomspace(0.1, 4, 20)
        ], "free"
    if name == "WBL4":
        return [
            lambda n, b=b, d=d: E(-((n / b) ** d))
            for b in np.geomspace(2, 50000, 28)
            for d in np.geomspace(0.1, 3, 20)
        ], "free"
    if name == "EXP4":
        return [
            lambda n, b=b, d=d: E(-((n / b) ** d))
            for b in np.geomspace(2, 50000, 28)
            for d in np.geomspace(0.1, 3, 20)
        ], "pos"
    if name == "LOGPOWER3":
        return [
            lambda n, b=b, d=d: 1 / (1 + (n / b) ** d)
            for b in np.geomspace(1e-3, 1e6, 60)
            for d in np.r_[-np.geomspace(0.02, 3, 20), np.geomspace(0.02, 3, 20)]
        ], "scale"


LAWS = ("POW3", "POW4", "LOG2", "ILOG2", "EXPD3", "MMF4", "WBL4", "EXP4", "VAP3", "LOGPOWER3")


def fit_predict(name, n, Y, nq):
    """Y: accuracy [curves, sizes]. Returns the predicted accuracy at the sizes nq."""
    if name == "VAP3":  # VAP3, exp(a + b/n + c log n)
        X = np.c_[np.ones(len(n)), 1 / n, np.log(n)]
        Xq = np.c_[np.ones(len(nq)), 1 / nq, np.log(nq)]
        P = np.log(np.clip(Y, 1e-3, 1)) @ np.linalg.pinv(X).T
        for _ in range(12):
            f = E(np.clip(P @ X.T, -8, 2))
            J = f[:, :, None] * X
            A = np.einsum("ija,ijb->iab", J, J) + 1e-9 * np.eye(3)
            g = np.einsum("ija,ij->ia", J, Y - f)
            P = P + np.clip(np.linalg.solve(A, g[..., None])[..., 0], -3, 3)
        return E(np.clip(P @ Xq.T, -8, 2))
    G, kind = shapes(name)
    B = np.array([g(n) for g in G])
    Bq = np.array([g(nq) for g in G])
    best = np.full(len(Y), np.inf)
    out = np.zeros((len(Y), len(nq)))
    my = Y.mean(1)
    for b, q in zip(B, Bq):
        if kind == "scale":
            s = (Y @ b) / (b @ b)
            r = ((Y - s[:, None] * b) ** 2).sum(1)
            p = s[:, None] * q
        else:
            b0 = b - b.mean()
            v = b0 @ b0
            if v < 1e-14:
                continue
            s = (Y @ b0) / v
            s = np.minimum(s, 0) if kind == "pos" else s
            r = ((Y - my[:, None] - s[:, None] * b0) ** 2).sum(1)
            p = my[:, None] + s[:, None] * (q - b.mean())
        w = r < best - 1e-15
        best[w] = r[w]
        out[w] = p[w]
    return out


def run(L):
    n = DT.SIZES.astype(float)
    P = {
        m: np.full((*L["V"].shape[:2], len(CURRENT), len(FACTORS)), np.nan, np.float32)
        for m in ("Last value",) + LAWS
    }
    for i, k in enumerate(CURRENT):
        s = complete_curves(L, k)
        A = 1 - L["V"][s][:, : k + 1]
        q = n[[k + 8 * f for f in FACTORS]]
        P["Last value"][s, i] = L["V"][s][:, k][:, None]
        for m in LAWS:
            P[m][s, i] = 1 - np.clip(fit_predict(m, n[: k + 1], A, q), 0, 1)
    return P


if __name__ == "__main__":
    L = load()
    P = run(L)
    np.savez_compressed(DT.ROOT + "/results/forecasts_laws.npz", **P)
    Y = future_errors(L)
    dv = L["development"]
    for m, p in P.items():
        e = 100 * np.abs(p - Y)[dv]
        print(m.ljust(12), [round(float(np.nanmean(np.nanmean(e[:, :, i, 2], 1))), 2) for i in range(6)])
