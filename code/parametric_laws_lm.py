"""The laws fitted by the Levenberg-Marquardt algorithm, used for MMF4, WBL4, EXP4 and LOGPOWER3, for which it is more
accurate on the development data than the search in parametric_laws.py.
Usage: parametric_laws_lm.py <processes> [four] [development]"""

import sys, warnings, numpy as np

warnings.filterwarnings("ignore")
from multiprocessing import Pool
from scipy.optimize import least_squares
from forecasting_task import *

E = np.exp
Ln = np.log
M = {
    "POW3": (3, lambda x, p: p[0] - p[1] * x ** (-p[2])),
    "POW4": (4, lambda x, p: p[0] - p[1] * (np.abs(p[3]) + x) ** (-p[2])),
    "EXPD3": (3, lambda x, p: p[2] - (p[2] - p[0]) * E(-np.abs(p[1]) * x / 100)),
    "MMF4": (4, lambda x, p: (p[0] * p[1] + p[2] * x ** p[3]) / (p[1] + x ** p[3])),
    "WBL4": (4, lambda x, p: p[2] - p[1] * E(-np.abs(p[0]) * x ** p[3])),
    "EXP4": (4, lambda x, p: p[2] - E(-np.abs(p[0]) * x ** p[3] + p[1])),
    "VAP3": (3, lambda x, p: E(p[0] + p[1] / x + p[2] * Ln(x))),
    "LOGPOWER3": (3, lambda x, p: p[0] / (1 + (x / E(p[1])) ** p[2])),
}
if "four" in sys.argv:
    M = {m: M[m] for m in ("MMF4", "WBL4", "EXP4", "LOGPOWER3")}


def one(a):
    x, y, xq = a
    out = []
    for m, (k, f) in M.items():
        r = np.random.default_rng(0)
        best = (np.inf, np.full(len(xq), y[-1]))
        for s in range(2):
            p0 = r.normal(size=k) * (0.5 if s else 0.1) + (np.r_[y[-1], np.zeros(k - 1)] if s == 0 else 0)
            try:
                q = least_squares(
                    lambda p: np.nan_to_num(f(x, p) - y, nan=1e3, posinf=1e3, neginf=-1e3),
                    p0,
                    method="lm",
                    max_nfev=150,
                )
                if q.cost < best[0]:
                    v = f(xq, q.x)
                    if np.isfinite(v).all():
                        best = (q.cost, v)
            except Exception:
                pass
        out.append(best[1])
    return np.clip(np.array(out), 0, 1)


if __name__ == "__main__":
    L = load()
    n = DT.SIZES.astype(float)
    P = {m: np.full((*L["V"].shape[:2], len(CURRENT), len(FACTORS)), np.nan, np.float32) for m in M}
    use = L["development"] if "development" in sys.argv else np.ones(len(L["development"]), bool)
    with Pool(int(sys.argv[1])) as pl:
        for i, k in enumerate(CURRENT):
            s = complete_curves(L, k) & use[:, None] & np.isfinite(L["Y"][:, :, k + 8])
            d, l = np.where(s)
            q = n[[k + 8 * f for f in FACTORS]]
            R = np.array(
                pl.map(one, [(n[: k + 1], 1 - L["V"][a, b, : k + 1], q) for a, b in zip(d, l)], chunksize=40)
            )
            for j, m in enumerate(M):
                P[m][d, l, i] = 1 - R[:, j]
            print(k, len(d), flush=True)
    np.savez_compressed(DT.ROOT + "/results/forecasts_laws_lm" + ("_development" if "development" in sys.argv else "") + ".npz", **P)
    Y = future_errors(L)
    dv = L["development"]
    for m, p in P.items():
        e = 100 * np.abs(p - Y)[dv]
        print(m.ljust(12), [round(float(np.nanmean(np.nanmean(e[:, :, i, 2], 1))), 2) for i in range(6)])
