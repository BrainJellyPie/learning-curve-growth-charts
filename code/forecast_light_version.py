"""Forecasts of the light version and of its variants on LCDB 1.1.
Usage: forecast_light_version.py <variant>"""

import sys, numpy as np
from forecasting_task import *
import growth_chart as CH

VAR = {
    "complete": dict(),
    "without_siblings": dict(siblings=False),
    "pooled_scores": dict(separate_charts=False),
    "pooled_scores_without_siblings": dict(separate_charts=False, siblings=False),
    "current_size_only": dict(size_shifts=(0,)),
    "trees_only": dict(models=("trees",)),
    "ridge_only": dict(models=("ridge",)),
}


def main(v, interval):
    L = load()
    P = np.full((265, 28, len(CURRENT), len(FACTORS)), np.nan, np.float32)
    Z = np.full((*P.shape, 7), np.nan, np.float32)
    fo = L["fold"]
    for i, k in enumerate(CURRENT):
        for j, f in enumerate(FACTORS):
            for q in range(NF):
                new = fo == q
                if interval:
                    p, z, _ = CH.forecast_with_interval(L["V"], L["T"], L["Y"], L["group"], ~new, new, k, f, **VAR[v])
                else:
                    p, z = CH.forecast(L["V"], L["T"], L["Y"], ~new, new, k, f, **VAR[v]), None
                P[new, :, i, j] = p[new]
                if z is not None:
                    Z[new, :, i, j] = z[new]
            print(v, k, f, flush=True)
        np.savez_compressed(DT.ROOT + f"/results/forecasts_light_{v}.npz", P=P, Z=Z)
    Y = future_errors(L)
    for nm, s in (("development", L["development"]), ("test", ~L["development"])):
        e = 100 * np.abs(P - Y)[s]
        print(nm, [round(float(np.nanmean(np.nanmean(e[:, :, i, 2], 1))), 2) for i in range(6)])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[1] in ("complete", "without_siblings"))
