"""Adjustment factors of the 50%, 80% and 90% prediction intervals. Each factor is the smallest value for which the
coverage on the development data reaches the stated share."""

import json, warnings, numpy as np

warnings.filterwarnings("ignore")
import growth_chart as CH
from collect_forecasts import *


def calibrated(Z, s):
    """Quantiles with adjusted distances from the median on the log-odds scale."""
    m = CH.log_odds(Z[..., 3:4].astype(float))
    q = m + (CH.log_odds(Z.astype(float)) - m) * np.array([s[2], s[1], s[0], 1, s[0], s[1], s[2]])
    return np.sort(CH.inverse_log_odds(q), -1)


if __name__ == "__main__":
    L = load()
    Y = future_errors(L)
    dv = L["development"]
    P, Z = load_forecasts()
    out = {}
    for n in (FAMILY_CHART, SINGLE_CURVE):
        z = Z[n]
        ok = (
            np.isfinite(Y)
            & (~FEW_CURVES[0] if n == FAMILY_CHART else True)
            & np.isfinite(z[..., 0])
            & (z[..., 6] - z[..., 0] > 1e-6)
        )
        ok[~dv] = False
        d = np.where(ok)[0]
        w = 1 / np.bincount(d, minlength=265)[d]
        y, q = CH.log_odds(Y[ok]), CH.log_odds(z[ok].astype(float))
        s = []
        for a, b, c in ((2, 4, 0.5), (1, 5, 0.8), (0, 6, 0.9)):
            r = np.where(
                y >= q[:, 3],
                (y - q[:, 3]) / np.maximum(q[:, b] - q[:, 3], 1e-9),
                (q[:, 3] - y) / np.maximum(q[:, 3] - q[:, a], 1e-9),
            )
            o = np.argsort(r)
            s.append(round(float(r[o][np.searchsorted(np.cumsum(w[o]) / w.sum(), c)]), 3))
        out[n] = s
    json.dump(out, open(R + "interval_calibration.json", "w"))
