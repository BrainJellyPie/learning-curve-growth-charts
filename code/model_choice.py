"""Comparison of prediction models on the development data at eight times 128, 256 and 512 labels."""

import json, warnings, numpy as np

warnings.filterwarnings("ignore")
from collect_forecasts import *
from main_statistics import bootstrap_mean, group_test
import growth_chart as CH

if __name__ == "__main__":
    L = load()
    dv, fo = L["development"], L["fold"]
    group = L["group"][dv]
    O = {}
    X = {
        n: np.stack([np.load(R + f"analyses/forecast_development_{n}_{k}.npy") for k in (24, 32, 40)], -1)
        for n in ("family_chart", "single_curve")
    }
    X["light_version"] = np.full((265, 28, 3), np.nan)
    for i, k in enumerate((24, 32, 40)):
        for q in range(NF):
            new = (fo == q) & dv
            X["light_version"][new, :, i] = CH.forecast(L["V"], L["T"], L["Y"], (fo != q) & dv, new, k, 3)[new]
    lo = lambda p: CH.log_odds(p)
    X["family chart and light version"] = CH.inverse_log_odds(
        0.5 * lo(X["family_chart"]) + 0.5 * lo(X["light_version"])
    )
    for name, Y in (("27", future_errors(L)), ("26", evaluated_errors(L))):
        y = Y[:, :, 1:4, 2]
        ok = np.isfinite(y) & np.all([np.isfinite(x) for x in X.values()], 0)
        E = {n: np.nanmean(np.nanmean(np.where(ok, 100 * np.abs(x - y), np.nan)[dv], 1), 1) for n, x in X.items()}
        O[name] = dict(
            mean={n: [round(z, 6) for z in bootstrap_mean(e, group)[:3]] for n, e in E.items()},
            tests={n: list(group_test(e, E["family_chart"], group)) for n, e in E.items() if n != "family_chart"},
            sets=int(np.isfinite(E["family_chart"]).sum()),
        )
    json.dump(O, open(R + "model_choice.json", "w"), indent=1)
