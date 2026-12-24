"""Forecasts for the image and text sets from validation within the available labels and from a separate validation
set of 1,500 examples."""

import warnings, numpy as np, pandas as pd

warnings.filterwarnings("ignore")
from forecasting_task import *
import growth_chart as CH, forecast_family_chart as RT, images_texts_forecasts as FE, parametric_laws as BL
from within_labels_curves import KN, DR
from images_texts_features import OUT as EM

if __name__ == "__main__":
    L0 = load()
    C, _ = FE.load_images_texts()
    S = [(d, r) for d in range(12) for r in range(DR)]
    I = np.array([np.load(f"{EM}/within_labels_{s}.npz")["A"] for s in FE.SETS]).astype(float)
    later_errors = FE.fill(np.nanmean(C, 2))
    rows = []
    n = DT.SIZES.astype(float)
    nm = {"family_chart": "Family chart", "single_curve": "Single-curve model"}
    for i, kn in enumerate(KN):
        for how in ("separate", "within labels"):
            new = np.full((len(S), 28, 73, 3), np.nan)
            k = kn if how == "separate" else kn - 3
            for q, (d, r) in enumerate(S):
                a = (
                    C[d, :, r, :41]
                    if how == "separate"
                    else np.concatenate([I[d, :, r, i], np.full((28, 41, 1), np.nan)], -1)[:, :41]
                )
                for l in range(28):
                    for c in (0, 1):
                        v = a[l, :, c]
                        ok = np.isfinite(v)
                        if ok.sum() > 5:
                            new[q, l, : k + 1, c] = np.interp(np.arange(k + 1), np.where(ok)[0], v[ok])
                new[q, :, :, 2] = later_errors[d, :, :, 2]
            V, T, Y, ref, nw = FE.join(L0, new)
            L = dict(V=V, T=T, Y=Y)
            have = np.isfinite(new[:, :, : k + 1, 1]).all((0, 2))
            for j in (1, 2, 3, 4):
                if kn + 8 * j > 72:
                    continue
                f = (kn + 8 * j - k) / 8
                P = {
                    nm[v]: RT.forecast(L, v, ref, nw, k, f, only=np.where(have)[0])[265:, :, 3]
                    for v in ("family_chart", "single_curve")
                }
                P["Light version"] = CH.forecast(V, T, Y, ref, nw, k, f)[265:]
                s = np.isfinite(new[:, :, : k + 1, 1]).all(2)
                q_ = np.full(s.shape, np.nan)
                q_[s] = 1 - np.clip(
                    BL.fit_predict("POW3", n[: k + 1], 1 - new[s][:, : k + 1, 1], n[[kn + 8 * j]])[:, 0], 0, 1
                )
                P["POW3"] = q_
                q_ = np.full(s.shape, np.nan)
                q_[s] = new[s][:, k, 1]
                P["Last value"] = q_
                y = Y[265:, :, kn + 8 * j]
                for q, (d, r) in enumerate(S):
                    for l in np.where(have & np.isfinite(y[q]))[0]:
                        rows.append(
                            dict(
                                set=FE.SETS[d],
                                selection=r,
                                validation=how,
                                kn=kn,
                                f=j,
                                l=int(l),
                                y=y[q, l],
                                **{m: p[q, l] for m, p in P.items()},
                            )
                        )
                x = pd.DataFrame(rows)
                x = x[(x.validation == how) & (x.kn == kn) & (x.f == j)]
                print(
                    how,
                    kn,
                    j,
                    {m: round(100 * (x[m] - x.y).abs().mean(), 2) for m in P},
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(DT.ROOT + "/results/within_labels.csv", index=False)
