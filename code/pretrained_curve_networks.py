"""LC-PFN (Adriaensen et al., 2023) and Chronos-2 (Ansari et al., 2025) with their published weights.
For LC-PFN, the training sizes are given in percent of the future size for factors of 2 and 4 and are equally spaced on the logarithmic scale for larger factors.
Chronos-2 receives the accuracies as a time series with eight steps for each doubling.
Usage: pretrained_curve_networks.py <lc_pfn|chronos2|scales>
The option scales compares the two scales of the training sizes for LC-PFN on development data."""

import sys, os, warnings, numpy as np, torch

warnings.filterwarnings("ignore")
from forecasting_task import *

Q = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])


def lcpfn(L, which, xmode="step", use=None, current=CURRENT):
    sys.path.insert(0, os.environ.get("LCPFN", DT.ROOT + "/external/lcpfn"))
    import lcpfn

    m = torch.load(
        lcpfn.model_dict[f"EMSIZE512_NLAYERS{which}_NBUCKETS1000"], map_location="cpu", weights_only=False
    ).eval()
    n = DT.SIZES.astype(float)

    class Enc(torch.nn.Module):  # calls the layers of the published model in order
        def __init__(s, e):
            super().__init__()
            s.layers, s.norm = e.layers, e.norm

        def forward(s, src, mask=None, **k):
            for a in s.layers:
                src = a(src, src_mask=mask)
            return src if s.norm is None else s.norm(src)

    m.transformer_encoder = Enc(m.transformer_encoder)
    for a in m.modules():
        if isinstance(a, torch.nn.GELU):
            a.approximate = "none"
    P = np.full((*L["V"].shape[:2], len(CURRENT), len(FACTORS)), np.nan, np.float32)
    Z = np.full((*P.shape, len(Q)), np.nan, np.float32)
    for i, k in enumerate(CURRENT):
        if k not in current:
            continue
        d, l = np.where(complete_curves(L, k) & (True if use is None else use[:, None]))
        A = 1 - L["V"][d, l, : k + 1]
        ks = np.array([k + 8 * f for f in FACTORS])
        for b in range(0, len(d), 256):
            y = torch.tensor(A[b : b + 256], dtype=torch.float32).T
            groups = (
                [(np.arange(len(ks)), np.r_[np.arange(1, k + 2), ks + 1])]
                if xmode == "step"
                else [
                    ([j], np.r_[n[: k + 1], n[q]] / n[q] * 100) for j, q in enumerate(ks) if xmode == "size" or j < 2
                ]
                + ([(np.arange(2, 5), np.r_[np.arange(1, k + 2), ks[2:] + 1])] if xmode == "best" else [])
            )
            for js, xs in groups:
                x = torch.tensor(xs, dtype=torch.float32)[:, None, None].expand(-1, y.shape[1], 1)
                with torch.no_grad():
                    g = m((x, y), single_eval_pos=k + 1)
                    g = g[-len(js) :]
                    for a, j in enumerate(js):
                        P[d[b : b + 256], l[b : b + 256], i, j] = 1 - np.clip(
                            m.criterion.mean(g[a : a + 1])[0].numpy(), 0, 1
                        )
                        for c, q in enumerate(Q):
                            Z[d[b : b + 256], l[b : b + 256], i, j, c] = 1 - np.clip(
                                np.asarray(m.criterion.icdf(g[a : a + 1], 1 - q)).reshape(-1), 0, 1
                            )
    return P, Z


def chronos(L, use=None, name="amazon/chronos-2"):
    from chronos import Chronos2Pipeline

    pipe = Chronos2Pipeline.from_pretrained(name)
    P = np.full((*L["V"].shape[:2], len(CURRENT), len(FACTORS)), np.nan, np.float32)
    Z = np.full((*P.shape, len(Q)), np.nan, np.float32)
    for i, k in enumerate(CURRENT):
        d, l = np.where(complete_curves(L, k) & (True if use is None else use[:, None]))
        A = torch.tensor(1 - L["V"][d, l, : k + 1], dtype=torch.float32)
        q, mu = pipe.predict_quantiles(
            [a for a in A], prediction_length=8 * max(FACTORS), quantile_levels=Q.tolist(), batch_size=256
        )
        q = np.stack([np.asarray(v).reshape(8 * max(FACTORS), len(Q)) for v in q])
        for j, f in enumerate(FACTORS):
            P[d, l, i, j] = 1 - np.clip(q[:, 8 * f - 1, 3], 0, 1)
            Z[d, l, i, j] = 1 - np.clip(q[:, 8 * f - 1, ::-1], 0, 1)
    return P, Z


if __name__ == "__main__":
    L = load()
    Y = future_errors(L)
    what = sys.argv[1]
    te = ~L["development"]
    if what == "scales":
        r = np.random.default_rng(0)
        use = L["development"] & (r.random(265) < 0.25)
        for x in ("step", "size"):
            p, z = lcpfn(L, 6, x, use, current=(32,))
            e = 100 * np.abs(p - Y)[use][:, :, 2]
            print(
                x,
                [round(float(np.nanmean(np.nanmean(e[:, :, j], 1))), 2) for j in range(5)],
                flush=True,
            )
    else:
        p, z = chronos(L, te) if what == "chronos2" else lcpfn(L, 12, "best", te)
        e = 100 * np.abs(p - Y)[te]
        np.savez_compressed(DT.ROOT + f"/results/forecasts_{what}.npz", P=p, Z=z)
