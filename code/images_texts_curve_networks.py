"""Forecasts of LC-PFN, Real-LC-PFN and CTX-LC-PFN for the image and text sets, with the weights from the reference
data of one fold."""

import numpy as np, pandas as pd, torch
from forecasting_task import *
import pretrained_curve_networks as BF, context_curve_networks as BP
from images_texts_forecasts import load_images_texts, fill, SETS

C, _ = load_images_texts()
m = fill(np.nanmean(C, 2))
q = np.full((len(m), 28, 137, 3), np.nan)
q[:, :, :73] = m
L = dict(V=q[..., 1], T=q[..., 0], Y=q[..., 2])
rows = []
K3 = (24, 32, 40)
P = {}
P["LC-PFN"] = BF.lcpfn(L, 12, "best", None, current=K3)[1][..., 3]
for w in ("real", "ctx"):
    net = BP.Net(w == "ctx")
    net.load_state_dict(torch.load(DT.ROOT + f"/results/net_{w}_0.pt"))
    net.eval()
    p = np.full(P["LC-PFN"].shape, np.nan)
    for i, k in enumerate(CURRENT):
        if k in K3:
            a, b = np.where(complete_curves(L, k))
            p[a, b, i] = 1 - BP.read(net, 1 - L["V"][a, b, : k + 1], b, 1 - L["T"][a, b, k], k)[..., 3]
    P[{"real": "Real-LC-PFN", "ctx": "CTX-LC-PFN"}[w]] = p
for i, k in enumerate(CURRENT):
    for j, f in enumerate(FACTORS):
        if k in K3 and k + 8 * f <= 72:
            for d, l in zip(*np.where(np.isfinite(L["Y"][:, :, k + 8 * f]) & complete_curves(L, k))):
                rows.append(dict(set=SETS[d], l=l, k=k, f=f, **{n: p[d, l, i, j] for n, p in P.items()}))
pd.DataFrame(rows).to_csv(DT.ROOT + "/results/images_texts_curve_networks.csv", index=False)
