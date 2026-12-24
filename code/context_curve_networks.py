"""Real-LC-PFN and CTX-LC-PFN (arXiv 2612.07730), implemented from the published description.
The observed curve is the context, and the networks predict a binned distribution of the accuracy at each future size. CTX-LC-PFN also receives the identity of
the algorithm and the last training accuracy. The transformers have six layers and a width of 128, the smaller of the published sizes. One network is trained for
each fold on the same reference data as the family chart.
Usage: context_curve_networks.py <real|ctx> <steps>"""

import sys, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from scipy.stats import beta as Beta
from forecasting_task import *

NB, D, H, NL, KMAX = 200, 128, 4, 6, 97
Q7 = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])


class Block(nn.Module):
    def __init__(s):
        super().__init__()
        s.n1, s.n2 = nn.LayerNorm(D), nn.LayerNorm(D)
        s.q = nn.Linear(D, 3 * D)
        s.o = nn.Linear(D, D)
        s.m = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, D))

    def forward(s, c, q):
        """c: context tokens, which attend to each other. q: queries, which attend to the context."""
        nc = c.shape[1]
        x = torch.cat([c, q], 1)
        h = s.q(s.n1(x)).view(len(x), x.shape[1], 3, H, D // H).permute(2, 0, 3, 1, 4)
        a = Fn.scaled_dot_product_attention(h[0], h[1][:, :, :nc], h[2][:, :, :nc])
        x = x + s.o(a.transpose(1, 2).reshape(x.shape))
        x = x + s.m(s.n2(x))
        return x[:, :nc], x[:, nc:]


class Net(nn.Module):
    def __init__(s, ctx):
        super().__init__()
        s.ctx = ctx
        s.ex, s.ey = nn.Linear(1, D), nn.Linear(1, D)
        s.reg = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        s.el = nn.Embedding(28, D)
        s.et = nn.Linear(1, D)
        s.b = nn.ModuleList([Block() for _ in range(NL)])
        s.out = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, NB))

    def forward(s, xo, yo, xq, l, tr):
        """c: context tokens, which attend to each other. q: queries, which attend to the context."""
        c = s.ex((xo[..., None] - 0.5) / 0.29) + s.ey((yo[..., None] - 0.5) / 0.29)
        pre = (
            torch.cat([s.el(l)[:, None], s.et((tr[:, None, None] - 0.5) / 0.29)], 1)
            if s.ctx
            else s.reg.expand(len(yo), -1, -1)
        )
        c = torch.cat([pre, c], 1)
        q = s.ex((xq[..., None] - 0.5) / 0.29)
        for b in s.b:
            c, q = b(c, q)
        return s.out(q)


def train(Yc, Yt, Tr, SE, l, group, ctx, seed=0, steps=1500, bs=64, lr=1e-3):
    """Yc, Yt, Tr: validation, test and training accuracy [curves, KMAX]. The weights with the lowest loss on a held-
    out tenth of the groups are retained."""
    r = np.random.default_rng(seed)
    torch.manual_seed(seed)
    U = np.unique(group)
    va = np.isin(group, r.permutation(U)[: max(4, len(U) // 10)])
    net = Net(ctx)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1, (i + 1) / 100) * 0.5 * (1 + math.cos(math.pi * i / steps))
    )
    last = np.array([np.where(np.isfinite(a))[0].max() for a in Yt])
    X = np.arange(1, KMAX + 1) / 100.0

    def batch(ix, aug, fixed=None):
        k = int(r.integers(8, min(57, last[ix].max()))) if fixed is None else fixed
        ix = ix[last[ix] >= k + 4]
        if len(ix) == 0:
            return None
        yo = Yc[ix, : k + 1] + (r.normal(size=(len(ix), k + 1)) * SE[ix, : k + 1] if aug else 0)
        qk = np.array([r.integers(k + 1, last[i] + 1, 12) for i in ix])
        yq = np.take_along_axis(Yt[ix], qk, 1)
        tr = Tr[ix, k].copy()
        ok = np.isfinite(yq)
        yq = np.where(ok, yq, 0.5)
        yo = np.clip(yo, 0, 1)
        if aug:  # one monotone transformation and shift for all values of a curve
            a, b = np.exp(r.normal(0, 0.35, (2, len(ix), 1)))
            s = np.where(r.random((len(ix), 1)) < 0.3, r.uniform(0.4, 1, (len(ix), 1)), 1)
            g = r.random((len(ix), 1))
            f = lambda y: g + s * (Beta.cdf(np.clip(y, 0, 1), a, b) - g)
            yo, yq, tr = f(yo), f(yq), f(tr[:, None])[:, 0]
        t = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32)
        return (
            t(np.broadcast_to(X[: k + 1], yo.shape).copy()),
            t(yo),
            t(X[qk]),
            torch.tensor(l[ix]),
            t(tr),
            t(yq),
            torch.tensor(ok),
        )

    def loss(b):
        xo, yo, xq, li, tr, yq, ok = b
        lp = torch.log_softmax(net(xo, yo, xq, li, tr), -1) + math.log(NB)
        return -(lp.gather(-1, (yq * NB).long().clamp(0, NB - 1)[..., None])[..., 0] * ok).sum() / ok.sum()

    tri, vai = np.where(~va)[0], np.where(va)[0]
    VB = [batch(r.choice(vai, min(len(vai), 200), replace=False), False, k) for k in (16, 24, 32, 40, 48)]
    VB = [b for b in VB if b]
    best = (1e9, None)
    w = np.array([1.0 / (l[tri] == q).sum() for q in l[tri]])
    w /= w.sum()
    for i in range(steps):
        b = batch(r.choice(tri, bs, p=w), True)
        if b is None:
            continue
        net.train()
        v = loss(b)
        opt.zero_grad()
        v.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
        if i % 100 == 99:
            net.eval()
            with torch.no_grad():
                e = float(np.mean([loss(b).item() for b in VB]))
            if e < best[0]:
                best = (e, {a: b.detach().clone() for a, b in net.state_dict().items()})
    net.load_state_dict(best[1])
    net.eval()
    return net


def read(net, Yo, l, tr, k):
    """Quantiles of the accuracy at the future sizes."""
    x = torch.tensor(np.broadcast_to(np.arange(1, k + 2) / 100.0, Yo.shape).copy(), dtype=torch.float32)
    xq = torch.tensor(
        np.broadcast_to((k + 1 + 8 * np.array(FACTORS)) / 100.0, (len(Yo), len(FACTORS))).copy(), dtype=torch.float32
    )
    with torch.no_grad():
        p = torch.softmax(
            net(x, torch.tensor(Yo, dtype=torch.float32), xq, torch.tensor(l), torch.tensor(tr, dtype=torch.float32)),
            -1,
        ).numpy()
    c = np.concatenate([np.zeros((*p.shape[:2], 1)), np.cumsum(p, -1)], -1)
    e = np.linspace(0, 1, NB + 1)
    q = np.array(
        [
            [[np.interp(u, c[a, b] + 1e-9 * np.arange(NB + 1), e) for u in Q7] for b in range(p.shape[1])]
            for a in range(len(p))
        ]
    )
    return q


if __name__ == "__main__":
    ctx = sys.argv[1] == "ctx"
    L = load()
    fo = L["fold"]
    steps = int(sys.argv[2])
    ac = lambda a: 1 - a[:, :, :KMAX]
    P = np.full((265, 28, len(CURRENT), len(FACTORS)), np.nan, np.float32)
    Z = np.full((*P.shape, 7), np.nan, np.float32)
    full = np.isfinite(L["V"][:, :, :13]).all(2) & np.isfinite(L["T"][:, :, :13]).all(2)
    full[:, CONSTANT] = False
    for q in range(NF):
        d, l = np.where(full & (fo != q)[:, None])
        V, T, S = ac(L["V"])[d, l], ac(L["T"])[d, l], L["SE"][:, :, :KMAX, 1][d, l]
        Yt = ac(L["Y"])[d, l]
        end = np.array(
            [
                (
                    np.where(~(np.isfinite(a) & np.isfinite(b)))[0].min()
                    if (~(np.isfinite(a) & np.isfinite(b))).any()
                    else KMAX
                )
                for a, b in zip(V, T)
            ]
        )  # complete part of the curve
        for i, e in enumerate(end):
            V[i, e:] = np.nan
            Yt[i, e:] = np.nan
        V = np.nan_to_num(V, nan=0.5)
        T = np.nan_to_num(T, nan=0.5)
        S = np.nan_to_num(S)
        net = train(V, Yt, T, S, l, L["group"][d], ctx, seed=q, steps=steps)
        torch.save(net.state_dict(), DT.ROOT + f"/results/net_{sys.argv[1]}_{q}.pt")
        for i, k in enumerate(CURRENT):
            a, b = np.where(complete_curves(L, k) & (fo == q)[:, None])
            if len(a) == 0:
                continue
            z = read(net, ac(L["V"])[a, b, : k + 1], b, ac(L["T"])[a, b, k], k)
            P[a, b, i] = 1 - z[..., 3]
            Z[a, b, i] = 1 - z[..., ::-1]
    np.savez_compressed(DT.ROOT + f"/results/forecasts_{sys.argv[1]}_lc_pfn.npz", P=P, Z=Z)
