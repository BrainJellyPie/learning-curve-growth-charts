"""Comparison without the test datasets that may share a source with a dataset in another fold."""

import json, warnings, numpy as np

warnings.filterwarnings("ignore")
from main_statistics import *

SOURCES = [
    ("adult", "adult-census", "ada"),
    ("sylva_agnostic", "sylva_prior", "covertype", "sylvine"),
    ("splice", "dna"),
    ("poker", "poker-hand"),
    ("cpu_act", "cpu_small"),
    ("credit-approval", "australian"),
    ("kdd_ipums_la_97-small", "ipums_la_98-small", "ipums_la_99-small"),
    ("la1s.wc", "la2s.wc"),
    ("oh0.wc", "oh10.wc", "ohscal.wc"),
    ("re0.wc", "re1.wc"),
    ("madelon", "madeline"),
    ("mnist_784", "gina", "gina_prior", "gina_prior2"),
    ("satimage", "satellite"),
    ("car", "car-evaluation"),
    ("ailerons", "delta_ailerons"),
    ("elevators", "delta_elevators"),
    ("puma32h", "puma8nh"),
    ("mindcave2", "knuggetchase3", "kungchi3"),
]


def possible_shared_source(L):
    """Datasets that may share a source with a dataset in another fold."""
    nm = np.array([str(x).lower() for x in L["info"]["Name"]])
    fo = L["fold"]
    bad = np.zeros(len(nm), bool)
    for g in SOURCES:
        i = np.where(np.isin(nm, g))[0]
        assert len(set(nm[i])) == len(g), g
        for a in i:
            bad[a] |= any(fo[b] != fo[a] for b in i)
    return bad


if __name__ == "__main__":
    L = load()
    Y = evaluated_errors(L)
    te = ~L["development"]
    group = L["group"]
    P, Z = methods()
    nm = np.array([str(x) for x in L["info"]["Name"]])
    bad = possible_shared_source(L)
    keep = te & ~bad
    Yn = future_errors(L)
    S = dict(left_out=sorted(nm[te & bad].tolist()))
    f8 = {n: np.nanmean(error_per_dataset(p, Y, keep)[:, :, 2], 1) for n, p in P.items()}
    g8 = {n: np.nanmean(error_per_dataset(p, Yn, keep)[:, :, 2], 1) for n, p in P.items()}
    for t, D in (("26", f8), ("with TabNet", g8)):
        S[t] = {
            n: [
                *bootstrap_mean(v, group[keep]),
                *(group_test(v, D[FAMILY_CHART], group[keep]) if n != FAMILY_CHART else []),
            ]
            for n, v in D.items()
        }
    json.dump(S, open(OUT + "shared_sources.json", "w"), indent=1)
