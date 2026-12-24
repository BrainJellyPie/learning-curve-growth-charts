"""The forecasting task shared by all methods.
CURRENT holds the size indices k of the current sizes 64 to 2,048, and FACTORS holds the base-2 logarithms of the factors 2 to 32. The forecasts use five-fold
cross-validation over the groups of related datasets, and the group of a target dataset never belongs to its reference data.
"""

import numpy as np, lcdb11_data as DT

CURRENT = (16, 24, 32, 40, 48, 56)
FACTORS = (1, 2, 3, 4, 5)
NF = 5
CONSTANT = 23


def load():
    """Learning curves of LCDB 1.1 with development data and folds. V, T, Y: validation, training and test error
    [dataset, algorithm, size]."""
    L = DT.lcdb11()
    L["V"], L["Y"], L["T"] = L["E"][..., 1], L["E"][..., 2], L["E"][..., 0]
    L["development"] = DT.split(L)
    L["fold"] = DT.folds(L["group"], NF)
    for a in "VTY":
        L[a] = L[a].copy()
        L[a][:, CONSTANT] = np.nan  # constant prediction of the most frequent class
    return L


def complete_curves(L, k):
    """Algorithms and datasets with a complete curve up to size index k."""
    ok = np.isfinite(L["V"][:, :, : k + 1]).all(2) & np.isfinite(L["T"][:, :, : k + 1]).all(2)
    ok[:, CONSTANT] = False
    return ok


def future_errors(L):
    """Test errors at all current sizes and factors."""
    Y = np.full((*L["V"].shape[:2], len(CURRENT), len(FACTORS)), np.nan)
    for i, k in enumerate(CURRENT):
        s = complete_curves(L, k)
        for j, f in enumerate(FACTORS):
            Y[..., i, j] = np.where(s, L["Y"][:, :, k + 8 * f], np.nan)
    return Y
