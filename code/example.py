"""Example: forecasts for six algorithms on images of handwritten digits.
Usage: example.py [--network]
The algorithms are trained on up to 256 labels, and their errors at 512 and 1,024 labels are forecast and compared with the observed errors. The light version is the
default, and --network selects the family chart with TabPFN v2.
"""

import sys, warnings, numpy as np

warnings.filterwarnings("ignore")
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.tree import DecisionTreeClassifier
from forecasting_task import *
import growth_chart as CH

ALGORITHMS = {
    "GaussianNB": GaussianNB,
    "NearestCentroid": NearestCentroid,
    "KNN": KNeighborsClassifier,
    "Decision Tree": DecisionTreeClassifier,
    "RidgeClassifier": RidgeClassifier,
    "ens.RandomForest": RandomForestClassifier,
}
K = 32  # size index of 256 labels

L = load()
X, y = load_digits(return_X_y=True)
E = np.full((1, 28, 137, 3), np.nan)
splits = 5
for s in range(splits):
    i = np.random.default_rng(s).permutation(len(X))
    va, te, tr = i[:300], i[300:700], i[700:]
    for name, model in ALGORITHMS.items():
        a = L["algorithms"].index(name)
        for k in list(range(K + 1)) + [40, 48]:
            t = tr[: DT.SIZES[k]]
            m = model().fit(X[t], y[t])
            e = [np.mean(m.predict(X[p]) != y[p]) for p in (t, va, te)]
            E[0, a, k] = np.nan_to_num(E[0, a, k]) + np.array(e) / splits

# reference data: LCDB 1.1 for the six algorithms
have = np.isin(L["algorithms"], list(ALGORITHMS))[None, :, None]
V, T, Y = [np.concatenate([np.where(have, L[c], np.nan), E[..., p]]) for c, p in (("V", 1), ("T", 0), ("Y", 2))]
ref = np.arange(len(V)) < len(V) - 1
group = np.r_[L["group"], -1]
print(f"{'Algorithm':18s}{'Labels':>7s}{'Forecast':>10s}{'90% interval':>16s}{'Observed':>10s}   (test error in %)")
for f in (1, 2):
    if "--network" in sys.argv:
        import forecast_family_chart as F

        Z = F.forecast(dict(V=V, T=T, Y=Y), "family_chart", ref, ~ref, K, f)[-1]
    else:
        Z = CH.forecast_with_interval(V, T, Y, group, ref, ~ref, K, f)[1][-1]
    for name in ALGORITHMS:
        a = L["algorithms"].index(name)
        q = 100 * Z[a]
        print(
            f"{name:18s}{DT.SIZES[K + 8 * f]:7d}{q[3]:10.1f}{q[0]:9.1f} to{q[6]:4.1f}{100 * Y[-1, a, K + 8 * f]:10.1f}"
        )
