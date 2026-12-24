"""Regression with the published weights of TabPFN v2, averaged over two random orders of the columns."""

import numpy as np

from tabpfn import TabPFNRegressor

LEVELS = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]


def predict_quantiles(X, t, Q, seed=0):
    """Quantiles of the target for the rows Q, predicted from the rows X with targets t."""
    m = TabPFNRegressor(n_estimators=2, random_state=seed).fit(X, t)
    return np.stack(m.predict(Q, output_type="quantiles", quantiles=LEVELS), -1)
