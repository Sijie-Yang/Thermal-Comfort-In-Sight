"""Ordinary regression metrics used by Code 4 / Code 5."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def _as_arrays(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    return y_true, y_pred


def regression_metrics(y_true, y_pred, n_features: int | None = None) -> dict:
    y_true, y_pred = _as_arrays(y_true, y_pred)
    mse = float(mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    n = len(y_true)
    adj = r2
    if n_features is not None and n > n_features + 1:
        adj = 1 - (1 - r2) * (n - 1) / (n - n_features - 1)
    return {
        "mae": mae,
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": r2,
        "adj_r2": float(adj),
    }
