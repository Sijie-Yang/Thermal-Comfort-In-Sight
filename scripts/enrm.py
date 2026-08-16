"""Elastic-net inference models for Table 4 and Table F.6."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, ElasticNetCV
from sklearn.model_selection import cross_val_score

from .config import RANDOM_SEED, TARGET_COL, VPI_DIMS
from .features import IF_SLICE, VPI_SLICE, load_svi_scores
from .metrics import regression_metrics


ENRM_SPEC = {
    "IF": {"alpha": 0.0289, "l1_ratio": 0.5},
    "VPI": {"alpha": 0.0049, "l1_ratio": 0.5},
    "IF+VPI": {"alpha": 0.0070, "l1_ratio": 0.5},
}


def _fit_en(X, y, alpha: float | None = None, l1_ratio: float = 0.5):
    if alpha is None:
        model = ElasticNetCV(
            l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95, 0.99, 1],
            alphas=np.logspace(-4, 2, 50),
            cv=5,
            random_state=RANDOM_SEED,
            max_iter=10000,
            tol=1e-4,
            selection="random",
            n_jobs=-1,
        )
    else:
        model = ElasticNet(
            alpha=alpha,
            l1_ratio=l1_ratio,
            max_iter=10000,
            random_state=RANDOM_SEED,
        )
    model.fit(X, y)
    return model


def evaluate_block(X: pd.DataFrame, y: pd.Series, label: str,
                   alpha: float | None = None, l1_ratio: float = 0.5) -> dict:
    model = _fit_en(X, y, alpha=alpha, l1_ratio=l1_ratio)
    pred = model.predict(X)
    metrics = regression_metrics(y, pred, n_features=X.shape[1])
    cv = float(cross_val_score(model, X, y, cv=5, scoring="r2").mean())
    n_sig = int(np.sum(np.abs(model.coef_) > 1e-6))
    return {
        "block": label,
        "mae": metrics["mae"],
        "mse": metrics["mse"],
        "rmse": metrics["rmse"],
        "r2": metrics["r2"],
        "adj_r2": metrics["adj_r2"],
        "cv_r2": cv,
        "n_significant": n_sig,
        "n_features": X.shape[1],
        "model": model,
        "pred": pred,
    }


def table4(svi: pd.DataFrame | None = None) -> pd.DataFrame:
    if svi is None:
        svi = load_svi_scores()
    y = svi[TARGET_COL]
    X_if = svi.iloc[:, IF_SLICE[0]:IF_SLICE[1]]
    X_vpi = svi.iloc[:, VPI_SLICE[0]:VPI_SLICE[1]]
    X_both = pd.concat([X_if, X_vpi], axis=1)
    rows = [
        evaluate_block(X_if, y, "IF", **ENRM_SPEC["IF"]),
        evaluate_block(X_vpi, y, "VPI", **ENRM_SPEC["VPI"]),
        evaluate_block(X_both, y, "IF+VPI", **ENRM_SPEC["IF+VPI"]),
    ]
    table = pd.DataFrame([{k: v for k, v in r.items() if k not in ("model", "pred")} for r in rows])
    return table, rows


def table_f6(svi: pd.DataFrame | None = None) -> pd.DataFrame:
    if svi is None:
        svi = load_svi_scores()
    X_if = svi.iloc[:, IF_SLICE[0]:IF_SLICE[1]]
    rows = []
    for dim in VPI_DIMS:
        if dim not in svi.columns:
            continue
        result = evaluate_block(X_if, svi[dim], dim)
        rows.append({k: v for k, v in result.items() if k not in ("model", "pred")})
    return pd.DataFrame(rows)
