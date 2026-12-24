"""Model and monitoring metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.metrics import log_loss, roc_auc_score


def calibration_table(y: npt.NDArray[Any], p: npt.NDArray[Any], bins: int = 10) -> list[dict[str, float]]:
    """Equal-count bins of predicted probability with the real click rate in each."""
    order = np.argsort(p, kind="stable")
    return [
        {"n": len(ix), "mean_predicted": float(p[ix].mean()), "actual_ctr": float(y[ix].mean())}
        for ix in np.array_split(order, bins)
        if len(ix)
    ]


def classification_metrics(y: npt.NDArray[Any], p: npt.NDArray[Any]) -> dict[str, Any]:
    """AUC, log loss and calibration for one set of predictions."""
    table = calibration_table(y, p)
    n = sum(b["n"] for b in table)
    ece = sum(b["n"] * abs(b["mean_predicted"] - b["actual_ctr"]) for b in table) / n
    return {
        "rows": len(y),
        "actual_ctr": float(y.mean()),
        "mean_predicted": float(p.mean()),
        "predicted_over_actual": float(p.mean() / y.mean()),
        "auc": float(roc_auc_score(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7))),
        "expected_calibration_error": float(ece),
        "calibration": table,
    }


def psi(expected: npt.NDArray[Any], actual: npt.NDArray[Any], bins: int = 10) -> float:
    """Population Stability Index. Above 0.2 usually means a real shift.

    Bin edges are quantiles of ``expected``. Repeated edges (many equal values)
    are merged so discrete counts work too.
    """
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)[1:-1]))
    e = np.bincount(np.searchsorted(edges, expected, side="left"), minlength=len(edges) + 1)
    a = np.bincount(np.searchsorted(edges, actual, side="left"), minlength=len(edges) + 1)
    pe = np.maximum(e / e.sum(), 1e-4)
    pa = np.maximum(a / a.sum(), 1e-4)
    return float(((pa - pe) * np.log(pa / pe)).sum())


def percentiles(values: npt.NDArray[Any]) -> dict[str, float]:
    """The usual latency summary."""
    q = np.percentile(values, [50, 95, 99])
    return {"p50": float(q[0]), "p95": float(q[1]), "p99": float(q[2]), "max": float(np.max(values))}
