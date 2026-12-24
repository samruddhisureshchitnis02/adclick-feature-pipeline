"""Data loading and training loops shared by the train and feature impact stages."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from torch import nn

from adclick.config import DATA, Settings
from adclick.definitions import dense_matrix, hour_of_day
from adclick.model import CTRModel, ModelSpec, categorical_matrix, standardised_dense

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH = 4096


@dataclass
class Split:
    """Rows in time order: train, then validation, then test."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def time_split(rows: pd.DataFrame, s: Settings) -> Split:
    """Test = last 24 hours. Validation = last 10% of the time before that.

    A gap of one label window is removed at each border. Without it, the label
    of a training row could be decided during the next period.
    """
    rows = rows.sort_values("ts", kind="stable")
    ts = rows["ts"].to_numpy()
    gap = s.label_window_s * 1000
    test_from = ts[-1] - 86_400_000
    val_from = test_from - int((test_from - ts[0]) * 0.1)
    return Split(
        rows[ts < val_from - gap],
        rows[(ts >= val_from) & (ts < test_from - gap)],
        rows[ts >= test_from],
    )


def load_split(s: Settings) -> Split:
    """Read the training table and split it by time."""
    return time_split(pd.read_parquet(DATA / "training"), s)


def make_spec(train: pd.DataFrame, cats: list[str], dense: list[str], s: Settings) -> ModelSpec:
    """Scaling comes from the training rows only."""
    sizes = {
        "ad_id": s.n_ads,
        "campaign_id": s.n_campaigns,
        "category_id": 10,
        "publisher_id": s.n_publishers,
        "device_id": 4,
        "geo_id": 20,
        "hour": 24,
    }
    x = dense_matrix(train, train["ts"], dense).astype(np.float64)
    std = np.maximum(x.std(axis=0), 1e-6)
    return ModelSpec(cats, [sizes[c] for c in cats], dense, x.mean(axis=0).tolist(), std.tolist())


def inputs(df: pd.DataFrame, spec: ModelSpec) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Model inputs and labels for a table."""
    return categorical_matrix(df, df["ts"], spec), standardised_dense(df, df["ts"], spec), df["label"].to_numpy(np.float32)


def predict(model: CTRModel, cats: npt.NDArray[np.int64], dense: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
    """Click probabilities for many rows."""
    model.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(cats), 65_536):
            c = torch.from_numpy(cats[i : i + 65_536]).to(DEVICE)
            d = torch.from_numpy(dense[i : i + 65_536]).to(DEVICE)
            out.append(torch.sigmoid(model(c, d)).double().cpu().numpy())
    return np.concatenate(out)


def train_deep(split: Split, spec: ModelSpec, seed: int, max_epochs: int = 8) -> tuple[CTRModel, dict[str, Any]]:
    """Train with early stopping on validation log loss and keep the best epoch."""
    torch.manual_seed(seed)
    t0 = time.time()
    cats, dense, y = (torch.from_numpy(a).to(DEVICE) for a in inputs(split.train, spec))
    v_cats, v_dense, v_y = inputs(split.val, spec)
    model = CTRModel(spec).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()
    best, best_state, history = np.inf, None, []
    for _ in range(max_epochs):
        model.train()
        order = torch.randperm(len(y), device=y.device)
        for i in range(0, len(y), BATCH):
            ix = order[i : i + BATCH]
            opt.zero_grad(set_to_none=True)
            loss_fn(model(cats[ix], dense[ix]), y[ix]).backward()
            opt.step()
        p = np.clip(predict(model, v_cats, v_dense), 1e-7, 1 - 1e-7)
        val = float(-(v_y * np.log(p) + (1 - v_y) * np.log(1 - p)).mean())
        history.append(val)
        if val >= best:
            break
        best, best_state = val, {k: v.clone() for k, v in model.state_dict().items()}
    assert best_state is not None
    model.load_state_dict(best_state)
    return model, {"val_log_loss_by_epoch": history, "train_seconds": round(time.time() - t0, 1), "device": DEVICE}


def _one_hot(df: pd.DataFrame, spec: ModelSpec) -> sparse.csr_matrix:
    cats, dense, _ = inputs(df, spec)
    offsets = np.concatenate([[0], np.cumsum([c + 1 for c in spec.cardinalities])[:-1]])
    n, k = cats.shape
    onehot = sparse.csr_matrix(
        (np.ones(n * k, np.float32), (cats + offsets).ravel(), np.arange(0, n * k + 1, k)),
        shape=(n, sum(c + 1 for c in spec.cardinalities)),
    )
    return sparse.hstack([onehot, sparse.csr_matrix(dense)], format="csr")


def train_logreg(split: Split, spec: ModelSpec) -> tuple[npt.NDArray[np.float64], dict[str, Any]]:
    """Baseline on exactly the same inputs. Returns test predictions."""
    t0 = time.time()
    lr = LogisticRegression(C=1.0, max_iter=300, tol=1e-4)
    lr.fit(_one_hot(split.train, spec), split.train["label"])
    return lr.predict_proba(_one_hot(split.test, spec))[:, 1], {
        "train_seconds": round(time.time() - t0, 1),
        "iterations": int(lr.n_iter_[0]),
    }


__all__ = ["Split", "hour_of_day", "inputs", "load_split", "make_spec", "predict", "time_split", "train_deep", "train_logreg"]
