"""Stage 4b: add feature groups one at a time and measure the gain on the test day."""

from __future__ import annotations

import csv
from typing import Any

import numpy as np

from adclick.config import RESULTS, load_settings
from adclick.definitions import FEATURE_GROUPS
from adclick.io import get_logger, write_json
from adclick.metrics import classification_metrics
from adclick.training import inputs, load_split, make_spec, predict, train_deep, train_logreg

log = get_logger("feature-impact")
SEEDS = (0, 1, 2)


def main() -> None:
    s = load_settings()
    split = load_split(s)
    y = split.test["label"].to_numpy()
    rows: list[dict[str, Any]] = []
    for group, (cats, dense) in FEATURE_GROUPS.items():
        spec = make_spec(split.train, cats, dense, s)
        c, d, _ = inputs(split.test, spec)
        runs = [classification_metrics(y, predict(train_deep(split, spec, seed)[0], c, d)) for seed in SEEDS]
        lr = classification_metrics(y, train_logreg(split, spec)[0])
        auc, ll = [r["auc"] for r in runs], [r["log_loss"] for r in runs]
        prev = rows[-1] if rows else None
        rows.append(
            {
                "features": group,
                "n_inputs": len(cats) + len(dense),
                "auc": float(np.mean(auc)),
                "auc_std": float(np.std(auc)),
                "log_loss": float(np.mean(ll)),
                "log_loss_std": float(np.std(ll)),
                "auc_gain": float(np.mean(auc)) - prev["auc"] if prev else 0.0,
                "log_loss_change": float(np.mean(ll)) - prev["log_loss"] if prev else 0.0,
                "logreg_auc": lr["auc"],
                "logreg_log_loss": lr["log_loss"],
            }
        )
        log.info("%s", rows[-1])
    write_json(RESULTS / "feature_impact.json", {"seeds": len(SEEDS), "test_rows": len(y), "groups": rows})
    with (RESULTS / "feature_impact.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
