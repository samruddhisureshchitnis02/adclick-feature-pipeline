"""Stage 4a: train the PyTorch model and the logistic regression baseline."""

from __future__ import annotations

import pandas as pd

from adclick.config import DATA, MODEL_DIR, RESULTS, load_settings
from adclick.definitions import ALL_CATEGORICALS, ALL_DENSE, RAW_FEATURES
from adclick.io import get_logger, write_json
from adclick.metrics import classification_metrics
from adclick.model import save_model
from adclick.training import inputs, load_split, make_spec, predict, train_deep, train_logreg

log = get_logger("train")


def main() -> None:
    s = load_settings()
    split = load_split(s)
    log.info("rows: train %d, val %d, test %d", len(split.train), len(split.val), len(split.test))
    spec = make_spec(split.train, ALL_CATEGORICALS, ALL_DENSE, s)
    y = split.test["label"].to_numpy()

    model, info = train_deep(split, spec, seed=s.seed)
    cats, dense, _ = inputs(split.test, spec)
    deep = classification_metrics(y, predict(model, cats, dense)) | info
    log.info("deep model: AUC %.4f, log loss %.4f", deep["auc"], deep["log_loss"])
    lr_p, lr_info = train_logreg(split, spec)
    logreg = classification_metrics(y, lr_p) | lr_info
    log.info("logistic regression: AUC %.4f, log loss %.4f", logreg["auc"], logreg["log_loss"])

    # Upper limit: the simulator's own click probability on the same rows.
    truth = pd.read_parquet(DATA / "raw_history/truth").set_index("impression_id")["true_p"]
    oracle = classification_metrics(y, truth.loc[split.test["impression_id"]].to_numpy())

    save_model(model.cpu(), MODEL_DIR, {"seed": s.seed, "profile": s.profile, "test_auc": deep["auc"]})
    # A sample of training features is the reference for drift checks.
    ref = split.train.sample(min(100_000, len(split.train)), random_state=s.seed)
    ref[["ts", *RAW_FEATURES]].to_parquet(DATA / "drift_reference.parquet")
    write_json(
        RESULTS / "model_metrics.json",
        {
            "rows": {"train": len(split.train), "val": len(split.val), "test": len(split.test)},
            "parameters": sum(p.numel() for p in model.parameters()),
            "deep": deep,
            "logistic_regression": logreg,
            "oracle": oracle,
            "deep_minus_logreg_auc": deep["auc"] - logreg["auc"],
        },
    )


if __name__ == "__main__":
    main()
