"""Stage 11: after the live run, check accuracy, served features and drift.

1. Live accuracy: join served predictions with the clicks that followed.
2. Parity: recompute the served features in batch and compare.
3. Drift: PSI of each model input, training versus live.
4. Freshness and throughput over the whole run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pyspark.sql import functions as F

from adclick.config import DATA, RESULTS, load_settings
from adclick.definitions import (
    ALL_DENSE,
    COUNT_COLUMNS,
    HOT_ENTITIES,
    KEY_COLUMN,
    RAW_FEATURES,
    SINCE_CLICK,
    TIME_DENSE,
    USER,
    WINDOWS,
    dense_matrix,
)
from adclick.io import append_jsonl, get_logger, read_json, read_jsonl, write_json
from adclick.metrics import classification_metrics, percentiles, psi
from adclick.offline import add_labels, as_events, point_in_time_features, read_raw, spark_session

log = get_logger("evaluate-live")
PSI_LIMIT = 0.2
HISTORY_SLICES = 24
ARRIVAL_MARGIN_S = 30  # clicks can reach Kafka this late


def parity(served: pd.DataFrame, batch: pd.DataFrame) -> dict[str, dict[str, float]]:
    """How close served counts are to the batch recomputation, by entity and window."""
    out = {}
    for e in (USER, *HOT_ENTITIES):
        for w in WINDOWS:
            a = np.concatenate([served[f"{e}_{k}_{w}"].to_numpy(float) for k in ("imps", "clicks")])
            b = np.concatenate([batch[f"{e}_{k}_{w}"].to_numpy(float) for k in ("imps", "clicks")])
            out[f"{e}_{w}"] = {
                "exact_share": float((a == b).mean()),
                "total_abs_error_share": float(np.abs(a - b).sum() / max(b.sum(), 1.0)),
            }
    return out


def main() -> None:
    s = load_settings()
    served = pd.read_parquet(DATA / "live/served.parquet")
    spark = spark_session("evaluate-live", partitions=8)
    spark.sparkContext.setLogLevel("ERROR")

    h_imps, h_clicks = read_raw(spark, DATA / "raw_history")
    raw = spark.read.parquet(str(DATA / "live/raw"))
    imp_cols = ["impression_id", "ts", *KEY_COLUMN.values()]
    l_imps = raw.filter("kind = 'impressions'").select(*imp_cols)
    l_clicks = raw.filter("kind = 'clicks'").select(*imp_cols)
    since = int(served["ts"].min()) - 25 * 3_600_000
    imps = h_imps.select(*imp_cols).unionByName(l_imps).filter(F.col("ts") >= since)
    clicks = h_clicks.select(*imp_cols).unionByName(l_clicks).filter(F.col("ts") >= since)

    ids = spark.createDataFrame(served[["impression_id"]])
    queries = add_labels(l_imps.join(ids, "impression_id"), l_clicks, s.label_window_s)
    batch = point_in_time_features(as_events(imps, clicks), queries, s.feature_lag_s).toPandas()
    last_event_ms = int(l_imps.agg(F.max("ts")).collect()[0][0])
    spark.stop()

    both = served.merge(batch, on="impression_id", suffixes=("", "_batch"), validate="one_to_one")
    recomputed = both[[f"{c}_batch" for c in COUNT_COLUMNS]].rename(columns=lambda c: c.removesuffix("_batch"))
    # Labels are only final once the whole label window has been observed.
    final = both[both["ts"] + (s.label_window_s + ARRIVAL_MARGIN_S) * 1000 <= last_event_ms]
    accuracy = classification_metrics(final["label"].to_numpy(), final["p"].to_numpy())
    write_json(
        RESULTS / "live_evaluation.json",
        {
            "served": len(served),
            "matched_in_archive": len(both),
            "with_final_label": len(final),
            "accuracy": accuracy,
            "parity": parity(both, recomputed),
            "since_click_median_abs_diff_s": float((both[SINCE_CLICK] - both[f"{SINCE_CLICK}_batch"]).abs().median()),
            "scoring_latency_ms": percentiles(served["latency_ms"].to_numpy()),
        },
    )
    log.info("live accuracy: AUC %.4f, log loss %.4f on %d rows", accuracy["auc"], accuracy["log_loss"], len(final))

    check_drift(served)
    summarise_stream(s.live_events_per_second)


def check_drift(served: pd.DataFrame) -> None:
    """PSI of each model input, live versus training.

    A few minutes always look different from several days, even when nothing is
    wrong. So the same test is run on equally short slices of ordinary history.
    An alert needs PSI over the limit AND over anything seen in those slices.
    """
    names = [n for n in ALL_DENSE if n not in TIME_DENSE]  # a short run covers one hour, so time always differs
    ref = pd.read_parquet(DATA / "drift_reference.parquet")
    train_x, live_x = dense_matrix(ref, ref["ts"], names), dense_matrix(served, served["ts"], names)
    psi_live = {n: psi(train_x[:, j], live_x[:, j]) for j, n in enumerate(names)}

    history = pd.read_parquet(DATA / "training", columns=["ts", *RAW_FEATURES])
    length = int(served["ts"].max() - served["ts"].min())
    end = int(history["ts"].max())
    normal = dict.fromkeys(names, 0.0)
    for start in np.linspace(end - 86_400_000, end - length, HISTORY_SLICES).astype(np.int64):
        part = history[history["ts"].between(start, start + length)]
        x = dense_matrix(part, part["ts"], names)
        for j, n in enumerate(names):
            normal[n] = max(normal[n], psi(train_x[:, j], x[:, j]))

    drifted = sorted((n for n in names if psi_live[n] > max(PSI_LIMIT, normal[n])), key=lambda n: -psi_live[n])
    for n in drifted:
        text = f"drift: {n} PSI {psi_live[n]:.2f}, highest in normal history {normal[n]:.2f}"
        append_jsonl(RESULTS / "alerts.jsonl", {"elapsed_s": None, "alert": text})
    write_json(
        RESULTS / "drift.json",
        {
            "psi_limit": PSI_LIMIT,
            "features_checked": len(names),
            "over_plain_limit": sum(v > PSI_LIMIT for v in psi_live.values()),
            "alerts": len(drifted),
            "drifted": drifted,
            "psi_live": psi_live,
            "psi_normal_history_max": normal,
        },
    )


def summarise_stream(target: float) -> None:
    """Freshness over every user feature update, and Kafka and Spark rates."""
    frames = [pd.read_parquet(p) for p in sorted((DATA / "live/stream_features").glob("*.parquet"))]
    up = pd.concat(frames)
    up = up[up["entity"] == USER]
    fresh = ((up["available_ms"] - up["last_ts"]) / 1000.0).to_numpy()
    ts = pd.read_csv(RESULTS / "monitor_timeseries.csv")
    progress = pd.DataFrame(read_jsonl(DATA / "live/metrics/progress_features.jsonl"))
    alerts = read_jsonl(RESULTS / "alerts.jsonl")
    write_json(
        RESULTS / "monitoring.json",
        {
            "freshness_s": percentiles(fresh) | {"mean": float(fresh.mean()), "updates": len(fresh)},
            "kafka_events_per_s": {
                "mean": float(ts["kafka_events_per_s"].mean()),
                "min": float(ts["kafka_events_per_s"].min()),
                "target": target,
            },
            "spark": {
                "batches": len(progress),
                "rows_read": int(progress["input_rows"].sum()),
                "rows_per_s_capacity_median": float(progress["processed_rows_per_s"].median()),
                "batch_ms_median": float(progress["duration_ms"].median()),
                "batch_ms_p95": float(progress["duration_ms"].quantile(0.95)),
                "late_rows_dropped": int(progress["late_rows_dropped"].sum()),
            },
            "generator": read_json(RESULTS / "generator.json"),
            "alerts": {
                "total": len(alerts),
                "freshness": sum("stale" in a["alert"] for a in alerts),
                "throughput": sum("throughput" in a["alert"] for a in alerts),
                "drift": sum("drift" in a["alert"] for a in alerts),
            },
        },
    )


if __name__ == "__main__":
    main()
