"""Stage 2: join impressions, click labels and point-in-time features (Spark batch)."""

from __future__ import annotations

import time

from pyspark.sql import functions as F

from adclick.config import DATA, RESULTS, load_settings
from adclick.io import get_logger, read_json, write_json
from adclick.offline import add_labels, as_events, point_in_time_features, read_raw, spark_session

log = get_logger("training-data")


def main() -> None:
    s = load_settings()
    world = read_json(DATA / "world.json")
    spark = spark_session("build-training-data")
    spark.sparkContext.setLogLevel("ERROR")
    t0 = time.time()
    impressions, clicks = read_raw(spark, DATA / "raw_history")

    # Skip day 1 (its 24 h windows are not full) and the last few minutes
    # (their clicks may not have arrived yet).
    first = int((world["start_s"] + 86_400) * 1000)
    last = int((world["end_s"] - s.label_window_s) * 1000)
    queries = impressions.filter(F.col("ts").between(first, last))
    labelled = add_labels(queries, clicks, s.label_window_s)
    rows = point_in_time_features(as_events(impressions, clicks), labelled, s.feature_lag_s)

    out = str(DATA / "training")
    rows.write.mode("overwrite").parquet(out)
    stats = (
        spark.read.parquet(out)
        .agg(F.count("*").alias("rows"), F.countDistinct("impression_id").alias("unique"), F.avg("label").alias("ctr"))
        .collect()[0]
    )
    expected = queries.count()
    if not stats["rows"] == stats["unique"] == expected:
        raise RuntimeError(f"join changed the row count: {stats}, expected {expected}")
    info = {
        "rows": stats["rows"],
        "ctr": stats["ctr"],
        "label_window_s": s.label_window_s,
        "feature_lag_s": s.feature_lag_s,
        "spark_seconds": round(time.time() - t0, 1),
    }
    write_json(RESULTS / "training_data.json", info)
    log.info("training data: %s", info)
    spark.stop()


if __name__ == "__main__":
    main()
