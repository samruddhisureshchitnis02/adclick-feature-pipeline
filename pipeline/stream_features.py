"""Stage 6: rolling features from Kafka with Spark Structured Streaming.

Kafka -> one-minute tiles per user, ad, campaign, publisher and device
(event time, watermark) -> Redis, Parquet and the Kafka ``features`` topic.
A second query archives the raw events as Parquet for offline use.

Runs until the stop file appears, then finishes the data it has and exits.
"""

from __future__ import annotations

import argparse
import shutil
import time
from typing import cast

import numpy as np
import orjson
import pandas as pd
from confluent_kafka import Producer
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.streaming import StreamingQuery

from adclick import config
from adclick.config import DATA, RAW_TOPICS, TOPIC_CLICKS, TOPIC_FEATURES, TOPIC_IMPRESSIONS, load_settings
from adclick.definitions import ENTITIES, KEY_COLUMN, USER
from adclick.io import append_jsonl, get_logger, write_json
from adclick.offline import spark_session
from adclick.online_store import HotRing, connect, write_tiles

log = get_logger("stream")

STOP_FILE = DATA / "control/stop_stream"
READY_FILE = DATA / "control/stream_ready"
METRICS = DATA / "live/metrics"
RAW_SCHEMA = (
    "impression_id string, event_id string, ts long, user_id long, ad_id long, campaign_id long, "
    "category_id long, publisher_id long, device_id long, geo_id long, price double, won boolean"
)


def tile_stream(raw: DataFrame, watermark_s: int) -> DataFrame:
    """Count impressions and clicks per entity key and one-minute tile."""
    entity_keys = F.array(*[F.struct(F.lit(e).alias("entity"), F.col(KEY_COLUMN[e]).alias("key")) for e in ENTITIES])
    is_click = F.col("topic") == TOPIC_CLICKS
    return (
        raw.filter(F.col("topic").isin(TOPIC_IMPRESSIONS, TOPIC_CLICKS))
        .withColumn("event_time", F.timestamp_millis("ts"))
        .withWatermark("event_time", f"{watermark_s} seconds")
        .withColumn("ek", F.explode(entity_keys))
        .groupBy(F.window("event_time", "60 seconds"), "ek.entity", "ek.key")
        .agg(
            F.sum(F.when(is_click, 0).otherwise(1)).alias("imps"),
            F.sum(F.when(is_click, 1).otherwise(0)).alias("clicks"),
            F.coalesce(F.max(F.when(is_click, F.col("ts"))), F.lit(0)).alias("last_click"),
            F.max("ts").alias("last_ts"),
        )
        .select(
            "entity",
            "key",
            (F.unix_seconds("window.start") / 60).cast("long").alias("tile"),
            "imps",
            "clicks",
            "last_click",
            "last_ts",
        )
    )


class FeatureSink:
    """Writes each micro-batch to Redis, Kafka and Parquet."""

    def __init__(self, sizes: dict[str, int]) -> None:
        self.client = connect()
        self.ring = HotRing(sizes)
        self.sizes = sizes
        log.info("loaded %d hot tiles from Redis", self.ring.load(self.client))
        self.producer = Producer({"bootstrap.servers": config.KAFKA, "linger.ms": 50})

    def __call__(self, batch: DataFrame, batch_id: int) -> None:
        """One micro-batch. Tile totals are overwritten, so a retry is safe."""
        t0 = time.time()
        df = cast(pd.DataFrame, batch.toPandas())
        t_spark = time.time()
        cols = ["key", "tile", "imps", "clicks", "last_click"]
        users = df[df["entity"] == USER]
        write_tiles(self.client, "u:", users[cols].itertuples(index=False, name=None))
        for e in self.sizes:
            hot = df[df["entity"] == e]
            write_tiles(self.client, f"t:{e}:", hot[cols].itertuples(index=False, name=None))
            for key, tile, i, c, _ in hot[cols].itertuples(index=False, name=None):
                self.ring.set_tile(e, key, tile, i, c)
        # Republish every busy key each time so old events also leave the window.
        self.ring.publish(self.client, int(time.time() // 60))
        available_ms = int(time.time() * 1000)

        if len(df):
            for rec in df.to_dict("records"):
                self.producer.produce(TOPIC_FEATURES, orjson.dumps(rec), key=f"{rec['entity']}:{rec['key']}")
                self.producer.poll(0)
            self.producer.flush(10)
            out = DATA / "live/stream_features"
            out.mkdir(parents=True, exist_ok=True)
            df.assign(available_ms=available_ms, batch_id=batch_id).to_parquet(out / f"batch-{batch_id:06d}.parquet")
        fresh = (available_ms - users["last_ts"].to_numpy()) / 1000.0 if len(users) else np.array([np.nan])
        append_jsonl(
            METRICS / "batches.jsonl",
            {
                "batch_id": batch_id,
                "available_ms": available_ms,
                "feature_rows": len(df),
                "user_keys": len(users),
                "freshness_p50_s": float(np.percentile(fresh, 50)),
                "freshness_p95_s": float(np.percentile(fresh, 95)),
                "spark_s": round(t_spark - t0, 3),
                "sink_s": round(time.time() - t_spark, 3),
            },
        )


def save_progress(query: StreamingQuery, name: str, seen: int) -> int:
    """Append new progress records from Spark. Returns the last batch id saved."""
    for p in query.recentProgress:
        if p["batchId"] > seen and p["numInputRows"] > 0:
            seen = p["batchId"]
            append_jsonl(
                METRICS / f"progress_{name}.jsonl",
                {
                    "batch_id": p["batchId"],
                    "timestamp": p["timestamp"],
                    "input_rows": p["numInputRows"],
                    "input_rows_per_s": p.get("inputRowsPerSecond"),
                    "processed_rows_per_s": p.get("processedRowsPerSecond"),
                    "duration_ms": p["durationMs"].get("triggerExecution"),
                    "late_rows_dropped": sum(o.get("numRowsDroppedByWatermark", 0) for o in p["stateOperators"]),
                    "state_rows": sum(o.get("numRowsTotal", 0) for o in p["stateOperators"]),
                },
            )
    return seen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-seconds", type=int, default=3600)
    args = parser.parse_args()
    s = load_settings()
    shutil.rmtree(DATA / "live", ignore_errors=True)
    for f in (STOP_FILE, READY_FILE):
        f.unlink(missing_ok=True)
        f.parent.mkdir(parents=True, exist_ok=True)

    spark = spark_session("stream-features", cores=3, partitions=3)
    spark.sparkContext.setLogLevel("ERROR")
    kafka = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", config.KAFKA)
        .option("subscribe", ",".join(RAW_TOPICS))
        .option("startingOffsets", "earliest")
        .load()
    )
    raw = kafka.select("topic", F.from_json(F.col("value").cast("string"), RAW_SCHEMA).alias("v")).select("topic", "v.*")
    sink = FeatureSink({"ad": s.n_ads, "campaign": s.n_campaigns, "publisher": s.n_publishers, "device": 4})
    features = (
        tile_stream(raw, s.watermark_s)
        .writeStream.outputMode("update")
        .foreachBatch(sink)
        .option("checkpointLocation", str(DATA / "live/checkpoints/features"))
        .trigger(processingTime=f"{s.trigger_s} seconds")
        .start()
    )
    archive = (
        raw.withColumnRenamed("topic", "kind")
        .writeStream.format("parquet")
        .partitionBy("kind")
        .option("path", str(DATA / "live/raw"))
        .option("checkpointLocation", str(DATA / "live/checkpoints/raw"))
        .trigger(processingTime="20 seconds")
        .start()
    )
    write_json(READY_FILE, {"started": time.time()})
    log.info("streaming started")

    seen = {"features": -1, "archive": -1}
    deadline = time.time() + args.max_seconds
    while time.time() < deadline and not STOP_FILE.exists():
        for name, query in (("features", features), ("archive", archive)):
            if query.exception() is not None:
                raise RuntimeError(f"{name} query failed: {query.exception()}")
            seen[name] = save_progress(query, name, seen[name])
        time.sleep(2)
    for name, query in (("features", features), ("archive", archive)):
        query.processAllAvailable()
        save_progress(query, name, seen[name])
        query.stop()
    rows = pd.read_json(METRICS / "progress_features.jsonl", lines=True)["input_rows"].sum()
    log.info("streaming stopped cleanly, %d rows read", rows)
    spark.stop()


if __name__ == "__main__":
    main()
