"""Point-in-time correct features with Spark batch.

For an impression at time ``ts`` we compute features as of ``ts - lag``. Only
events strictly before that moment are allowed in. This is done in two parts:

1. full one-minute tiles before the current tile, summed with a window that
   ends at the previous tile;
2. the part of the current tile that had already happened, summed row by row.
"""

from __future__ import annotations

from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from adclick.definitions import CAP_S, ENTITIES, KEY_COLUMN, SINCE_CLICK, TILE_MS, USER, WINDOWS


def spark_session(app: str, cores: int = 4, partitions: int = 16) -> SparkSession:
    """Local Spark sized for a laptop. Memory comes from SPARK_DRIVER_MEMORY."""
    import os

    return (
        SparkSession.builder.master(f"local[{cores}]")
        .appName(app)
        .config("spark.driver.memory", os.getenv("SPARK_DRIVER_MEMORY", "3g"))
        .config("spark.sql.shuffle.partitions", partitions)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.streaming.metricsEnabled", "true")
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )


def as_events(impressions: DataFrame, clicks: DataFrame) -> DataFrame:
    """One table of impressions and clicks with 0/1 counters."""
    keys = [KEY_COLUMN[e] for e in ENTITIES]
    i = impressions.select("ts", *keys, F.lit(1).alias("imp"), F.lit(0).alias("clk"))
    c = clicks.select("ts", *keys, F.lit(0).alias("imp"), F.lit(1).alias("clk"))
    return i.unionByName(c)


def add_labels(impressions: DataFrame, clicks: DataFrame, label_window_s: int) -> DataFrame:
    """label = 1 if the impression was clicked within the label window."""
    first = clicks.groupBy("impression_id").agg(F.min("ts").alias("click_ts"))
    delay = F.col("click_ts") - F.col("ts")
    return (
        impressions.join(first, "impression_id", "left")
        .withColumn("label", F.coalesce(delay.between(0, label_window_s * 1000), F.lit(False)).cast("int"))
        .drop("click_ts")
    )


def entity_features(events: DataFrame, queries: DataFrame, entity: str) -> DataFrame:
    """Rolling counts of one entity for each query row ``(impression_id, key, asof)``."""
    key = KEY_COLUMN[entity]
    tile = lambda col: F.floor(F.col(col) / TILE_MS).cast("long")  # noqa: E731
    click_ts = F.when(F.col("clk") == 1, F.col("ts"))
    ev = events.select(key, "ts", "imp", "clk", click_ts.alias("lc"), tile("ts").alias("tile"))
    q = queries.select("impression_id", key, "asof", tile("asof").alias("tile"))

    # Part 1: whole tiles before the current one.
    sums = [F.sum("imp").alias("imp"), F.sum("clk").alias("clk"), F.max("lc").alias("lc")]
    empty = (
        q.select(key, "tile")
        .distinct()
        .select(key, "tile", F.lit(0).alias("imp"), F.lit(0).alias("clk"), F.lit(None).cast("long").alias("lc"))
    )
    tiles = ev.groupBy(key, "tile").agg(*sums).unionByName(empty).groupBy(key, "tile").agg(*sums)
    by_tile = Window.partitionBy(key).orderBy("tile")
    rolled = tiles
    for name, n in WINDOWS.items():
        frame = by_tile.rangeBetween(-(n - 1), -1)
        rolled = rolled.withColumn(f"i_{name}", F.coalesce(F.sum("imp").over(frame), F.lit(0))).withColumn(
            f"c_{name}", F.coalesce(F.sum("clk").over(frame), F.lit(0))
        )
    last_n = max(WINDOWS.values())
    rolled = rolled.withColumn("lc_full", F.max("lc").over(by_tile.rangeBetween(-(last_n - 1), -1)))
    rolled = rolled.drop("imp", "clk", "lc")

    # Part 2: the current tile, strictly before the query moment.
    both = ev.select(
        key, "tile", F.col("ts").alias("at"), "imp", "clk", "lc", F.lit(None).cast("string").alias("impression_id")
    ).unionByName(
        q.select(
            key,
            "tile",
            F.col("asof").alias("at"),
            F.lit(0).alias("imp"),
            F.lit(0).alias("clk"),
            F.lit(None).cast("long").alias("lc"),
            "impression_id",
        )
    )
    before = Window.partitionBy(key, "tile").orderBy("at").rangeBetween(Window.unboundedPreceding, -1)
    part = (
        both.withColumn("i_now", F.coalesce(F.sum("imp").over(before), F.lit(0)))
        .withColumn("c_now", F.coalesce(F.sum("clk").over(before), F.lit(0)))
        .withColumn("lc_now", F.max("lc").over(before))
        .filter(F.col("impression_id").isNotNull())
    )
    cols = []
    for name in WINDOWS:
        cols.append((F.col(f"i_{name}") + F.col("i_now")).cast("int").alias(f"{entity}_imps_{name}"))
        cols.append((F.col(f"c_{name}") + F.col("c_now")).cast("int").alias(f"{entity}_clicks_{name}"))
    if entity == USER:
        last = F.greatest("lc_full", "lc_now")  # ignores nulls
        since = F.least((F.col("at") - last) / 1000.0, F.lit(CAP_S))
        cols.append(F.coalesce(since, F.lit(CAP_S)).cast("float").alias(SINCE_CLICK))
    return part.join(rolled, [key, "tile"]).select("impression_id", *cols)


def point_in_time_features(events: DataFrame, queries: DataFrame, lag_s: float) -> DataFrame:
    """Add every rolling feature to ``queries`` (which must hold impression columns)."""
    asof = queries.withColumn("asof", F.col("ts") - F.lit(int(lag_s * 1000)))
    out = queries
    for entity in ENTITIES:
        out = out.join(entity_features(events, asof, entity), "impression_id")
    return out


def read_raw(spark: SparkSession, folder: Path) -> tuple[DataFrame, DataFrame]:
    """Impressions and clicks from a raw folder."""
    return spark.read.parquet(str(folder / "impressions")), spark.read.parquet(str(folder / "clicks"))
