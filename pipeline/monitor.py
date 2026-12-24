"""Stage 10: watch the live run and raise simple alerts.

Every few seconds it records events/second into Kafka, rows/second through
Spark and feature freshness, and checks them against fixed limits.
"""

from __future__ import annotations

import csv
import time

from confluent_kafka import Consumer, KafkaException, TopicPartition

from adclick import config
from adclick.config import DATA, RAW_TOPICS, RESULTS, load_settings
from adclick.io import append_jsonl, get_logger, read_jsonl

log = get_logger("monitor")
EVERY_S = 5.0
GRACE_S = 30.0
MAX_FRESHNESS_P95_S = 15.0
MIN_RATE_SHARE = 0.8
STOP_FILE = DATA / "control/stop_stream"


def check(row: dict, target_rate: float) -> list[str]:
    """Return alert messages for one sample."""
    alerts = []
    if row["kafka_events_per_s"] < MIN_RATE_SHARE * target_rate:
        alerts.append(f"throughput low: {row['kafka_events_per_s']:.0f}/s, target {target_rate:.0f}/s")
    fresh = row["freshness_p95_s"]
    if fresh is None:
        alerts.append("no feature updates yet")
    elif fresh > MAX_FRESHNESS_P95_S:
        alerts.append(f"features stale: p95 lag {fresh:.1f}s, limit {MAX_FRESHNESS_P95_S:.0f}s")
    return alerts


def total_events(consumer: Consumer) -> int:
    """Messages written to the raw topics so far."""
    total = 0
    for topic in RAW_TOPICS:
        for p in consumer.list_topics(topic, timeout=5).topics[topic].partitions:
            total += consumer.get_watermark_offsets(TopicPartition(topic, p), timeout=5)[1]
    return total


def main() -> None:
    s = load_settings()
    consumer = Consumer({"bootstrap.servers": config.KAFKA, "group.id": "monitor"})
    alerts_file = RESULTS / "alerts.jsonl"
    alerts_file.unlink(missing_ok=True)
    metrics = DATA / "live/metrics"
    last_t, last_n = time.time(), total_events(consumer)
    start: float | None = None
    fields = ["elapsed_s", "time_ms", "kafka_events_per_s", "spark_rows_per_s", "freshness_p50_s", "freshness_p95_s", "alerts"]
    with (RESULTS / "monitor_timeseries.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        while not STOP_FILE.exists():
            time.sleep(EVERY_S)
            try:
                now, n = time.time(), total_events(consumer)
            except KafkaException as exc:
                log.warning("kafka not reachable: %s", exc)
                continue
            rate, last_t, last_n = (n - last_n) / (now - last_t), now, n
            if start is None:
                if rate == 0:
                    continue
                start = now
            if now - start > s.live_seconds - EVERY_S:
                break  # the generator is about to stop, a drop is expected
            batch = (read_jsonl(metrics / "batches.jsonl") or [{}])[-1]
            progress = (read_jsonl(metrics / "progress_features.jsonl") or [{}])[-1]
            # If batches stop coming, freshness must keep growing, not freeze.
            silence = max(0.0, now - batch.get("available_ms", now * 1000) / 1000 - 2 * s.trigger_s)
            row = {
                "elapsed_s": round(now - start, 1),
                "time_ms": int(now * 1000),
                "kafka_events_per_s": round(rate, 1),
                "spark_rows_per_s": round(progress.get("processed_rows_per_s") or 0.0, 1),
                "freshness_p50_s": batch.get("freshness_p50_s"),
                "freshness_p95_s": batch["freshness_p95_s"] + silence if "freshness_p95_s" in batch else None,
            }
            alerts = check(row, s.live_events_per_second) if now - start > GRACE_S else []
            writer.writerow(row | {"alerts": len(alerts)})
            f.flush()
            for a in alerts:
                log.warning("ALERT %s", a)
                append_jsonl(alerts_file, {"elapsed_s": row["elapsed_s"], "alert": a})
    consumer.close()
    log.info("monitor finished")


if __name__ == "__main__":
    main()
