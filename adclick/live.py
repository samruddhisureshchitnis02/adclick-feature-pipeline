"""Helpers for reading live impressions from Kafka."""

from __future__ import annotations

import time
from typing import Any

import orjson
from confluent_kafka import Consumer

from adclick import config

FIELDS = ("impression_id", "ts", "user_id", "ad_id", "campaign_id", "category_id", "publisher_id", "device_id", "geo_id")


def impression_consumer(group: str) -> Consumer:
    """Consumer that starts at the newest impressions."""
    c = Consumer(
        {
            "bootstrap.servers": config.KAFKA,
            "group.id": f"{group}-{time.time_ns()}",
            "auto.offset.reset": "latest",
            "enable.auto.commit": False,
        }
    )
    c.subscribe([config.TOPIC_IMPRESSIONS])
    return c


def parse(payload: bytes) -> dict[str, Any]:
    """Keep only what a real request would contain."""
    rec = orjson.loads(payload)
    return {k: rec[k] for k in FIELDS}
