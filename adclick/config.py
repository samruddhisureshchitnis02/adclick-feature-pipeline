"""Every tunable in one place. Two profiles: ``full`` (default) and ``smoke``."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DATA = Path(os.getenv("DATA_DIR", "/data"))
RESULTS = Path(os.getenv("RESULTS_DIR", "/results"))
MODEL_DIR = Path(os.getenv("MODEL_DIR", "/artifacts/model"))

KAFKA = os.getenv("KAFKA_BOOTSTRAP", "kafka:9092")
REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("REDIS_PORT_NUMBER", "6379"))
SCORER_URL = os.getenv("SCORER_URL", "http://scorer:8000")

TOPIC_BIDS = "bids"
TOPIC_IMPRESSIONS = "impressions"
TOPIC_CLICKS = "clicks"
TOPIC_FEATURES = "features"
RAW_TOPICS = (TOPIC_BIDS, TOPIC_IMPRESSIONS, TOPIC_CLICKS)


@dataclass(frozen=True)
class Settings:
    """Sizes and rates for one run."""

    profile: str = "full"
    seed: int = 42

    # Synthetic world
    n_users: int = 80_000
    n_ads: int = 500
    n_campaigns: int = 50
    n_publishers: int = 50

    # History written straight to Parquet
    history_days: int = 6
    history_impressions_per_day: int = 450_000

    # Live stream
    live_events_per_second: float = 2_000.0
    live_seconds: int = 720

    # Labels: a click counts only if it lands this soon after the impression
    label_window_s: int = 300

    # Training sees features as they were this long before the impression,
    # because the online store is always slightly behind.
    feature_lag_s: int = 5

    # Streaming
    trigger_s: int = 5
    watermark_s: int = 120

    # Live schedule, in seconds after the generator starts
    shadow_start_s: int = 60
    shadow_seconds: int = 330
    shadow_rps: int = 150
    load_step_seconds: int = 30


SMOKE = Settings(
    profile="smoke",
    n_users=8_000,
    history_days=3,
    history_impressions_per_day=40_000,
    live_events_per_second=500.0,
    live_seconds=220,
    label_window_s=45,
    shadow_start_s=30,
    shadow_seconds=60,
    shadow_rps=50,
    load_step_seconds=8,
)


def load_settings() -> Settings:
    """Pick the profile from the PROFILE environment variable."""
    name = os.getenv("PROFILE", "full")
    if name == "full":
        return Settings()
    if name == "smoke":
        return SMOKE
    raise ValueError(f"unknown PROFILE {name!r}, use 'full' or 'smoke'")
