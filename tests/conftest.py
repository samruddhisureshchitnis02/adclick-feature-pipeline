"""Shared fixtures: one Spark session and a small synthetic world."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from adclick.world import AdWorld, history_ticks

START = 1_700_000_000.0
IMP_COLS = ["impression_id", "ts", "user_id", "ad_id", "campaign_id", "category_id", "publisher_id", "device_id", "geo_id"]


@pytest.fixture(scope="session")
def spark():
    from adclick.offline import spark_session

    session = spark_session("tests", cores=2, partitions=2)
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


@pytest.fixture(scope="session")
def small_world() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Three hours of dense traffic from few users, so windows fill up."""
    world = AdWorld(7, 40, 6, 3, 3, START, 3600.0, "history")
    batches = list(history_ticks(world, START + 3 * 3600, 0.35, 10.0))
    imps = pd.DataFrame({k: np.concatenate([b.impressions[k] for b in batches]) for k in batches[0].impressions})
    clicks = pd.DataFrame({k: np.concatenate([b.clicks[k] for b in batches]) for k in batches[0].clicks})
    return imps[IMP_COLS], clicks
