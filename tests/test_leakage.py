"""No information from the future may reach a training feature."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from adclick.definitions import RAW_FEATURES
from adclick.offline import add_labels, as_events, point_in_time_features
from pipeline.audit_leakage import RawIndex, mismatch

LAG_S = 10


def compute(spark, imps: pd.DataFrame, clicks: pd.DataFrame, queries: pd.DataFrame, lag_s: float = LAG_S) -> pd.DataFrame:
    events = as_events(spark.createDataFrame(imps), spark.createDataFrame(clicks))
    out = point_in_time_features(events, spark.createDataFrame(queries), lag_s).toPandas()
    return out.sort_values("impression_id").reset_index(drop=True)


@pytest.fixture(scope="module")
def baseline(spark, small_world):
    imps, clicks = small_world
    return compute(spark, imps, clicks, imps)


def test_matches_plain_python_recount(baseline, small_world):
    imps, clicks = small_world
    index = RawIndex(imps, clicks)
    expected = pd.DataFrame([index.features(r, r["ts"] - LAG_S * 1000) for _, r in baseline.iterrows()])
    assert len(baseline) == len(imps)
    assert mismatch(baseline, expected).sum() == 0
    assert baseline["user_clicks_24h"].max() > 0  # the test data is not trivially empty


def test_changing_the_future_changes_nothing(spark, baseline, small_world):
    """Delete every event after a cut-off and add fake ones. Earlier rows must not move."""
    imps, clicks = small_world
    cut = int(imps["ts"].quantile(0.6))
    fake = clicks.sample(200, replace=True, random_state=0).assign(ts=cut + 1)
    past = imps[imps["ts"] <= cut]
    changed = compute(spark, past, pd.concat([clicks[clicks["ts"] <= cut], fake]), past)
    before = baseline[baseline["ts"] <= cut].sort_values("impression_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(before[RAW_FEATURES], changed[RAW_FEATURES])


def test_an_impressions_own_click_is_not_in_its_features(spark, baseline, small_world):
    imps, clicks = small_world
    target = clicks.iloc[len(clicks) // 2]["impression_id"]
    without = compute(spark, imps, clicks[clicks["impression_id"] != target], imps[imps["impression_id"] == target])
    row = baseline[baseline["impression_id"] == target].reset_index(drop=True)
    pd.testing.assert_frame_equal(row[RAW_FEATURES], without[RAW_FEATURES])


def test_the_check_catches_a_leaky_pipeline(spark, baseline, small_world):
    """Control: a negative lag reads the future, and the recount must notice."""
    imps, clicks = small_world
    leaky = compute(spark, imps, clicks, imps, lag_s=-120)
    assert mismatch(leaky, baseline).max() > 0.1


def test_event_at_the_cutoff_is_excluded(spark):
    base = {"user_id": 1, "ad_id": 1, "campaign_id": 1, "publisher_id": 1, "device_id": 1}
    t = 1_700_000_100_000
    imps = pd.DataFrame(
        [
            {"impression_id": "at", "ts": t - LAG_S * 1000, **base},
            {"impression_id": "before", "ts": t - LAG_S * 1000 - 1, **base},
            {"impression_id": "query", "ts": t, **base},
        ]
    )
    clicks = pd.DataFrame([{"impression_id": "x", "ts": t - 3 * 86_400_000, **base}])
    row = compute(spark, imps, clicks, imps[imps["impression_id"] == "query"]).iloc[0]
    assert row["user_imps_5m"] == 1
    assert row["user_clicks_24h"] == 0


def test_label_window(spark):
    imps = pd.DataFrame({"impression_id": ["in", "late", "none"], "ts": [1000, 1000, 1000]})
    clicks = pd.DataFrame({"impression_id": ["in", "late"], "ts": [1000 + 300_000, 1000 + 300_001]})
    out = add_labels(spark.createDataFrame(imps), spark.createDataFrame(clicks), 300).toPandas()
    assert dict(zip(out["impression_id"], out["label"], strict=True)) == {"in": 1, "late": 0, "none": 0}


def test_time_split_is_ordered_with_gaps():
    from adclick.config import Settings
    from adclick.training import time_split

    s = Settings()
    rows = pd.DataFrame({"ts": np.arange(0, 5 * 86_400_000, 60_000)})
    split = time_split(rows.sample(frac=1, random_state=0), s)
    gap = s.label_window_s * 1000
    assert split.train["ts"].max() + gap <= split.val["ts"].min()
    assert split.val["ts"].max() + gap <= split.test["ts"].min()
    assert split.test["ts"].max() == rows["ts"].max()
