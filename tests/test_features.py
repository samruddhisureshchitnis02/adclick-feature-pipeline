"""Feature logic shared by batch, streaming and serving."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from adclick.definitions import (
    ALL_DENSE,
    CAP_S,
    RAW_FEATURES,
    SINCE_CLICK,
    TILE_MS,
    dense_matrix,
    smoothed_ctr,
    user_features_from_tiles,
)
from adclick.online_store import HotRing

K = 28_000_000  # some minute


def test_user_windows_and_expiry():
    tiles = {K: (1, 0, 0), K - 4: (2, 1, (K - 4) * TILE_MS + 5), K - 5: (4, 0, 0), K - 1439: (8, 0, 0), K - 1440: (99, 9, 1)}
    asof = K * TILE_MS + 30_000
    f = user_features_from_tiles(tiles, asof, asof)
    assert (f["user_imps_5m"], f["user_imps_1h"], f["user_imps_24h"]) == (3, 7, 15)
    assert f["user_clicks_24h"] == 1
    assert f[SINCE_CLICK] == pytest.approx((asof - (K - 4) * TILE_MS - 5) / 1000)


def test_unknown_user_gets_defaults():
    f = user_features_from_tiles({}, K * TILE_MS, K * TILE_MS)
    assert f["user_imps_24h"] == 0
    assert f[SINCE_CLICK] == CAP_S


def test_hot_ring_matches_direct_sum_and_forgets():
    rng = np.random.default_rng(0)
    ring, truth = HotRing({"ad": 3}), {}
    for tile in range(K, K + 3000):
        if rng.random() < 0.5:
            key, i, c = int(rng.integers(3)), int(rng.integers(9)), int(rng.integers(3))
            ring.set_tile("ad", key, tile, i, c)
            truth[key, tile] = (i, c)
    end = K + 2999
    for name, n in (("5m", 5), ("1h", 60), ("24h", 1440)):
        got = ring.rolled("ad", end)[f"imps_{name}"]
        want = [sum(v[0] for (k, t), v in truth.items() if k == key and end - n < t <= end) for key in range(3)]
        assert got.tolist() == want
    ring.set_tile("ad", 0, end, 5, 1)
    ring.set_tile("ad", 0, end, 6, 1)  # replay replaces, it does not add
    assert ring.rolled("ad", end)["imps_5m"][0] - ring.rolled("ad", end - 5)["imps_5m"][0] <= 6 + 9 * 4


def test_smoothed_ctr():
    assert smoothed_ctr(0, 0) == pytest.approx(0.06)
    assert smoothed_ctr(500, 10_000) == pytest.approx(0.05, abs=1e-3)


def test_one_row_equals_many_rows():
    """Training (table) and serving (single dict) must give the same inputs."""
    rng = np.random.default_rng(1)
    raw = pd.DataFrame({c: rng.integers(0, 50, 20) for c in RAW_FEATURES})
    ts = rng.integers(1_700_000_000_000, 1_700_086_400_000, 20)
    table = dense_matrix(raw, ts, ALL_DENSE)
    single = np.concatenate([dense_matrix(raw.iloc[i].to_dict(), int(ts[i]), ALL_DENSE) for i in range(20)])
    np.testing.assert_array_equal(table, single)
    assert np.isfinite(table).all()


def test_streaming_tiles_match_plain_count(spark, small_world, tmp_path):
    """Run the real streaming aggregation on files and compare with pandas."""
    from pipeline.stream_features import RAW_SCHEMA, tile_stream

    imps, clicks = small_world
    both = pd.concat([imps.assign(topic="impressions"), clicks.assign(topic="clicks")])
    both.to_json(tmp_path / "events.json", orient="records", lines=True)
    raw = spark.readStream.schema(f"topic string, {RAW_SCHEMA}").json(str(tmp_path))
    q = tile_stream(raw, 120).writeStream.outputMode("update").format("memory").queryName("tiles").start()
    q.processAllAvailable()
    got = spark.table("tiles").toPandas().query("entity == 'user'").set_index(["key", "tile"])
    q.stop()
    both["tile"] = both["ts"] // TILE_MS
    want = both.assign(i=both["topic"] == "impressions").groupby(["user_id", "tile"])["i"].agg(["sum", "count"])
    assert len(got) == len(want)
    assert (got["imps"].sort_index().to_numpy() == want["sum"].sort_index().to_numpy()).all()
    assert (got["clicks"].sort_index().to_numpy() == (want["count"] - want["sum"]).sort_index().to_numpy()).all()
