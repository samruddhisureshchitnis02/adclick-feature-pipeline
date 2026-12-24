"""Model input schema, saving, and the scoring endpoint."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from adclick.definitions import ALL_CATEGORICALS, ALL_DENSE, RAW_FEATURES
from adclick.model import CTRModel, ModelSpec, categorical_matrix, load_model, save_model

SIZES = [500, 50, 10, 50, 4, 20, 24]
IMPRESSION = {
    "impression_id": "x",
    "ts": 1_700_000_000_000,
    "user_id": 1,
    "ad_id": 2,
    "campaign_id": 3,
    "category_id": 4,
    "publisher_id": 5,
    "device_id": 1,
    "geo_id": 6,
}


@pytest.fixture
def spec() -> ModelSpec:
    return ModelSpec(ALL_CATEGORICALS, SIZES, ALL_DENSE, [0.0] * len(ALL_DENSE), [1.0] * len(ALL_DENSE))


def test_schema_mismatch_is_rejected(spec):
    spec.mean = spec.mean[:-1]
    with pytest.raises(ValueError, match="mean and a std"):
        CTRModel(spec)


def test_unknown_ids_map_to_zero(spec):
    row = {**IMPRESSION, "ad_id": 500, "geo_id": -1}
    cats = categorical_matrix(row, IMPRESSION["ts"], spec)[0]
    assert cats[ALL_CATEGORICALS.index("ad_id")] == 0
    assert cats[ALL_CATEGORICALS.index("geo_id")] == 0
    assert cats[ALL_CATEGORICALS.index("campaign_id")] == 4
    assert cats[ALL_CATEGORICALS.index("hour")] == 22 + 1


def test_save_and_load_give_same_output(spec, tmp_path):
    model = CTRModel(spec).eval()
    save_model(model, tmp_path, {})
    cats = torch.tensor([[1] * len(SIZES), SIZES])
    dense = torch.randn(2, len(ALL_DENSE))
    torch.testing.assert_close(model(cats, dense), load_model(tmp_path)(cats, dense))


def test_score_endpoint(spec, tmp_path, monkeypatch):
    from serving import app as serving

    save_model(CTRModel(spec), tmp_path, {})

    class FakeRedis:
        async def aclose(self) -> None: ...

        async def ping(self) -> bool:
            return True

    async def fake_features(*_args: object) -> dict[str, float]:
        return dict.fromkeys(RAW_FEATURES, 1.0)

    monkeypatch.setattr(serving, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(serving, "connect_async", FakeRedis)
    monkeypatch.setattr(serving, "fetch_raw_features", fake_features)
    with TestClient(serving.app) as client:
        assert client.get("/health").json() == {"ok": True}
        body = client.post("/score", json=IMPRESSION | {"return_features": True}).json()
        assert 0 < body["click_probability"] < 1
        assert set(body["features"]) == set(RAW_FEATURES)
        assert client.post("/score", json={**IMPRESSION, "user_id": -5}).status_code == 422
        assert client.post("/score", json={"user_id": 1}).status_code == 422


def test_live_rate_does_not_sag():
    """Regression: sessions were lost when a busy user was drawn twice."""
    from adclick.world import AdWorld

    w = AdWorld(3, 8_000, 50, 5, 5, 1.7e9, 3600.0, "live")
    w.warm_start(1.7e9, 150.0)
    bids = [len(w.tick(1.7e9 + i, 1.0, 150.0).bids["ts"]) for i in range(400)]
    assert np.mean(bids[300:]) == pytest.approx(150, rel=0.08)


def test_world_is_reproducible_and_ctr_is_sane(small_world):
    from adclick.world import AdWorld, history_ticks

    def run() -> list[np.ndarray]:
        w = AdWorld(3, 200, 10, 4, 4, 1.7e9, 3600.0, "history")
        return [b.impressions["ts"] for b in history_ticks(w, 1.7e9 + 3600, 2.0, 10.0)]

    assert np.array_equal(np.concatenate(run()), np.concatenate(run()))
    imps, clicks = small_world
    assert 0.01 < len(clicks) / len(imps) < 0.3
