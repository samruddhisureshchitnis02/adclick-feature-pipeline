"""PSI, calibration and alert rules."""

from __future__ import annotations

import numpy as np

from adclick.metrics import classification_metrics, psi
from pipeline.monitor import check


def test_psi_is_small_without_drift_and_large_with_it():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 50_000)
    assert psi(a, rng.normal(0, 1, 50_000)) < 0.01
    assert psi(a, rng.normal(1, 1, 50_000)) > 0.5


def test_psi_handles_mostly_constant_counts():
    rng = np.random.default_rng(0)
    a = (rng.random(10_000) < 0.05).astype(float)
    assert psi(a, a) == 0
    assert psi(a, 1 - a) > 1


def test_perfect_calibration():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.3, 200_000)
    m = classification_metrics((rng.random(len(p)) < p).astype(int), p)
    assert m["expected_calibration_error"] < 0.005
    assert abs(m["predicted_over_actual"] - 1) < 0.03


def test_alert_rules():
    good = {"kafka_events_per_s": 1990.0, "freshness_p95_s": 8.0}
    assert check(good, 2000) == []
    assert "throughput" in check({**good, "kafka_events_per_s": 900.0}, 2000)[0]
    assert "stale" in check({**good, "freshness_p95_s": 40.0}, 2000)[0]
    assert "no feature" in check({**good, "freshness_p95_s": None}, 2000)[0]
