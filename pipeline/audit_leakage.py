"""Stage 3: prove on the real training table that no future data got in.

Takes a random sample of rows, recomputes every feature in plain Python from
raw events that happened strictly before the feature cut-off, and compares.
As a control it repeats the check with a cut-off that wrongly includes the
minutes after the impression. That version must NOT match.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from adclick.config import DATA, RESULTS, load_settings
from adclick.definitions import CAP_S, ENTITIES, KEY_COLUMN, RAW_FEATURES, SINCE_CLICK, TILE_MS, WINDOWS
from adclick.io import get_logger, write_json

log = get_logger("leakage-audit")
SAMPLE = 400


class RawIndex:
    """Sorted event times per key, for direct recounting."""

    def __init__(self, impressions: pd.DataFrame, clicks: pd.DataFrame) -> None:
        self.times = {
            (e, kind): {k: np.sort(g.to_numpy()) for k, g in df.groupby(KEY_COLUMN[e])["ts"]}
            for e in ENTITIES
            for kind, df in (("imps", impressions), ("clicks", clicks))
        }

    def features(self, row: pd.Series, asof: int, window_from: int | None = None) -> dict[str, float]:
        """Count events in each window with ``ts < asof``."""
        k = (asof if window_from is None else window_from) // TILE_MS
        out: dict[str, float] = {}
        none = np.empty(0, dtype=np.int64)
        for (e, kind), index in self.times.items():
            t = index.get(row[KEY_COLUMN[e]], none)
            hi = np.searchsorted(t, asof, side="left")
            for w, n in WINDOWS.items():
                out[f"{e}_{kind}_{w}"] = float(hi - np.searchsorted(t, (k - n + 1) * TILE_MS, side="left"))
            if e == "user" and kind == "clicks":
                recent = hi > 0 and t[hi - 1] >= (k - max(WINDOWS.values()) + 1) * TILE_MS
                out[SINCE_CLICK] = min((asof - t[hi - 1]) / 1000.0, CAP_S) if recent else CAP_S
        return out


def mismatch(actual: pd.DataFrame, expected: pd.DataFrame) -> pd.Series:
    """Share of rows that differ, per feature."""
    return (~np.isclose(actual[RAW_FEATURES], expected[RAW_FEATURES], atol=0.01, rtol=1e-4)).mean(axis=0)


def main() -> None:
    s = load_settings()
    cols = ["ts", *KEY_COLUMN.values()]
    imps = pd.read_parquet(DATA / "raw_history/impressions", columns=cols)
    clicks = pd.read_parquet(DATA / "raw_history/clicks", columns=cols)
    table = ds.dataset(DATA / "training").to_table()
    pick = np.random.default_rng(s.seed).choice(len(table), min(SAMPLE, len(table)), replace=False)
    rows = table.take(np.sort(pick)).to_pandas()

    index = RawIndex(imps, clicks)
    asof = rows["ts"] - s.feature_lag_s * 1000
    honest = pd.DataFrame([index.features(r, a) for (_, r), a in zip(rows.iterrows(), asof, strict=True)])
    # Control: same windows, but let in events up to the end of the label window.
    leak_to = rows["ts"] + s.label_window_s * 1000
    leaky = pd.DataFrame([index.features(r, b, a) for (_, r), a, b in zip(rows.iterrows(), asof, leak_to, strict=True)])
    bad, control = mismatch(rows, honest), mismatch(rows, leaky)
    clicked = rows["label"] == 1
    result = {
        "rows_checked": len(rows),
        "features_checked": len(RAW_FEATURES),
        "values_checked": len(rows) * len(RAW_FEATURES),
        "values_mismatched": int(round(bad.sum() * len(rows))) if len(rows) else 0,
        "control_rows_with_label_leak": int(clicked.sum()),
        "control_detected_share": float((leaky.loc[clicked, "user_clicks_5m"] > rows.loc[clicked, "user_clicks_5m"]).mean()),
        "control_mean_mismatch_share": float(np.mean(control)),
        "passed": bool(bad.sum() == 0 and np.mean(control) > 0.1),
    }
    write_json(RESULTS / "leakage_audit.json", result)
    log.info("audit: %s", result)
    if not result["passed"]:
        log.error("leakage audit failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
