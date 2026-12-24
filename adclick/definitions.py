"""Feature definitions shared by batch, streaming, training and serving.

Every rolling count is a sum of one-minute tiles. Spark (batch), Spark
(streaming) and the scorer all use the constants and functions in this file,
so one feature cannot mean two different things in two places.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float32]

TILE_MS = 60_000
WINDOWS: dict[str, int] = {"5m": 5, "1h": 60, "24h": 1440}  # name -> tiles
MAX_TILES = max(WINDOWS.values())
CAP_S = MAX_TILES * 60.0  # "no click seen" is recorded as 24 hours

USER = "user"
HOT_ENTITIES = ("ad", "campaign", "publisher", "device")  # few keys, always busy
ENTITIES = (USER, *HOT_ENTITIES)
KEY_COLUMN = {e: f"{e}_id" for e in ENTITIES}

COUNT_COLUMNS = [f"{e}_{kind}_{w}" for e in ENTITIES for w in WINDOWS for kind in ("imps", "clicks")]
SINCE_CLICK = "user_secs_since_click"
RAW_FEATURES = [*COUNT_COLUMNS, SINCE_CLICK]

CATEGORICALS = ["ad_id", "campaign_id", "category_id", "publisher_id", "device_id", "geo_id"]
TIME_CATEGORICALS = ["hour"]

PRIOR_CTR = 0.06
PRIOR_WEIGHT = 20.0

USER_DENSE = [f"user_{k}_{w}" for w in WINDOWS for k in ("imps", "clicks")] + [
    "user_ctr_1h",
    "user_ctr_24h",
    SINCE_CLICK,
]
CONTEXT_DENSE = [f"{e}_ctr_{w}" for e in HOT_ENTITIES for w in ("1h", "24h")]
TIME_DENSE = ["hour_sin", "hour_cos"]

# Cumulative groups for the feature impact experiment.
FEATURE_GROUPS: dict[str, tuple[list[str], list[str]]] = {
    "base": (CATEGORICALS, []),
    "+ user history": (CATEGORICALS, USER_DENSE),
    "+ ad/campaign CTR": (CATEGORICALS, USER_DENSE + CONTEXT_DENSE),
    "+ time": (CATEGORICALS + TIME_CATEGORICALS, USER_DENSE + CONTEXT_DENSE + TIME_DENSE),
}
ALL_CATEGORICALS, ALL_DENSE = FEATURE_GROUPS["+ time"]


def smoothed_ctr(clicks: npt.ArrayLike, imps: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """CTR pulled towards the overall average when there is little data."""
    c, i = np.asarray(clicks, dtype=np.float64), np.asarray(imps, dtype=np.float64)
    return (c + PRIOR_CTR * PRIOR_WEIGHT) / (i + PRIOR_WEIGHT)


def hour_of_day(ts_ms: npt.ArrayLike) -> npt.NDArray[np.int64]:
    """UTC hour, 0 to 23."""
    return (np.asarray(ts_ms, dtype=np.int64) // 3_600_000) % 24


def dense_matrix(raw: Mapping[str, npt.ArrayLike], ts_ms: npt.ArrayLike, names: list[str]) -> FloatArray:
    """Turn raw counts into model inputs. Works for one row or millions."""
    ts = np.atleast_1d(np.asarray(ts_ms, dtype=np.int64))
    out = np.empty((len(ts), len(names)), dtype=np.float32)
    day_fraction = (ts % 86_400_000) / 86_400_000.0
    for j, name in enumerate(names):
        if name == "hour_sin":
            col = np.sin(2 * np.pi * day_fraction)
        elif name == "hour_cos":
            col = np.cos(2 * np.pi * day_fraction)
        elif "_ctr_" in name:
            entity, window = name.split("_ctr_")
            # Log scale, because the model works in log-odds.
            col = np.log(smoothed_ctr(raw[f"{entity}_clicks_{window}"], raw[f"{entity}_imps_{window}"]))
        else:
            col = np.log1p(np.asarray(raw[name], dtype=np.float64))
        out[:, j] = col
    return out


def tile_of(ts_ms: int) -> int:
    """Index of the one-minute tile holding this timestamp."""
    return ts_ms // TILE_MS


def user_features_from_tiles(tiles: Mapping[int, tuple[int, int, int]], asof_ms: int, now_ms: int) -> dict[str, float]:
    """Roll up one user's tiles: ``{tile: (imps, clicks, last_click_ms)}``.

    The window is fixed by ``asof_ms``. Tiles newer than ``now_ms`` are ignored.
    """
    k, k_now = tile_of(asof_ms), tile_of(now_ms)
    out: dict[str, float] = {}
    last_click = 0
    for name, n in WINDOWS.items():
        imps = clicks = 0
        for tile, (i, c, lc) in tiles.items():
            if k - n < tile <= k_now:
                imps += i
                clicks += c
                last_click = max(last_click, lc)
        out[f"user_imps_{name}"] = imps
        out[f"user_clicks_{name}"] = clicks
    out[SINCE_CLICK] = min(max((asof_ms - last_click) / 1000.0, 0.0), CAP_S) if last_click else CAP_S
    return out
