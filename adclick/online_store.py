"""Redis layout and access.

``u:{id}``          hash, field = tile index, value = "imps,clicks,last_click_ms"
``h:{entity}:{id}`` hash, ready-made rolling counts for ads, campaigns, etc.
``t:{entity}:{id}`` hash of tiles for the same, so the stream job can restart

Tile writes replace the whole tile total, so replaying a batch is harmless.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import redis
import redis.asyncio as aioredis

from adclick import config
from adclick.definitions import (
    HOT_ENTITIES,
    KEY_COLUMN,
    MAX_TILES,
    WINDOWS,
    user_features_from_tiles,
)

TILE_TTL_S = (MAX_TILES + 10) * 60
TileRow = tuple[int, int, int, int, int]  # key, tile, imps, clicks, last_click_ms


def connect() -> redis.Redis:
    """Blocking client for jobs."""
    return redis.Redis(host=config.REDIS_HOST, port=config.REDIS_PORT, decode_responses=True)


def connect_async() -> aioredis.Redis:
    """Async client for the scorer."""
    return aioredis.Redis(host=config.REDIS_HOST, port=config.REDIS_PORT, decode_responses=True, max_connections=64)


def write_tiles(client: redis.Redis, prefix: str, rows: Iterable[TileRow], chunk: int = 5000) -> int:
    """Upsert tiles and let each one expire on its own after 24 hours."""
    pipe = client.pipeline(transaction=False)
    n = 0
    for key, tile, imps, clicks, last_click in rows:
        name = f"{prefix}{key}"
        pipe.hset(name, str(tile), f"{imps},{clicks},{last_click}")
        expire_at = (tile * 60) + TILE_TTL_S
        pipe.execute_command("HEXPIREAT", name, expire_at, "FIELDS", 1, str(tile))
        n += 1
        if n % chunk == 0:
            pipe.execute()
    pipe.execute()
    return n


def parse_tiles(raw: Mapping[str, str]) -> dict[int, tuple[int, int, int]]:
    """Decode a tile hash."""
    out = {}
    for field, value in raw.items():
        i, c, lc = value.split(",")
        out[int(field)] = (int(i), int(c), int(lc))
    return out


class HotRing:
    """The last 24 hours of tiles for a small set of busy keys, held in memory."""

    def __init__(self, sizes: Mapping[str, int]) -> None:
        self.imps = {e: np.zeros((n, MAX_TILES), dtype=np.int64) for e, n in sizes.items()}
        self.clicks = {e: np.zeros((n, MAX_TILES), dtype=np.int64) for e, n in sizes.items()}
        self.slot_tile = np.full(MAX_TILES, -1, dtype=np.int64)

    def set_tile(self, entity: str, key: int, tile: int, imps: int, clicks: int) -> None:
        """Replace one tile's totals. Tiles older than the slot's current one are ignored."""
        slot = tile % MAX_TILES
        if tile > self.slot_tile[slot]:
            for grid in (*self.imps.values(), *self.clicks.values()):
                grid[:, slot] = 0
            self.slot_tile[slot] = tile
        elif tile < self.slot_tile[slot]:
            return
        self.imps[entity][key, slot] = imps
        self.clicks[entity][key, slot] = clicks

    def rolled(self, entity: str, asof_tile: int) -> dict[str, npt.NDArray[np.int64]]:
        """Rolling sums for every key, window ending at ``asof_tile`` (inclusive)."""
        out = {}
        for name, n in WINDOWS.items():
            live = (self.slot_tile > asof_tile - n) & (self.slot_tile >= 0)
            out[f"imps_{name}"] = self.imps[entity][:, live].sum(axis=1)
            out[f"clicks_{name}"] = self.clicks[entity][:, live].sum(axis=1)
        return out

    def load(self, client: redis.Redis) -> int:
        """Rebuild from Redis after a restart or a seed."""
        n = 0
        for entity in self.imps:
            for key in range(len(self.imps[entity])):
                for tile, (i, c, _) in sorted(parse_tiles(cast(dict[str, str], client.hgetall(f"t:{entity}:{key}"))).items()):
                    self.set_tile(entity, key, tile, i, c)
                    n += 1
        return n

    def publish(self, client: redis.Redis, asof_tile: int) -> int:
        """Write ready-made rolling counts for every key."""
        pipe = client.pipeline(transaction=False)
        n = 0
        for entity in self.imps:
            cols = self.rolled(entity, asof_tile)
            for key in range(len(self.imps[entity])):
                pipe.hset(f"h:{entity}:{key}", mapping={c: int(v[key]) for c, v in cols.items()})
                n += 1
        pipe.execute()
        return n


async def fetch_raw_features(client: aioredis.Redis, impression: Mapping[str, Any], asof_ms: int, now_ms: int) -> dict[str, float]:
    """All raw features for one impression, in a single Redis round trip."""
    pipe = client.pipeline(transaction=False)
    pipe.hgetall(f"u:{impression['user_id']}")
    for e in HOT_ENTITIES:
        pipe.hgetall(f"h:{e}:{impression[KEY_COLUMN[e]]}")
    user, *hot = await pipe.execute()
    out = user_features_from_tiles(parse_tiles(user), asof_ms, now_ms)
    for e, values in zip(HOT_ENTITIES, hot, strict=True):
        for w in WINDOWS:
            for kind in ("imps", "clicks"):
                out[f"{e}_{kind}_{w}"] = float(values.get(f"{kind}_{w}", 0))
    return out
