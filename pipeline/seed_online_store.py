"""Stage 5: load the last 24 hours of history into Redis before going live.

A new stream job knows nothing about yesterday. Teams normally backfill the
online store from the offline log, and this does the same.
"""

from __future__ import annotations

import time
from typing import cast

import numpy as np
import pandas as pd

from adclick.config import DATA, RESULTS, load_settings
from adclick.definitions import ENTITIES, KEY_COLUMN, MAX_TILES, TILE_MS, USER
from adclick.io import get_logger, write_json
from adclick.online_store import connect, write_tiles

log = get_logger("seed")


def main() -> None:
    load_settings()
    t0 = time.time()
    since = int((time.time() // 60 - MAX_TILES) * TILE_MS)
    frames = []
    for name, is_click in (("impressions", 0), ("clicks", 1)):
        df = pd.read_parquet(DATA / "raw_history" / name, columns=["ts", *KEY_COLUMN.values()], filters=[("ts", ">=", since)])
        frames.append(df.assign(imp=1 - is_click, clk=is_click, lc=np.where(is_click, df["ts"], 0)))
    events = pd.concat(frames, ignore_index=True)
    events["tile"] = events["ts"] // TILE_MS

    client = connect()
    client.flushdb()
    counts = {}
    for e in ENTITIES:
        g = events.groupby([KEY_COLUMN[e], "tile"], as_index=False).agg({"imp": "sum", "clk": "sum", "lc": "max"})
        prefix = "u:" if e == USER else f"t:{e}:"
        counts[e] = write_tiles(client, prefix, g.itertuples(index=False, name=None))
    info = {
        "tiles_written": counts,
        "seconds": round(time.time() - t0, 1),
        "redis_used_mb": round(cast(dict, client.info("memory"))["used_memory"] / 1e6, 1),
    }
    write_json(RESULTS / "online_seed.json", info)
    log.info("seeded: %s", info)


if __name__ == "__main__":
    main()
