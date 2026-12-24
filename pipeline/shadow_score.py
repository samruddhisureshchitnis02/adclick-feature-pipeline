"""Stage 9a: score real live impressions as they happen and log what was served.

The log (prediction + exact features used) lets us later measure live accuracy
and check served features against a batch recomputation.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import aiohttp
import pandas as pd

from adclick.config import DATA, SCORER_URL, load_settings
from adclick.io import get_logger
from adclick.live import impression_consumer, parse

log = get_logger("shadow")
MAX_AGE_MS = 2_000  # older impressions are late arrivals, not live requests


async def run(seconds: int, rps: int) -> tuple[list[dict[str, Any]], int, int]:
    """Score up to ``rps`` fresh impressions per second."""
    consumer = impression_consumer("shadow")
    out: list[dict[str, Any]] = []
    errors = stale = 0

    async def one(session: aiohttp.ClientSession, imp: dict[str, Any]) -> None:
        nonlocal errors
        t0 = time.perf_counter()
        try:
            async with session.post(f"{SCORER_URL}/score", json=imp | {"return_features": True}) as r:
                r.raise_for_status()
                body = await r.json()
        except aiohttp.ClientError:
            errors += 1
            return
        out.append(
            {
                **imp,
                **body["features"],
                "p": body["click_probability"],
                "scored_ms": body["scored_ms"],
                "latency_ms": (time.perf_counter() - t0) * 1000,
            }
        )

    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=32)) as session:
        end, tasks = time.time() + seconds, set()
        budget, last = 0.0, time.time()
        while time.time() < end:
            # Spread requests over the second instead of sending them in a burst.
            now = time.time()
            budget, last = min(budget + (now - last) * rps, rps * 0.1), now
            for msg in await asyncio.to_thread(consumer.consume, 200, 0.02):
                if msg.error() or budget < 1:
                    continue
                imp = parse(msg.value())
                if time.time() * 1000 - imp["ts"] > MAX_AGE_MS:
                    stale += 1
                    continue
                budget -= 1
                task = asyncio.create_task(one(session, imp))
                tasks.add(task)
                task.add_done_callback(tasks.discard)
        await asyncio.gather(*tasks)
    consumer.close()
    return out, errors, stale


def main() -> None:
    s = load_settings()
    rows, errors, stale = asyncio.run(run(s.shadow_seconds, s.shadow_rps))
    df = pd.DataFrame(rows)
    df.to_parquet(DATA / "live/served.parquet")
    log.info("scored %d live impressions, %d errors, %d too old to score", len(df), errors, stale)


if __name__ == "__main__":
    main()
