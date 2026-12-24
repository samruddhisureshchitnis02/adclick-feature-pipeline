"""Stage 9c: keep requests coming while scripts/failover.sh kills one scorer.

Counts failed requests and which scorers answered, second by second.
"""

from __future__ import annotations

import asyncio
import time
from collections import Counter

import aiohttp

from adclick.config import DATA, RESULTS, SCORER_URL
from adclick.io import get_logger, write_json
from pipeline.load_test import collect_payloads

log = get_logger("failover")
SECONDS = 40
CLIENTS = 8
STARTED = DATA / "control/failover_started"


async def run(payloads: list[dict]) -> dict:
    """Closed-loop load. A failure is any error or any status other than 200."""
    by_second: dict[int, Counter[str]] = {}
    failures: Counter[str] = Counter()
    start = time.time()

    async def client(session: aiohttp.ClientSession, k: int) -> None:
        while (elapsed := time.time() - start) < SECONDS:
            k += CLIENTS
            try:
                async with session.post(f"{SCORER_URL}/score", json={**payloads[k % len(payloads)], "ts": None}) as r:
                    if r.status == 200:
                        by_second.setdefault(int(elapsed), Counter())[(await r.json())["worker"]] += 1
                    else:
                        failures[str(r.status)] += 1
            except aiohttp.ClientError as exc:
                failures[type(exc).__name__] += 1

    async with aiohttp.ClientSession() as session:
        await asyncio.gather(*(client(session, k) for k in range(CLIENTS)))
    totals = sum(by_second.values(), Counter())
    return {
        "seconds": SECONDS,
        "clients": CLIENTS,
        "requests_ok": sum(totals.values()),
        "requests_failed": sum(failures.values()),
        "failures": failures,
        "scorers_seen": len(totals),
        "scorers_at_start": len(by_second[0]),
        "fewest_scorers_in_a_second": min(len(c) for c in by_second.values()),
        "scorers_at_end": len(by_second[max(by_second)]),
    }


def main() -> None:
    payloads = collect_payloads(1_000)
    STARTED.touch()
    result = asyncio.run(run(payloads))
    write_json(RESULTS / "failover.json", result)
    log.info("failover: %s", result)


if __name__ == "__main__":
    main()
