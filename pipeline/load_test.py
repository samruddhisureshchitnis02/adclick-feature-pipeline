"""Stage 9b: closed-loop load test of the scorer with real live impressions.

Each simulated client sends a request, waits for the answer, then sends the
next. The stream keeps running during the test, so the scorer has to share
the laptop with Kafka, Spark and the generator.
"""

from __future__ import annotations

import asyncio
import time
from collections import Counter

import aiohttp
import numpy as np
import orjson

from adclick.config import RESULTS, SCORER_URL, load_settings
from adclick.io import get_logger, write_json
from adclick.live import impression_consumer, parse
from adclick.metrics import percentiles

log = get_logger("load-test")
CLIENTS = (1, 4, 16, 64)


def collect_payloads(n: int, timeout_s: float = 30.0) -> list[dict]:
    """Recent impressions from Kafka."""
    consumer, end = impression_consumer("load"), time.time() + timeout_s
    out: list[dict] = []
    while len(out) < n and time.time() < end:
        out += [parse(m.value()) for m in consumer.consume(500, 1.0) if not m.error()]
    consumer.close()
    if not out:
        raise RuntimeError("no live impressions in Kafka, is the generator running?")
    return out[:n]


async def step(payloads: list[dict], clients: int, seconds: float) -> tuple[np.ndarray, int, float, Counter[str]]:
    """Run one concurrency level. Returns latencies in ms, errors, elapsed seconds, requests per worker."""
    latencies: list[float] = []
    errors = 0
    workers: Counter[str] = Counter()
    end = time.perf_counter() + seconds

    async def client(session: aiohttp.ClientSession, k: int) -> None:
        nonlocal errors
        i = k
        while (t0 := time.perf_counter()) < end:
            body = {**payloads[i % len(payloads)], "ts": None}
            i += clients
            async with session.post(f"{SCORER_URL}/score", json=body) as r:
                payload = await r.read()
                errors += r.status != 200
            latencies.append((time.perf_counter() - t0) * 1000)
            if r.status == 200:
                workers[orjson.loads(payload)["worker"]] += 1

    start = time.perf_counter()
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=clients)) as session:
        await asyncio.gather(*(client(session, k) for k in range(clients)))
    return np.array(latencies), errors, time.perf_counter() - start, workers


async def run(seconds: int) -> dict:
    payloads = await asyncio.to_thread(collect_payloads, 3_000)
    await step(payloads, 4, 2)  # warm up, not measured
    levels, edges = [], np.round(np.geomspace(0.5, 1000, 80), 4)
    for clients in CLIENTS:
        lat, errors, took, workers = await step(payloads, clients, seconds)
        levels.append(
            {
                "clients": clients,
                "requests": len(lat),
                "errors": errors,
                "busiest_worker_share": max(workers.values()) / sum(workers.values()),
                "requests_per_s": len(lat) / took,
                "latency_ms": percentiles(lat),
                "histogram": np.histogram(lat, edges)[0].tolist(),
            }
        )
        log.info("%d clients: %.0f req/s, %s, %d errors", clients, levels[-1]["requests_per_s"], levels[-1]["latency_ms"], errors)
    return {"seconds_per_level": seconds, "histogram_edges_ms": edges.tolist(), "levels": levels}


def main() -> None:
    result = asyncio.run(run(load_settings().load_step_seconds))
    result["total_errors"] = sum(x["errors"] for x in result["levels"])
    result["started_during_live_stream"] = True
    write_json(RESULTS / "load_test.json", result)


if __name__ == "__main__":
    main()
