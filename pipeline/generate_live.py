"""Stage 7: send bids, impressions and clicks to Kafka at a steady rate, in real time.

A click is sent when it happens, not with its impression. About 1% of events
arrive 5 to 30 seconds late and 0.05% arrive after the stream's watermark, so
late-data handling is really exercised.
"""

from __future__ import annotations

import argparse
import heapq
import time

import numpy as np
import orjson
from confluent_kafka import Producer

from adclick import config
from adclick.config import DATA, RESULTS, TOPIC_BIDS, TOPIC_CLICKS, TOPIC_IMPRESSIONS, load_settings
from adclick.io import get_logger, read_json, write_json
from adclick.world import DAY_S, EVENTS_PER_BID, AdWorld

log = get_logger("generator")
TICK_S = 0.25
KEY_FIELD = {TOPIC_BIDS: "event_id", TOPIC_IMPRESSIONS: "user_id", TOPIC_CLICKS: "user_id"}


def network_delay(rng: np.random.Generator, n: int) -> np.ndarray:
    """Seconds between an event happening and reaching Kafka."""
    delay = rng.exponential(0.05, n)
    u = rng.random(n)
    late, very_late = u < 0.01, u < 0.0005
    delay[late] = rng.uniform(5, 30, late.sum())
    delay[very_late] = rng.uniform(240, 300, very_late.sum())
    return delay


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    s = load_settings()
    parser.add_argument("--seconds", type=int, default=s.live_seconds)
    parser.add_argument("--rate", type=float, default=s.live_events_per_second)
    args = parser.parse_args()

    world_file = DATA / "world.json"
    now = time.time()
    start = read_json(world_file)["start_s"] if world_file.exists() else now - s.history_days * DAY_S
    world = AdWorld(s.seed, s.n_users, s.n_ads, s.n_campaigns, s.n_publishers, start, s.history_days * DAY_S, "live")
    bids_per_s = args.rate / EVENTS_PER_BID
    world.warm_start(now, bids_per_s)
    delays = np.random.default_rng([s.seed, 3])

    producer = Producer({"bootstrap.servers": config.KAFKA, "linger.ms": 20, "queue.buffering.max.messages": 500_000})
    queue: list[tuple[float, int, str, bytes, bytes]] = []
    sent = {TOPIC_BIDS: 0, TOPIC_IMPRESSIONS: 0, TOPIC_CLICKS: 0}
    seq, max_behind, failed = 0, 0.0, 0

    def on_delivery(err: object, _msg: object) -> None:
        nonlocal failed
        failed += err is not None

    log.info("sending %.0f events/s for %d s", args.rate, args.seconds)
    n_ticks = int(args.seconds / TICK_S)
    for i in range(n_ticks):
        t = now + i * TICK_S
        batch = world.tick(t, TICK_S, bids_per_s)
        for topic, cols in ((TOPIC_BIDS, batch.bids), (TOPIC_IMPRESSIONS, batch.impressions), (TOPIC_CLICKS, batch.clicks)):
            names = list(cols)
            send_at = cols["ts"] / 1000.0 + network_delay(delays, len(cols["ts"]))
            for at, *values in zip(send_at.tolist(), *(c.tolist() for c in cols.values()), strict=True):
                rec = dict(zip(names, values, strict=True))
                seq += 1
                heapq.heappush(queue, (at, seq, topic, str(rec[KEY_FIELD[topic]]).encode(), orjson.dumps(rec)))
        # The tick covers [t, t + TICK_S). Wait for it to end, then send what is due.
        end = t + TICK_S
        behind = time.time() - end
        max_behind = max(max_behind, behind)
        if behind < 0:
            time.sleep(-behind)
        while queue and queue[0][0] <= end:
            _, _, topic, key, payload = heapq.heappop(queue)
            producer.produce(topic, payload, key=key, on_delivery=on_delivery)
            sent[topic] += 1
        producer.poll(0)
        if (i + 1) % int(30 / TICK_S) == 0:
            log.info("%ds: %d events sent, %.0f/s", (i + 1) * TICK_S, sum(sent.values()), sum(sent.values()) / (time.time() - now))
    producer.flush(30)
    seconds = time.time() - now
    info = {
        "seconds": round(seconds, 1),
        "target_events_per_s": args.rate,
        "events_sent": sum(sent.values()),
        "by_topic": sent,
        "events_per_s": sum(sent.values()) / seconds,
        "delivery_failures": failed,
        "max_seconds_behind_schedule": round(max_behind, 3),
        "started_ms": int(now * 1000),
    }
    write_json(RESULTS / "generator.json", info)
    log.info("done: %s", info)


if __name__ == "__main__":
    main()
