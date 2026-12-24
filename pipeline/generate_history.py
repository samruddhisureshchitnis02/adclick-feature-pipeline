"""Stage 1: create several days of ad events as Parquet (the offline event log)."""

from __future__ import annotations

import argparse
import shutil
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from adclick.config import DATA, RESULTS, load_settings
from adclick.io import get_logger, write_json
from adclick.world import DAY_S, WIN_RATE, AdWorld, Batch, history_ticks

log = get_logger("history")
FLUSH_TICKS = 2_000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end", type=float, default=None, help="end time in epoch seconds (default: now)")
    args = parser.parse_args()
    s = load_settings()
    end = float(int(args.end or time.time()))
    start = end - s.history_days * DAY_S
    world = AdWorld(s.seed, s.n_users, s.n_ads, s.n_campaigns, s.n_publishers, start, s.history_days * DAY_S, "history")
    bids_per_s = s.history_impressions_per_day / DAY_S / WIN_RATE

    out = DATA / "raw_history"
    shutil.rmtree(out, ignore_errors=True)
    writers: dict[str, pq.ParquetWriter] = {}
    counts = {"bids": 0, "impressions": 0, "clicks": 0}

    def flush(batches: list[Batch]) -> None:
        for name in counts:
            parts = [getattr(b, name) for b in batches]
            cols = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            if name == "impressions":  # the true probability is kept apart from the data
                truth = {"impression_id": cols["impression_id"], "true_p": np.concatenate([b.true_p for b in batches])}
                write("truth", truth)
            if name == "clicks":  # clicks after "now" have not happened yet
                keep = cols["ts"] < end * 1000
                cols = {k: v[keep] for k, v in cols.items()}
            counts[name] += len(cols["ts"])
            write(name, cols)

    def write(name: str, cols: dict) -> None:
        table = pa.table({k: pa.array(v, type=pa.string()) if v.dtype == object else v for k, v in cols.items()})
        if name not in writers:
            (out / name).mkdir(parents=True, exist_ok=True)
            writers[name] = pq.ParquetWriter(out / name / "part-0.parquet", table.schema)
        writers[name].write_table(table)

    t0, pending = time.time(), []
    for batch in history_ticks(world, end, bids_per_s, dt=10.0):
        pending.append(batch)
        if len(pending) == FLUSH_TICKS:
            flush(pending)
            pending = []
    if pending:
        flush(pending)
    for w in writers.values():
        w.close()

    info = {
        "profile": s.profile,
        "seed": s.seed,
        "start_s": start,
        "end_s": end,
        "days": s.history_days,
        "rows": counts,
        "raw_ctr": counts["clicks"] / counts["impressions"],
        "seconds": round(time.time() - t0, 1),
    }
    write_json(DATA / "world.json", info)
    write_json(RESULTS / "history.json", info)
    log.info("history written: %s", info)


if __name__ == "__main__":
    main()
