"""Stage 16: click patterns in the training table, saved for the README charts."""

from __future__ import annotations

import pandas as pd

from adclick.config import DATA, RESULTS
from adclick.io import get_logger, write_json
from adclick.world import CATEGORIES, DEVICES

log = get_logger("data-summary")
SINCE_BINS = [-1, 60, 300, 900, 3600, 6 * 3600, 86_399, 1e9]
SINCE_NAMES = ["under 1 min", "1 to 5 min", "5 to 15 min", "15 to 60 min", "1 to 6 h", "6 to 24 h", "no click in 24 h"]


def main() -> None:
    cols = ["ts", "label", "category_id", "device_id", "user_secs_since_click"]
    df = pd.read_parquet(DATA / "training", columns=cols)
    df["hour"] = df["ts"] // 3_600_000 % 24
    df["since"] = pd.cut(df["user_secs_since_click"], SINCE_BINS, labels=SINCE_NAMES)
    grid = df.pivot_table(index="category_id", columns="hour", values="label", aggfunc="mean").reindex(columns=range(24))
    device = df.groupby("device_id")["label"].agg(["mean", "size"])
    since = df.groupby("since", observed=False)["label"].agg(["mean", "size"])
    result = {
        "rows": len(df),
        "overall_ctr": df["label"].mean(),
        "categories": [CATEGORIES[i] for i in grid.index],
        "ctr_by_category_and_hour": grid.to_numpy(),
        "by_device": [{"name": DEVICES[i], "ctr": r["mean"], "rows": int(r["size"])} for i, r in device.iterrows()],
        "by_time_since_click": [{"name": str(i), "ctr": r["mean"], "rows": int(r["size"])} for i, r in since.iterrows()],
    }
    write_json(RESULTS / "data_summary.json", result)
    log.info("devices %s, since click %s", result["by_device"], result["by_time_since_click"])


if __name__ == "__main__":
    main()
