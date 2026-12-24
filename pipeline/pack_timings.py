"""Turn the stage timings written by run_all.sh into JSON."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

from adclick.io import write_json


def main() -> None:
    folder = Path(sys.argv[1])
    with (folder / "timings.csv").open(encoding="utf-8") as f:
        write_json(folder / "timings.json", {r["stage"]: int(r["seconds"]) for r in csv.DictReader(f)})


if __name__ == "__main__":
    main()
