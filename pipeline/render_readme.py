"""Stage 13: fill docs/README.template.md with numbers from results/."""

from __future__ import annotations

from adclick.claims import README, render
from adclick.io import get_logger


def main() -> None:
    README.write_text(render(), encoding="utf-8", newline="\n")
    get_logger("readme").info("wrote %s", README)


if __name__ == "__main__":
    main()
