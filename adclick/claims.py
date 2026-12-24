"""Links README numbers to results files.

The README is rendered from docs/README.template.md. A placeholder such as
``{{ model_metrics.json : deep.auc : .3f }}`` names the file, the path inside
it and the format. ``config`` instead of a file name reads the settings.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from adclick.config import Settings
from adclick.io import read_json

TEMPLATE = Path("docs/README.template.md")
README = Path("README.md")
RESULTS = Path("results")
PLACEHOLDER = re.compile(r"\{\{\s*([\w.]+)\s*:\s*([\w.+/ -]+?)\s*:\s*([^}\s]+)\s*\}\}")
SCALES: dict[str, Callable[[float], float]] = {
    "pct": lambda v: v * 100,
    "k": lambda v: v / 1e3,
    "M": lambda v: v / 1e6,
    "min": lambda v: v / 60,
}


@dataclass
class Claim:
    """One number in the README and where it comes from."""

    source: str
    path: str
    fmt: str

    def render(self) -> str:
        """Current value from the source, formatted for the README."""
        value: Any = asdict(Settings()) if self.source == "config" else read_json(RESULTS / self.source)
        for part in self.path.split("."):
            value = value[int(part)] if isinstance(value, list) else value[part]
        scale, _, fmt = self.fmt.rpartition("|")
        if scale:
            value = SCALES[scale](value)
        return format(value, fmt)


def split_template(text: str) -> list[str | Claim]:
    """Literal text and claims, in order."""
    out: list[str | Claim] = []
    pos = 0
    for m in PLACEHOLDER.finditer(text):
        out += [text[pos : m.start()], Claim(*m.groups())]
        pos = m.end()
    out.append(text[pos:])
    return out


def render() -> str:
    """The full README text."""
    parts = split_template(TEMPLATE.read_text(encoding="utf-8"))
    return "".join(p if isinstance(p, str) else p.render() for p in parts)
