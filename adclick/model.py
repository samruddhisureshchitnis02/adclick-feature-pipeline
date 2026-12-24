"""The click model, its inputs, and how it is saved and loaded."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor, nn

from adclick.definitions import dense_matrix, hour_of_day

EMBED_DIM = 8


@dataclass
class ModelSpec:
    """Everything needed to rebuild the inputs exactly as in training."""

    categoricals: list[str]
    cardinalities: list[int]
    dense: list[str]
    mean: list[float]
    std: list[float]

    def validate(self) -> None:
        """Fail early if the pieces do not line up."""
        if len(self.categoricals) != len(self.cardinalities):
            raise ValueError("each categorical needs a cardinality")
        if not len(self.dense) == len(self.mean) == len(self.std):
            raise ValueError("each dense feature needs a mean and a std")
        if any(sd <= 0 for sd in self.std):
            raise ValueError("std must be positive")


class CTRModel(nn.Module):
    """Wide and deep: a linear part plus a small network over embeddings."""

    def __init__(self, spec: ModelSpec, dropout: float = 0.1) -> None:
        super().__init__()
        spec.validate()
        self.spec = spec
        # Row 0 of each embedding is for ids never seen in training.
        self.offsets: Tensor
        sizes = [c + 1 for c in spec.cardinalities]
        self.register_buffer("offsets", torch.tensor([0, *np.cumsum(sizes)[:-1]], dtype=torch.long))
        self.register_buffer("sizes", torch.tensor(sizes, dtype=torch.long))
        self.embed = nn.Embedding(sum(sizes), EMBED_DIM)
        self.wide = nn.Embedding(sum(sizes), 1)
        nn.init.normal_(self.embed.weight, std=0.05)
        nn.init.zeros_(self.wide.weight)
        width = EMBED_DIM * len(sizes) + len(spec.dense)
        self.deep = nn.Sequential(
            nn.Linear(width, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        self.linear = nn.Linear(max(len(spec.dense), 1), 1)

    def forward(self, cats: Tensor, dense: Tensor) -> Tensor:
        """Return logits. ``cats`` holds ids shifted by one, 0 means unknown."""
        ix = cats + self.offsets
        x = torch.cat([self.embed(ix).flatten(1), dense], dim=1)
        lin_in = dense if dense.shape[1] else dense.new_zeros(len(dense), 1)
        logit: Tensor = self.deep(x) + self.linear(lin_in) + self.wide(ix).sum(dim=1)
        return logit.squeeze(1)


def categorical_matrix(columns: Mapping[str, npt.ArrayLike], ts_ms: npt.ArrayLike, spec: ModelSpec) -> npt.NDArray[np.int64]:
    """Ids shifted by one. Anything outside the known range becomes 0."""
    out = []
    for name, size in zip(spec.categoricals, spec.cardinalities, strict=True):
        raw = hour_of_day(ts_ms) if name == "hour" else columns[name]
        v = np.atleast_1d(np.asarray(raw, dtype=np.int64))
        out.append(np.where((v >= 0) & (v < size), v + 1, 0))
    return np.stack(out, axis=1)


def standardised_dense(raw: Mapping[str, npt.ArrayLike], ts_ms: npt.ArrayLike, spec: ModelSpec) -> npt.NDArray[np.float32]:
    """Dense inputs scaled with the training mean and std."""
    x = dense_matrix(raw, ts_ms, spec.dense)
    return ((x - np.asarray(spec.mean, np.float32)) / np.asarray(spec.std, np.float32)).astype(np.float32)


def save_model(model: CTRModel, folder: Path, extra: dict[str, Any]) -> None:
    """Weights in model.pt, everything else in readable model.json."""
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / "model.pt")
    (folder / "model.json").write_text(json.dumps({"spec": asdict(model.spec), **extra}, indent=2) + "\n", encoding="utf-8")


def load_model(folder: Path) -> CTRModel:
    """Load a saved model in evaluation mode."""
    spec = ModelSpec(**json.loads((folder / "model.json").read_text(encoding="utf-8"))["spec"])
    model = CTRModel(spec)
    model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model
