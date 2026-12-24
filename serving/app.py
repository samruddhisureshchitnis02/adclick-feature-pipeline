"""Stage 8: real-time scoring. Impression in, click probability out."""

from __future__ import annotations

import os
import socket
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import torch
from fastapi import FastAPI, Request
from fastapi.responses import ORJSONResponse
from pydantic import BaseModel, Field

from adclick.config import MODEL_DIR, load_settings
from adclick.model import CTRModel, categorical_matrix, load_model, standardised_dense
from adclick.online_store import connect_async, fetch_raw_features

WORKER = f"{socket.gethostname()}:{os.getpid()}"  # lets the load test see who answered


class Impression(BaseModel):
    """What the ad server knows at request time."""

    user_id: int = Field(ge=0)
    ad_id: int = Field(ge=0)
    campaign_id: int = Field(ge=0)
    category_id: int = Field(ge=0)
    publisher_id: int = Field(ge=0)
    device_id: int = Field(ge=0)
    geo_id: int = Field(ge=0)
    impression_id: str = ""
    ts: int | None = Field(default=None, description="event time in epoch ms, default now")
    return_features: bool = False


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model once per worker."""
    torch.set_num_threads(1)
    app.state.model = load_model(MODEL_DIR)
    app.state.redis = connect_async()
    app.state.lag_ms = load_settings().feature_lag_s * 1000
    yield
    await app.state.redis.aclose()


app = FastAPI(title="adclick scorer", lifespan=lifespan, default_response_class=ORJSONResponse)


def run_model(model: CTRModel, imp: dict[str, Any], raw: dict[str, float], ts: int) -> float:
    """Same input code as training, for one row."""
    cats = categorical_matrix(imp, ts, model.spec)
    dense = standardised_dense(raw, ts, model.spec)
    with torch.inference_mode():
        return float(torch.sigmoid(model(torch.from_numpy(cats), torch.from_numpy(dense)))[0])


@app.get("/health")
async def health(request: Request) -> dict[str, bool]:
    """Ready when the model is loaded and Redis answers."""
    return {"ok": bool(await request.app.state.redis.ping())}


@app.post("/score")
async def score(imp: Impression, request: Request) -> ORJSONResponse:
    """Look up features, run the model, return the probability."""
    t0 = time.perf_counter()
    state = request.app.state
    now = int(time.time() * 1000)
    ts = imp.ts or now
    row = imp.model_dump()
    raw = await fetch_raw_features(state.redis, row, ts - state.lag_ms, now)
    t1 = time.perf_counter()
    p = run_model(state.model, row, raw, ts)
    body: dict[str, Any] = {
        "impression_id": imp.impression_id,
        "click_probability": p,
        "worker": WORKER,
        "feature_ms": round((t1 - t0) * 1000, 3),
        "model_ms": round((time.perf_counter() - t1) * 1000, 3),
    }
    if imp.return_features:
        body |= {"features": raw, "scored_ms": now}
    return ORJSONResponse(body)
