"""The synthetic ad world: who clicks on what, and why.

One simulator drives both the history (coarse ticks, thin traffic) and the live
stream (fine ticks, heavy traffic), so both follow the same click rules.

The click probability depends on things a feature pipeline can learn:
stable user and ad effects, slow drift in ad quality, hour of day by category,
device, and short-lived user momentum (a recent click) and fatigue.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[Any]

DEVICES = ("mobile", "desktop", "tablet", "ctv")
CATEGORIES = (
    "retail",
    "travel",
    "gaming",
    "finance",
    "food",
    "auto",
    "health",
    "streaming",
    "education",
    "sports",
)
N_GEOS = 20

DAY_S = 86_400.0
WIN_RATE = 0.5
BIDS_PER_SESSION = 16.0
BID_GAP_S = 20.0
MOMENTUM_S = 600.0
EVENTS_PER_BID = 1.0 + WIN_RATE * 1.07  # bid + impression + about 7% clicks


@dataclass
class Batch:
    """Column arrays for one tick. Timestamps are epoch milliseconds."""

    bids: dict[str, Array]
    impressions: dict[str, Array]
    clicks: dict[str, Array]
    true_p: Array


class AdWorld:
    """Vectorised simulator. Everything follows from ``seed`` and ``start_s``."""

    def __init__(
        self,
        seed: int,
        n_users: int,
        n_ads: int,
        n_campaigns: int,
        n_publishers: int,
        start_s: float,
        launch_span_s: float,
        stream: str,
    ) -> None:
        # Fixed traits come from the seed alone, so history and live share them.
        r = np.random.default_rng(seed)
        self.n_users = n_users
        self.start_s = start_s
        self.user_propensity = r.normal(0, 0.9, n_users)
        self.user_taste = r.normal(0, 0.45, (n_users, 3))
        self.user_device = r.choice(len(DEVICES), n_users, p=[0.6, 0.25, 0.08, 0.07])
        self.user_geo = r.choice(N_GEOS, n_users, p=_zipf(N_GEOS, 0.8))
        activity = r.lognormal(0, 1.0, n_users)
        self.user_cdf = np.cumsum(activity / activity.sum())

        self.campaign_category = r.integers(0, len(CATEGORIES), n_campaigns)
        self.campaign_effect = r.normal(0, 0.3, n_campaigns)
        self.ad_campaign = r.integers(0, n_campaigns, n_ads)
        self.ad_category = self.campaign_category[self.ad_campaign]
        self.ad_effect = r.normal(0, 0.45, n_ads)
        self.ad_drift_amp = r.uniform(0.2, 0.8, n_ads)
        self.ad_drift_period = r.uniform(1.0, 4.0, n_ads) * DAY_S
        self.ad_drift_phase = r.uniform(0, 2 * np.pi, n_ads)
        self.ad_weight = r.permutation(_zipf(n_ads, 0.7))
        # A fifth of the ads launch part-way through, so ad ids alone go stale.
        late = r.random(n_ads) < 0.2
        self.ad_launch = start_s + np.where(late, r.uniform(0, launch_span_s, n_ads), 0.0)

        self.publisher_weight = _zipf(n_publishers, 0.8)
        self.publisher_effect = r.normal(0, 0.3, n_publishers)
        self.category_taste = r.normal(0, 0.8, (len(CATEGORIES), 3))
        self.category_peak = r.uniform(0, 24, len(CATEGORIES))
        self.device_effect = np.array([0.15, -0.05, 0.0, -0.9])
        self.geo_effect = r.normal(0, 0.15, N_GEOS)

        # Moving parts.
        self.rng = np.random.default_rng([seed, 1 if stream == "history" else 2])
        self.next_bid = np.full(n_users, np.inf)
        self.last_click = np.full(n_users, -np.inf)
        self.session_imps = np.zeros(n_users, dtype=np.int32)
        self.prefix = "h" if stream == "history" else "l"
        self.counter = 0

    def hour_multiplier(self, t: float) -> float:
        """Traffic over the day: quiet at 04:00 UTC, busy at 16:00 UTC."""
        return float(1.0 - 0.5 * np.cos(2 * np.pi * (t / 3600.0 - 4.0) / 24.0))

    def warm_start(self, t: float, bids_per_s: float) -> None:
        """Start with the number of open sessions expected at steady state."""
        n = min(int(bids_per_s * BID_GAP_S), int(self.n_users * 0.8))
        weights = np.diff(self.user_cdf, prepend=0.0)
        users = self.rng.choice(self.n_users, n, replace=False, p=weights / weights.sum())
        self.next_bid[users] = t + self.rng.exponential(BID_GAP_S, n)

    def click_logit(self, t: Array, user: Array, ad: Array, publisher: Array, device: Array, geo: Array) -> Array:
        """The true rule. Nothing downstream may read this."""
        cat = self.ad_category[ad]
        hour = (t / 3600.0) % 24.0
        drift = self.ad_drift_amp[ad] * np.sin(2 * np.pi * t / self.ad_drift_period[ad] + self.ad_drift_phase[ad])
        momentum = 1.3 * np.exp(-(t - self.last_click[user]) / MOMENTUM_S)
        fatigue = 0.07 * np.minimum(self.session_imps[user], 12)
        return (
            -3.35
            + self.user_propensity[user]
            + (self.user_taste[user] * self.category_taste[cat]).sum(axis=1)
            + self.ad_effect[ad]
            + drift
            + self.campaign_effect[self.ad_campaign[ad]]
            + self.publisher_effect[publisher]
            + self.device_effect[device]
            + self.geo_effect[geo]
            + 0.55 * np.cos(2 * np.pi * (hour - self.category_peak[cat]) / 24.0)
            + momentum
            - fatigue
        )

    def tick(self, t: float, dt: float, bids_per_s: float) -> Batch:
        """Advance from ``t`` to ``t + dt`` seconds and return the events created."""
        rng = self.rng
        self._start_sessions(t, dt, bids_per_s)
        user = np.flatnonzero(self.next_bid < t + dt)
        user = user[np.argsort(self.next_bid[user])]
        ts = np.maximum(self.next_bid[user], t)
        n = len(user)

        live_ads = self.ad_weight * (self.ad_launch <= t)
        ad = np.searchsorted(np.cumsum(live_ads / live_ads.sum()), rng.random(n))
        ad = np.minimum(ad, len(self.ad_weight) - 1)
        pub = np.searchsorted(np.cumsum(self.publisher_weight), rng.random(n))
        pub = np.minimum(pub, len(self.publisher_weight) - 1)
        device, geo = self.user_device[user], self.user_geo[user]
        price = np.round(rng.lognormal(0.3, 0.5, n), 3)
        won = rng.random(n) < WIN_RATE
        ids = np.array([f"{self.prefix}{i}" for i in range(self.counter, self.counter + n)], dtype=object)
        self.counter += n
        ms = (ts * 1000).astype(np.int64)

        bids = {
            "event_id": ids,
            "ts": ms,
            "user_id": user,
            "ad_id": ad,
            "publisher_id": pub,
            "price": price,
            "won": won,
        }
        w = np.flatnonzero(won)
        logit = self.click_logit(ts[w], user[w], ad[w], pub[w], device[w], geo[w])
        p = 1.0 / (1.0 + np.exp(-logit))
        clicked = rng.random(len(w)) < p
        impressions = {
            "impression_id": ids[w],
            "ts": ms[w],
            "user_id": user[w],
            "ad_id": ad[w],
            "campaign_id": self.ad_campaign[ad[w]],
            "category_id": self.ad_category[ad[w]],
            "publisher_id": pub[w],
            "device_id": device[w],
            "geo_id": geo[w],
            "price": price[w],
        }
        c = w[clicked]
        delay = rng.lognormal(np.log(8.0), 0.9, len(c))
        slow = rng.random(len(c)) < 0.02  # a few people click much later
        delay = np.where(slow, rng.uniform(60, 900, len(c)), delay)
        click_s = ts[c] + delay
        clicks = {
            "impression_id": ids[c],
            "ts": (click_s * 1000).astype(np.int64),
            "user_id": user[c],
            "ad_id": ad[c],
            "campaign_id": self.ad_campaign[ad[c]],
            "publisher_id": pub[c],
            "device_id": device[c],
        }

        self.session_imps[user[w]] += 1
        self.last_click[user[c]] = click_s
        ends = rng.random(n) < 1.0 / BIDS_PER_SESSION
        self.next_bid[user] = np.where(ends, np.inf, ts + rng.exponential(BID_GAP_S, n))
        self.session_imps[user[ends]] = 0
        return Batch(bids, impressions, clicks, p)

    def _start_sessions(self, t: float, dt: float, bids_per_s: float) -> None:
        """Open the expected number of sessions. A user who is
        already in a session is skipped and someone else is drawn instead.
        """
        n = int(self.rng.poisson(bids_per_s * dt / BIDS_PER_SESSION))
        for _ in range(20):
            if n <= 0:
                break
            users = np.searchsorted(self.user_cdf, self.rng.random(n))
            users = np.unique(np.minimum(users, self.n_users - 1))
            users = users[np.isinf(self.next_bid[users])]
            self.next_bid[users] = t + self.rng.random(len(users)) * dt
            n -= len(users)


def history_ticks(world: AdWorld, end_s: float, bids_per_s: float, dt: float) -> Iterator[Batch]:
    """Yield batches from the world's start to ``end_s`` with a daily traffic cycle."""
    t = world.start_s
    while t < end_s:
        yield world.tick(t, dt, bids_per_s * world.hour_multiplier(t))
        t += dt


def _zipf(n: int, s: float) -> npt.NDArray[np.float64]:
    w = 1.0 / np.arange(1, n + 1) ** s
    return w / w.sum()
