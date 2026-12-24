"""Stage 18: draw the README animations.

``live_run.gif`` replays measured data. The other three explain an idea, and
say "illustration" in the picture.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle

from adclick.io import get_logger, read_json
from pipeline.make_charts import AQUA, BLUE, GRID, INK, MUTED, ORANGE, OUT, QUIET, RESULTS

log = get_logger("animations")
FPS = 12


def canvas(w: float, h: float, title: str, note: str) -> tuple[Figure, Axes]:
    """Blank stage measured in inches."""
    fig = plt.figure(figsize=(w, h), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.axis("off")
    ax.text(0.25, h - 0.32, title, fontsize=13, fontweight="bold", color=INK, va="center")
    ax.text(0.25, h - 0.62, note, fontsize=9.5, color=MUTED, va="center")
    return fig, ax


def box(ax: Axes, x: float, y: float, w: float, h: float, name: str, job: str = "", color: str = "#cfe3fb") -> None:
    """Rounded box centred on (x, y)."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.1", fc=color, ec="none", zorder=2))
    ax.text(x, y + (0.13 if job else 0), name, ha="center", va="center", fontsize=10.5, fontweight="bold", color=INK, zorder=4)
    if job:
        ax.text(x, y - 0.16, job, ha="center", va="center", fontsize=8.5, color=MUTED, zorder=4)


def save(fig: Figure, step: Callable[[int], Any], frames: int, name: str) -> None:
    """Write one looping GIF."""
    FuncAnimation(fig, lambda i: step(i) or (), frames=frames, blit=False).save(OUT / name, writer=PillowWriter(fps=FPS), dpi=100)
    plt.close(fig)


def pipeline_flow() -> None:
    """Ad events travel through the system and come out as click chances."""
    fig, ax = canvas(9.6, 3.9, "From an ad view to a click chance", "Illustration of one trip through the live system")
    xs, y = [1.0, 2.9, 4.8, 6.7, 8.6], 2.15
    stages = [
        ("Ad events", "views and clicks"),
        ("Kafka", "carries events"),
        ("Spark", "counts clicks"),
        ("Redis", "keeps features"),
        ("Model", "predicts"),
    ]
    ax.plot([xs[0], xs[-1]], [y, y], color=GRID, linewidth=5, zorder=1, solid_capstyle="round")
    for x, (name, job) in zip(xs, stages, strict=True):
        box(ax, x, y, 1.3, 0.85, name, job)
    captions = [
        "Someone sees an ad. The view becomes an event.", "Kafka holds the event so nothing gets lost.",
        "Spark updates that person's recent views and clicks.", "The fresh numbers go into Redis, ready to look up.",
        "A new ad view arrives. The model reads the numbers and answers.",
    ]  # fmt: skip
    caption = ax.text(4.8, 0.55, "", ha="center", fontsize=11.5, color=INK)
    glow = ax.add_patch(FancyBboxPatch((0, 0), 1.3, 0.85, boxstyle="round,pad=0,rounding_size=0.1", fc="none", ec=BLUE, lw=2.5, zorder=5))
    rng = np.random.default_rng(4)
    lane, start, is_click = rng.uniform(-0.16, 0.16, 26), np.linspace(0, 1, 26, endpoint=False), rng.random(26) < 0.2
    dots = ax.scatter(
        np.zeros(26), np.zeros(26), s=46, c=[ORANGE if c else BLUE for c in is_click], zorder=1.5, edgecolor="white", linewidth=1
    )
    ax.scatter([7.25], [3.3], s=46, color=BLUE)
    ax.text(7.4, 3.3, "ad view", va="center", fontsize=9, color=INK)
    ax.scatter([8.4], [3.3], s=46, color=ORANGE)
    ax.text(8.55, 3.3, "click", va="center", fontsize=9, color=INK)
    frames = 110

    def step(i: int) -> None:
        p = (start + i / frames * 2) % 1
        dots.set_offsets(np.column_stack([xs[0] + p * (xs[-1] - xs[0]), y + lane]))
        k = i * len(xs) // frames
        glow.set_x(xs[k] - 0.65)  # type: ignore[attr-defined]
        glow.set_y(y - 0.425)  # type: ignore[attr-defined]
        caption.set_text(captions[k])

    save(fig, step, frames, "pipeline_flow.gif")


def no_peeking() -> None:
    """A moving 'now' line. Only events behind it are counted."""
    fig, ax = canvas(9.6, 3.6, "No peeking into the future", "Illustration: a feature may only use what has already happened")
    rng = np.random.default_rng(11)
    t = np.sort(rng.uniform(0.6, 9.0, 26))
    click = rng.random(26) < 0.3
    y = 1.75
    ax.plot([0.5, 9.1], [y, y], color=GRID, linewidth=3, zorder=1)
    window = ax.add_patch(Rectangle((0, y - 0.5), 2.6, 1.0, fc="#cfe3fb", ec="none", zorder=0))
    now = ax.axvline(0, ymin=0.33, ymax=0.68, color=INK, linewidth=2)
    tag = ax.text(0, y + 0.82, "now", ha="center", fontsize=10.5, fontweight="bold", color=INK)
    dots = ax.scatter(t, np.full(26, y), s=95, zorder=3, edgecolor="white", linewidth=1.5)
    count = ax.text(0.5, 0.5, "", fontsize=11.5, color=INK)
    for x, c, name in ((5.9, BLUE, "view, counted"), (7.35, ORANGE, "click, counted"), (8.85, GRID, "")):
        if name:
            ax.scatter([x], [2.98], s=70, color=c)
            ax.text(x + 0.13, 2.98, name, va="center", fontsize=9, color=INK)
    ax.text(9.1, 0.95, "grey: too old, or still in the future", ha="right", fontsize=9, color=MUTED)
    frames = 96

    def step(i: int) -> None:
        x = 3.2 + 5.6 * min(i / (frames - 12), 1)
        now.set_xdata([x, x])
        tag.set_x(x)
        window.set_x(x - 2.6)  # type: ignore[attr-defined]
        used = (t < x) & (t >= x - 2.6)
        dots.set_color([(ORANGE if c else BLUE) if u else QUIET for u, c in zip(used, click, strict=True)])
        dots.set_edgecolor("white")
        views, clicks = int((used & ~click).sum()), int((used & click).sum())
        count.set_text(f"Features right now:  {views} recent views,  {clicks} recent clicks")

    save(fig, step, frames, "no_peeking.gif")


def balancer() -> None:
    """Where requests go, before and after."""
    fig, ax = canvas(9.6, 4.1, "Why one scorer sat idle, and the fix", "Illustration of how requests were shared")
    ax.plot([4.8, 4.8], [0.3, 3.2], color=GRID, linewidth=1.2)
    for x0, title in ((0.0, "Before"), (4.8, "After: a load balancer")):
        ax.text(x0 + 0.3, 3.05, title, fontsize=11.5, fontweight="bold", color=INK)
        box(ax, x0 + 0.95, 1.7, 1.1, 0.7, "Requests")
        for yy, name in ((2.35, "Scorer A"), (1.05, "Scorer B")):
            box(ax, x0 + 3.75, yy, 1.1, 0.7, name)
    box(ax, 7.05, 1.7, 0.95, 0.6, "nginx", color="#b5ebdd")
    texts = {k: ax.text(x, yy, "", ha="center", fontsize=9.5, color=MUTED) for k, x, yy in (
        ("a0", 3.75, 1.82), ("b0", 3.75, 0.52), ("a1", 8.55, 1.82), ("b1", 8.55, 0.52))}  # fmt: skip
    n, travel, gap = 20, 14, 5
    dots = ax.scatter(np.zeros(2 * n), np.zeros(2 * n), s=60, c=[BLUE] * n + [AQUA] * n, zorder=3, edgecolor="white", linewidth=1)
    frames = n * gap + travel

    def path(p: float, points: list[tuple[float, float]]) -> tuple[float, float]:
        s = p * (len(points) - 1)
        k = min(int(s), len(points) - 2)
        (x0, y0), (x1, y1) = points[k], points[k + 1]
        return x0 + (x1 - x0) * (s - k), y0 + (y1 - y0) * (s - k)

    def step(i: int) -> None:
        pos, done = [], {"a0": 0, "b0": 0, "a1": 0, "b1": 0}
        for side in (0, 1):
            for j in range(n):
                p = (i - j * gap) / travel
                to_a = side == 0 or j % 2 == 0
                end = (4.8 * side + 3.2, 2.35 if to_a else 1.05)
                points = [(1.5, 1.7), end] if side == 0 else [(6.3, 1.7), (7.05, 1.7), end]
                if p >= 1:
                    done[("a" if to_a else "b") + str(side)] += 1
                pos.append(path(p, points) if 0 <= p < 1 else (-5, -5))
        dots.set_offsets(pos)
        for k, text in texts.items():
            idle = k == "b0"
            text.set_text("idle" if idle else f"{done[k]} answered")

    save(fig, step, frames, "load_balancer.gif")


def live_run() -> None:
    """Replay of the measured live run: rate, freshness, running total."""
    df = pd.read_csv(RESULTS / "monitor_timeseries.csv").dropna(subset=["freshness_p50_s"])
    gen = read_json(RESULTS / "generator.json")
    x = df["elapsed_s"].to_numpy() / 60
    rate, fresh = df["kafka_events_per_s"].to_numpy(), df["freshness_p50_s"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7), facecolor="white")
    fig.subplots_adjust(left=0.07, right=0.97, top=0.68, bottom=0.14, wspace=0.18)
    fig.text(0.025, 0.93, "Replay of the live run", fontsize=13, fontweight="bold", color=INK, va="center")
    sub = fig.text(0.025, 0.855, "", fontsize=10, color=MUTED, va="center")
    lines = []
    for ax, top, title, color in (
        (axes[0], 2600, "Events per second", BLUE),
        (axes[1], fresh.max() * 1.1, "Typical feature age, seconds", ORANGE),
    ):
        ax.set(xlim=(0, x.max() * 1.02), ylim=(0, top))
        ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=8)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.tick_params(colors=MUTED, length=0, labelsize=9)
        ax.set_xlabel("minutes", fontsize=9, color=MUTED)
        for side in ax.spines.values():
            side.set_visible(False)
        lines.append(
            (ax.plot([], [], color=color, linewidth=2)[0], ax.plot([], [], "o", color=color, markersize=8, markeredgecolor="white")[0])
        )
    hold, moving = 18, 90
    ends = np.linspace(1, len(x), moving).astype(int)

    def step(i: int) -> None:
        n = int(ends[min(i, moving - 1)])
        for (line, head), values in zip(lines, (rate, fresh), strict=True):
            line.set_data(x[:n], values[:n])
            head.set_data([x[n - 1]], [values[n - 1]])
        total = gen["events_sent"] * (x[n - 1] / x[-1])
        sub.set_text(f"Measured data, sped up.   Minute {x[n - 1]:.0f}   |   about {total / 1e6:.1f} million events so far")

    save(fig, step, moving + hold, "live_run.gif")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        for job in [pool.submit(f) for f in (pipeline_flow, no_peeking, balancer, live_run)]:
            job.result()
    log.info("animations written to %s", OUT)


if __name__ == "__main__":
    main()
