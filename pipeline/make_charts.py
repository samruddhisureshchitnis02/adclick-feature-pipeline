"""Stage 17: draw the README charts from the saved results files."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

from adclick.io import get_logger, read_json

log = get_logger("charts")
RESULTS = Path("results")
OUT = RESULTS / "charts"
INK, MUTED, GRID, QUIET = "#191919", "#666666", "#e6e6e6", "#c4c8ce"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLUES = LinearSegmentedColormap.from_list("blues", ["#eef5fe", "#84b9f3", "#257de0", "#0e3d7e"])


def style(ax: Axes, title: str, subtitle: str, grid_axis: Literal["x", "y"] | None = "y") -> None:
    """Quiet axes, title on the left, plain explanation under it."""
    ax.set_title(title, loc="left", fontsize=13, color=INK, fontweight="bold", pad=26)
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, fontsize=9.5, color=MUTED)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, labelsize=9.5)
    for side in ax.spines.values():
        side.set_visible(False)


def save(name: str) -> None:
    """Write one PNG."""
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=150, facecolor="white")
    plt.close()


def hbars(ax: Axes, names: list[str], values: list[float], labels: list[str], colors: list[str], base: float = 0.0) -> None:
    """Horizontal bars, first name on top, value written at the end."""
    y = np.arange(len(names))[::-1]
    ax.barh(y, np.array(values) - base, left=base, height=0.62, color=colors)
    for yy, v, text in zip(y, values, labels, strict=True):
        ax.annotate(text, (v, yy), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=10)
    ax.set_yticks(y, names)
    ax.tick_params(axis="y", labelcolor=INK)


def banner() -> None:
    """Headline numbers as one picture."""
    gen, fresh = read_json(RESULTS / "generator.json"), read_json(RESULTS / "monitoring.json")["freshness_s"]
    deep, audit = read_json(RESULTS / "model_metrics.json")["deep"], read_json(RESULTS / "leakage_audit.json")
    top, crash = read_json(RESULTS / "load_test.json")["levels"][-1], read_json(RESULTS / "failover.json")
    tiles = [
        (f"{gen['events_per_s']:,.0f}", "live events per second"),
        (f"{fresh['p50']:.1f} s", "typical age of a feature"),
        (f"{deep['auc']:.3f}", "model AUC on an unseen day"),
        (f"{audit['values_mismatched']}", f"leaks in {audit['values_checked']:,} checks"),
        (f"{top['requests_per_s']:,.0f}", "predictions per second"),
        (f"{crash['requests_failed']}", "failed requests in a crash"),
    ]
    _, ax = plt.subplots(figsize=(10, 3.7))
    ax.set(xlim=(0, 3), ylim=(0, 2))
    ax.axis("off")
    for i, (value, label) in enumerate(tiles):
        x, y = i % 3, 1 - i // 3
        ax.add_patch(FancyBboxPatch((x + 0.05, y + 0.08), 0.9, 0.84, boxstyle="round,pad=0,rounding_size=0.05", fc="#eef5fe", ec="none"))
        ax.text(x + 0.5, y + 0.58, value, ha="center", va="center", fontsize=27, fontweight="bold", color="#1757ac")
        ax.text(x + 0.5, y + 0.27, label, ha="center", va="center", fontsize=11.5, color=INK)
    save("banner.png")


def click_patterns() -> None:
    """Heatmap by hour and category."""
    d = read_json(RESULTS / "data_summary.json")
    grid = np.array(d["ctr_by_category_and_hour"]) * 100
    _, ax = plt.subplots(figsize=(9, 4.4))
    im = ax.imshow(grid, cmap=BLUES, aspect="auto", vmin=0)
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.set_yticks(range(len(d["categories"])), d["categories"])
    ax.set_xticks(np.arange(-0.5, 24), minor=True)
    ax.set_yticks(np.arange(-0.5, len(grid)), minor=True)
    style(ax, "Every ad category has its own best hour", "Click rate by ad category and hour of day (UTC). Darker means more clicks.", None)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    bar = plt.colorbar(im, ax=ax, pad=0.02, format="%d%%")
    bar.outline.set_visible(False)  # type: ignore[operator]
    bar.ax.tick_params(colors=MUTED, length=0, labelsize=9)
    save("clicks_by_hour.png")


def click_drivers() -> None:
    """Recent click and device."""
    d = read_json(RESULTS / "data_summary.json")
    _, (left, right) = plt.subplots(1, 2, figsize=(11, 3.9), width_ratios=[1.35, 1])
    for ax, rows, title, sub in (
        (left, d["by_time_since_click"], "A recent click is the best clue", "Click rate by time since the person's last click"),
        (right, d["by_device"], "Phones click most, TVs least", "Click rate by device"),
    ):
        ctr = [r["ctr"] * 100 for r in rows]
        hbars(
            ax, [r["name"].upper() if r["name"] == "ctv" else r["name"] for r in rows], ctr, [f"{c:.1f}%" for c in ctr], [BLUE] * len(rows)
        )
        ax.set_xlim(0, max(ctr) * 1.18)
        ax.set_xticks([])
        style(ax, title, sub, None)
        ax.tick_params(axis="y", labelcolor=INK)
    save("click_drivers.png")


def feature_impact() -> None:
    """Bars start at 0.5, the score of pure guessing."""
    rows = read_json(RESULTS / "feature_impact.json")["groups"]
    names = ["base facts only", "+ user history", "+ ad and campaign click rates", "+ time of day"]
    labels = [f"{r['auc']:.3f}" + (f"  ({r['auc_gain']:+.3f})" if i else "") for i, r in enumerate(rows)]
    _, ax = plt.subplots(figsize=(9, 3.5))
    hbars(ax, names, [r["auc"] for r in rows], labels, [QUIET, BLUE, BLUE, BLUE], base=0.5)
    ax.set_xlim(0.5, 0.86)
    style(ax, "User history makes the biggest difference", "AUC on the unseen last day. Bars start at 0.5, which is pure guessing.", "x")
    ax.tick_params(axis="y", labelcolor=INK)
    save("feature_impact.png")


def model_comparison() -> None:
    """Two models and the ceiling."""
    m = read_json(RESULTS / "model_metrics.json")
    rows = [("Logistic regression", "logistic_regression", QUIET), ("PyTorch model", "deep", BLUE), ("Best possible score", "oracle", GRID)]
    _, axes = plt.subplots(1, 2, figsize=(11, 3))
    for ax, key, base, title, sub in (
        (axes[0], "auc", 0.5, "AUC: higher is better", "Bars start at 0.5, which is pure guessing"),
        (axes[1], "log_loss", 0.0, "Log loss: lower is better", "Bars start at zero"),
    ):
        v = [m[k][key] for _, k, _ in rows]
        hbars(ax, [n for n, _, _ in rows], v, [f"{x:.4f}" for x in v], [c for _, _, c in rows], base=base)
        ax.set_xlim(base, base + (max(v) - base) * 1.2)
        ax.set_xticks([])
        style(ax, title, sub, None)
        ax.tick_params(axis="y", labelcolor=INK)
    axes[1].set_yticklabels([])
    save("model_comparison.png")


def calibration() -> None:
    """Predicted against real click rate, test day and live."""
    sets = (
        ("test day", read_json(RESULTS / "model_metrics.json")["deep"]["calibration"], BLUE, "o"),
        ("live stream", read_json(RESULTS / "live_evaluation.json")["accuracy"]["calibration"], ORANGE, "s"),
    )
    _, ax = plt.subplots(figsize=(6.4, 5.4))
    top = max(max(b["mean_predicted"], b["actual_ctr"]) for _, t, _, _ in sets for b in t) * 108
    ax.plot([0, top], [0, top], color=QUIET, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(top * 0.72, top * 0.77, "perfect", color=MUTED, fontsize=9.5, rotation=45, ha="center", va="center", rotation_mode="anchor")
    for name, table, color, marker in sets:
        ax.plot(
            [b["mean_predicted"] * 100 for b in table], [b["actual_ctr"] * 100 for b in table],
            color=color, marker=marker, markersize=8, markeredgecolor="white", linewidth=2, label=name,
        )  # fmt: skip
    ax.set(xlim=(0, top), ylim=(0, top))
    ax.set_xlabel("click chance the model predicted, %", color=MUTED, fontsize=9.5)
    ax.set_ylabel("people who really clicked, %", color=MUTED, fontsize=9.5)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left", labelcolor=INK)
    style(ax, "The predicted chances are honest", "Ad views sorted into ten equal groups by predicted chance")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    save("calibration.png")


def load_balancer() -> None:
    """Throughput and p95 before and after nginx."""
    before = read_json(RESULTS / "load_test_before_gateway.json")["levels"]
    after = read_json(RESULTS / "load_test.json")["levels"]
    x, w = np.arange(len(after)), 0.38
    _, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, get, title, sub, fmt in (
        (axes[0], lambda v: v["requests_per_s"], "Predictions per second", "Higher is better", "{:,.0f}"),
        (axes[1], lambda v: v["latency_ms"]["p95"], "Response time, slowest 5% (p95), ms", "Lower is better", "{:.0f}"),
    ):
        for offset, levels, color, name in ((-w / 2, before, QUIET, "before"), (w / 2, after, BLUE, "with load balancer")):
            values = [get(v) for v in levels]
            ax.bar(x + offset, values, w * 0.94, color=color, label=name)
            for xx, v in zip(x + offset, values, strict=True):
                ax.annotate(fmt.format(v), (xx, v), xytext=(0, 3), textcoords="offset points", ha="center", color=INK, fontsize=9)
        ax.set_xticks(x, [f"{v['clients']} client" + "s" * (v["clients"] > 1) for v in after])
        style(ax, title, sub)
    axes[0].legend(frameon=False, fontsize=9.5, loc="upper left", labelcolor=INK)
    save("load_balancer.png")


def latency() -> None:
    """Latency histogram for each number of clients."""
    data = read_json(RESULTS / "load_test.json")
    edges, levels = np.array(data["histogram_edges_ms"]), data["levels"]
    fig, axes = plt.subplots(len(levels), 1, figsize=(9, 5.8), sharex=True)
    top = max(x["latency_ms"]["p99"] for x in levels) * 1.8
    for ax, x in zip(axes, levels, strict=True):
        ax.stairs(np.array(x["histogram"]) / x["requests"], edges, fill=True, color=BLUE)
        p99 = x["latency_ms"]["p99"]
        ax.axvline(p99, color=INK, linewidth=1.2, linestyle=(0, (3, 2)))
        ax.annotate(f"p99 {p99:.0f} ms", (p99, ax.get_ylim()[1] * 0.75), xytext=(5, 0), textcoords="offset points", color=INK, fontsize=9)
        who = "1 client" if x["clients"] == 1 else f"{x['clients']} clients"
        ax.set_ylabel(who, rotation=0, ha="right", va="center", color=INK, fontsize=9.5)
        ax.set_yticks([])
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0, labelsize=9.5)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].set_xscale("log")
    axes[0].set_xlim(1, top)
    ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500) if t <= top]
    axes[-1].set_xticks(ticks, [str(t) for t in ticks])
    axes[-1].minorticks_off()
    axes[-1].set_xlabel("response time, ms (each step to the right is a multiple, not a fixed amount)", color=MUTED, fontsize=9.5)
    fig.suptitle("How long does one prediction take?", x=0.02, ha="left", fontsize=13, fontweight="bold", color=INK)
    save("latency.png")


def freshness() -> None:
    """Feature lag through the live run."""
    df = pd.read_csv(RESULTS / "monitor_timeseries.csv").dropna(subset=["freshness_p50_s"])
    _, ax = plt.subplots(figsize=(9, 3.6))
    x = df["elapsed_s"] / 60
    for col, color, name in (("freshness_p95_s", ORANGE, "slowest 5% (p95)"), ("freshness_p50_s", BLUE, "typical (p50)")):
        ax.plot(x, df[col], color=color, linewidth=2, label=name)
    ax.axhline(15, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(x.max(), 15, "alert limit", ha="right", va="bottom", color=MUTED, fontsize=9)
    ax.set_ylim(0, max(17, df["freshness_p95_s"].max() * 1.1))
    ax.set_xlabel("minutes since the live stream started", color=MUTED, fontsize=9.5)
    ax.legend(frameon=False, fontsize=9.5, loc="lower right", ncols=2, labelcolor=INK)
    style(ax, "How old are the features?", "Seconds from an event happening to its feature being ready to use")
    save("freshness.png")


def drift() -> None:
    """Live PSI beside the highest PSI in normal history, for user features."""
    d = read_json(RESULTS / "drift.json")
    nice = {
        "user_imps_1h": "ads seen, 1 hour", "user_ctr_1h": "user click rate, 1 hour", "user_imps_24h": "ads seen, 24 hours",
        "user_ctr_24h": "user click rate, 24 hours", "user_clicks_1h": "clicks, 1 hour", "user_clicks_24h": "clicks, 24 hours",
        "user_secs_since_click": "time since last click", "user_imps_5m": "ads seen, 5 minutes", "user_clicks_5m": "clicks, 5 minutes",
    }  # fmt: skip
    names = sorted(nice, key=lambda n: -d["psi_live"][n])
    y, h = np.arange(len(names))[::-1], 0.38
    _, ax = plt.subplots(figsize=(9, 4.8))
    live = [d["psi_live"][n] for n in names]
    ax.barh(y + h / 2, live, h * 0.94, color=[ORANGE if n in d["drifted"] else BLUE for n in names])
    ax.barh(y - h / 2, [d["psi_normal_history_max"][n] for n in names], h * 0.94, color=QUIET)
    for yy, v, n in zip(y, live, names, strict=True):
        text = f"{v:.2f}" + ("  alert" if n in d["drifted"] else "")
        ax.annotate(text, (v, yy + h / 2), xytext=(5, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.axvline(d["psi_limit"], color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(d["psi_limit"], y[-1] - 0.75, " limit", color=MUTED, fontsize=9, va="center")
    ax.set_yticks(y, [nice[n] for n in names])
    ax.set_ylim(-1, len(names) - 0.4)
    ax.set_xlim(0, max(live) * 1.2)
    marks = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (ORANGE, BLUE, QUIET)]
    ax.legend(
        marks, ["live, alert", "live, fine", "most seen in normal history"], frameon=False, fontsize=9.5, loc="lower right", labelcolor=INK
    )
    style(ax, "What changed between training and live?", "Drift score (PSI) of each user feature. Bigger means more different.", "x")
    ax.tick_params(axis="y", labelcolor=INK)
    save("drift.png")


def timeline() -> None:
    """How long each stage took."""
    t: dict[str, Any] = read_json(RESULTS / "timings.json")
    rows = [
        ("Create 6 days of history", "02_history"), ("Build training data (Spark)", "03_training_data"), ("Check for leaks", "04_leakage_audit"),
        ("Train both models", "05_train"), ("Test feature groups", "06_feature_impact"), ("Fill the online store", "08_seed_online_store"),
        ("Live stream and tests", "11_generate_live"), ("Compare live with training", "15_evaluate_live"),
    ]  # fmt: skip
    v = [t[k] / 60 for _, k in rows]
    _, ax = plt.subplots(figsize=(9, 3.9))
    hbars(ax, [n for n, _ in rows], v, [f"{x:.1f} min" for x in v], [BLUE] * len(v))
    ax.set_xlim(0, max(v) * 1.15)
    ax.set_xticks([])
    style(ax, "Where the time goes in one full run", "Minutes per stage on my laptop", None)
    ax.tick_params(axis="y", labelcolor=INK)
    save("stage_times.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in (
        banner, click_patterns, click_drivers, feature_impact, model_comparison, calibration,
        load_balancer, latency, freshness, drift, timeline,
    ):  # fmt: skip
        draw()
    log.info("charts written to %s", OUT)


if __name__ == "__main__":
    main()
