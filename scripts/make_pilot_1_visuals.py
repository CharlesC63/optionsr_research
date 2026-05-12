"""Generate the four Bucket A Pilot 1 visuals."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

RESULTS = REPO_ROOT / "bucket_a" / "pilot_1" / "results.parquet"
VIS_DIR = Path("/home/user/workspace/optionsr_session_log/phase3_visuals")
VIS_DIR.mkdir(parents=True, exist_ok=True)

DETAIL_DIR = REPO_ROOT / "bucket_a" / "pilot_1" / "per_variant"


def variant_grid_heatmap() -> Path:
    res = pd.read_parquet(RESULTS)
    # Collapse Variant B over its three N's: take N=5 as the headline cell.
    res2 = res.copy()
    res2 = res2[(res2["variant"] != "B") | (res2["n_maturity"] == 5)]
    pivot = res2.pivot_table(index="variant", columns="horizon", values="sharpe")
    pivot = pivot.reindex(["A", "B", "C", "D"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    cmap = plt.cm.RdYlGn
    im = ax.imshow(pivot.values, cmap=cmap, vmin=-2, vmax=5, aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"h={h}" for h in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            txt = "n/a" if pd.isna(v) else f"{v:.2f}"
            color = "white" if (not pd.isna(v) and (v < 0.5 or v > 3.5)) else "black"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=10)
    ax.set_title("Bucket A Pilot 1 — Sharpe by variant x horizon (Variant B at N=5)")
    fig.colorbar(im, ax=ax, label="Sharpe")
    out = VIS_DIR / "bucket_a_pilot_1_variant_grid.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def winning_equity_curve(variant: str = "D", n: int = 5, h: int = 5) -> Path:
    tag = f"{variant}_h{h}" if variant != "B" else f"{variant}_N{n}_h{h}"
    detail = pd.read_parquet(DETAIL_DIR / f"{tag}.parquet")
    detail = detail.sort_values("date")
    # Aggregate trades opened on the same date by mean fwd return (equal weighted)
    daily = detail.groupby("date")[f"fwd_ret_{h}"].mean().sort_index()
    equity = (1.0 + daily).cumprod()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(equity.index, equity.values, lw=1.8, color="#0b6e4f")
    ax.axhline(1.0, lw=0.7, color="grey", ls="--")
    ax.set_title(f"Winning variant equity curve — variant {variant} (N={n}, h={h})")
    ax.set_ylabel("Cumulative (equal weight, hold h days)")
    ax.set_xlabel("Trade entry date")
    ax.grid(alpha=0.3)
    out = VIS_DIR / "bucket_a_pilot_1_winning_variant_equity.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def regime_distribution(variant: str = "D", n: int = 5, h: int = 5) -> Path:
    tag = f"{variant}_h{h}" if variant != "B" else f"{variant}_N{n}_h{h}"
    detail = pd.read_parquet(DETAIL_DIR / f"{tag}.parquet")
    cells = (detail.groupby(["regime_vol_level", "regime_trajectory", "regime_trend"])
                   .size().sort_values(ascending=False))
    if len(cells) == 0:
        cells = pd.Series([0], index=[("(none)", "(none)", "(none)")])
    labels = [f"{a}|{b}|{c}" for (a, b, c) in cells.index]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(range(len(cells)), cells.values, color="#2c5e8a")
    ax.set_yticks(range(len(cells)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_title(f"Regime cell distribution — variant {variant} (N={n}, h={h})")
    ax.set_xlabel("Trade count")
    for i, v in enumerate(cells.values):
        ax.text(v + 0.05, i, str(int(v)), va="center", fontsize=9)
    out = VIS_DIR / "bucket_a_pilot_1_regime_distribution.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def per_ticker_breakdown(variant: str = "D", n: int = 5, h: int = 5) -> Path:
    tag = f"{variant}_h{h}" if variant != "B" else f"{variant}_N{n}_h{h}"
    detail = pd.read_parquet(DETAIL_DIR / f"{tag}.parquet")
    g = detail.groupby("ticker").agg(
        trades=("close", "size"),
        win_rate=(f"fwd_ret_{h}", lambda s: float((s > 0).mean())),
    ).sort_values("trades", ascending=False)
    if len(g) == 0:
        g = pd.DataFrame({"trades": [0], "win_rate": [0.0]}, index=["(none)"])
    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(g))
    bar = ax1.bar(x, g["trades"].values, color="#3b6ea5", label="Trades")
    ax1.set_xticks(x)
    ax1.set_xticklabels(g.index, rotation=45, ha="right", fontsize=9)
    ax1.set_ylabel("Trade count")
    ax2 = ax1.twinx()
    ax2.plot(x, g["win_rate"].values, color="#c8553d", marker="o", lw=1.6, label="Win rate")
    ax2.set_ylabel("Win rate")
    ax2.set_ylim(0, 1.05)
    ax1.set_title(f"Per-ticker breakdown — variant {variant} (N={n}, h={h})")
    ax1.grid(alpha=0.3, axis="y")
    out = VIS_DIR / "bucket_a_pilot_1_per_ticker.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main():
    winner = ("D", 5, 5)
    p1 = variant_grid_heatmap()
    p2 = winning_equity_curve(*winner)
    p3 = regime_distribution(*winner)
    p4 = per_ticker_breakdown(*winner)
    for p in (p1, p2, p3, p4):
        print(p)


if __name__ == "__main__":
    main()
