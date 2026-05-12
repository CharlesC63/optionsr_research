"""Render the five Pilot 1 rerun visuals at 150 dpi.

1. variant_grid                — heatmap of Sharpe across the 12 cells
2. winning_variant_equity      — cumulative equity for the winning cell, daily-aggregated
3. cohort_comparison           — bar chart of winning-cell metrics by cohort
4. regime_distribution         — winning-cell regime cell counts
5. per_ticker                  — top 20 tickers by trade count in the winning cell
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OUT_DIR = Path("/home/user/workspace/optionsr_research/bucket_a/pilot_1_expanded")
VIS_DIR = Path("/home/user/workspace/optionsr_session_log/phase3_visuals")
VIS_DIR.mkdir(parents=True, exist_ok=True)

ORATS_27 = frozenset({
    "AAPL", "ABBV", "AMZN", "AVGO", "BRK_B", "COST", "GLD", "GOOGL", "HD",
    "IWM", "JNJ", "JPM", "LLY", "MA", "META", "MSFT", "NVDA", "PG", "QQQ",
    "SPX", "SPY", "TLT", "TSLA", "UNH", "V", "XLF", "XOM",
})


def main() -> None:
    results = pd.read_parquet(OUT_DIR / "results.parquet")
    cohort = pd.read_parquet(OUT_DIR / "cohort_breakdown.parquet")

    # --- 1. Variant grid (Sharpe heatmap) ---
    pivot = results.pivot_table(index="variant", columns="horizon", values="sharpe")
    pivot = pivot.reindex(["A", "B", "C", "D"])
    counts = results.pivot_table(index="variant", columns="horizon", values="trade_count")
    counts = counts.reindex(["A", "B", "C", "D"])
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn", vmin=-1.5, vmax=1.5)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"h={h}" for h in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            s = pivot.values[i, j]
            n = counts.values[i, j]
            txt = f"Sharpe {s:.2f}\nn={int(n)}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9, color="black")
    ax.set_title("Bucket A Pilot 1 rerun — Sharpe by variant and horizon (12-cell grid)")
    plt.colorbar(im, ax=ax, label="Sharpe")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "bucket_a_pilot_1_rerun_variant_grid.png", dpi=150)
    plt.close(fig)

    # --- Winner selection (min 10 trades floor) ---
    valid = results[results["trade_count"] >= 10].dropna(subset=["sharpe"])
    winner = valid.loc[valid["sharpe"].idxmax()]
    w_variant = winner["variant"]
    w_n = int(winner["n_maturity"])
    w_h = int(winner["horizon"])
    tag = f"{w_variant}_N{w_n}_h{w_h}" if w_variant == "B" else f"{w_variant}_h{w_h}"
    detail = pd.read_parquet(OUT_DIR / "per_variant" / f"{tag}.parquet")

    # --- 2. Winning variant cumulative equity ---
    d2 = detail.dropna(subset=[f"fwd_ret_{w_h}"]).copy()
    d2["cohort"] = d2["ticker"].apply(lambda t: "orats27" if t in ORATS_27 else "equity79")
    daily_all = d2.groupby("date")[f"fwd_ret_{w_h}"].mean()
    cum_all = (1.0 + daily_all).cumprod()
    daily_o = d2[d2["cohort"] == "orats27"].groupby("date")[f"fwd_ret_{w_h}"].mean()
    cum_o = (1.0 + daily_o).cumprod() if len(daily_o) else None
    daily_e = d2[d2["cohort"] == "equity79"].groupby("date")[f"fwd_ret_{w_h}"].mean()
    cum_e = (1.0 + daily_e).cumprod() if len(daily_e) else None

    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    ax.plot(cum_all.index, cum_all.values, label="Combined", linewidth=2.0)
    if cum_o is not None and len(cum_o):
        ax.plot(cum_o.index, cum_o.values, label="ORATS-27", linewidth=1.2, linestyle="--")
    if cum_e is not None and len(cum_e):
        ax.plot(cum_e.index, cum_e.values, label="Equity-79", linewidth=1.2, linestyle=":")
    ax.set_title(f"Winning cell {w_variant}-h={w_h} — cumulative equity (daily-aggregated, {len(d2)} trades)")
    ax.set_ylabel("Cumulative growth factor")
    ax.set_xlabel("Date")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "bucket_a_pilot_1_rerun_winning_variant_equity.png", dpi=150)
    plt.close(fig)

    # --- 3. Cohort comparison ---
    metrics = ["trade_count", "win_rate", "path_ic", "sharpe", "mean_fwd_ret_ann"]
    fig, axes = plt.subplots(1, 5, figsize=(15, 4), dpi=150)
    cohort_ord = cohort.set_index("cohort").reindex(["orats27", "equity79", "combined"])
    colors = ["#2b8cbe", "#fdae61", "#444444"]
    for ax, m in zip(axes, metrics):
        vals = cohort_ord[m].values.astype(float)
        ax.bar(range(len(vals)), vals, color=colors)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(["ORATS-27", "Equity-79", "Combined"], rotation=20)
        ax.set_title(m)
        ax.grid(axis="y", alpha=0.3)
        for i, v in enumerate(vals):
            if not np.isnan(v):
                ax.text(i, v, f"{v:.3f}" if m != "trade_count" else f"{int(v)}",
                        ha="center", va="bottom", fontsize=8)
    fig.suptitle(f"Winning cell {w_variant}-h={w_h} — metrics by cohort", y=1.02)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "bucket_a_pilot_1_rerun_cohort_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- 4. Regime distribution ---
    d3 = d2.copy()
    d3["regime_cell"] = (d3["regime_vol_level"].astype(str) + "|" +
                         d3["regime_trajectory"].astype(str) + "|" +
                         d3["regime_trend"].astype(str))
    rc = d3["regime_cell"].value_counts().head(15)
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    ax.barh(rc.index[::-1], rc.values[::-1], color="#5ab4ac")
    ax.set_title(f"Winning cell {w_variant}-h={w_h} — top 15 regime cells (n={len(d3)})")
    ax.set_xlabel("Trade count")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "bucket_a_pilot_1_rerun_regime_distribution.png", dpi=150)
    plt.close(fig)

    # --- 5. Per-ticker (top 20 by trade count) ---
    pt = d3.groupby("ticker").agg(
        trades=("ticker", "size"),
        win_rate=(f"fwd_ret_{w_h}", lambda s: float((s > 0).mean())),
        mean_ret=(f"fwd_ret_{w_h}", "mean"),
    ).sort_values("trades", ascending=False).head(20)
    pt["cohort"] = ["orats27" if t in ORATS_27 else "equity79" for t in pt.index]

    fig, ax = plt.subplots(figsize=(10, 7), dpi=150)
    bars = ax.barh(pt.index[::-1], pt["trades"].values[::-1],
                   color=["#2b8cbe" if c == "orats27" else "#fdae61" for c in pt["cohort"].values[::-1]])
    ax.set_title(f"Winning cell {w_variant}-h={w_h} — top 20 tickers by trade count")
    ax.set_xlabel("Trade count")
    for bar, wr in zip(bars, pt["win_rate"].values[::-1]):
        ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2,
                f"WR {wr:.2f}", va="center", fontsize=8)
    # legend
    from matplotlib.patches import Patch
    legend_handles = [Patch(color="#2b8cbe", label="ORATS-27"),
                      Patch(color="#fdae61", label="Equity-79")]
    ax.legend(handles=legend_handles, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "bucket_a_pilot_1_rerun_per_ticker.png", dpi=150)
    plt.close(fig)

    print("Saved five visuals to", VIS_DIR)


if __name__ == "__main__":
    main()
