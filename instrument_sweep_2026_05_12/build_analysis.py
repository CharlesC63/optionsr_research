"""Post-sweep analysis: leaderboard, heatmap, Pareto frontier, sensitivities."""
from __future__ import annotations
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/user/workspace/optionsr_research/instrument_sweep_2026_05_12")
cells = pd.read_parquet(ROOT / "cells.parquet")

# Sort by sx_norm (Sharpe * sqrt(N/382))
ldr = cells.sort_values("sx_norm", ascending=False).reset_index(drop=True)
ldr.to_csv(ROOT / "leaderboard.csv", index=False)
print("Top 15 by sx_norm:")
print(ldr.head(15).to_string(index=False))
print()

# Top 5
top5 = ldr.head(5)
print("Top 5 by sx_norm:")
print(top5[["cell_id", "arm", "delta", "dte", "lambda_long", "lambda_short",
            "n", "win_rate", "mean_rop", "std_rop", "mean_hold_days",
            "sharpe", "sx_norm", "max_drawdown"]].to_string(index=False))
print()

# Top 5 by raw Sharpe
print("Top 5 by raw Sharpe:")
print(cells.sort_values("sharpe", ascending=False).head(5)
      [["cell_id", "arm", "delta", "dte", "lambda_long", "lambda_short",
        "n", "sharpe", "sx_norm"]].to_string(index=False))
print()

# Pareto frontier: Sharpe vs coverage (N)
def pareto_frontier(df, x="n", y="sharpe"):
    """Return cells that are Pareto-optimal: no other cell has both higher x AND higher y."""
    pts = df.dropna(subset=[x, y]).copy().sort_values(x, ascending=False)
    frontier = []
    best_y = -np.inf
    for _, r in pts.iterrows():
        if r[y] > best_y:
            frontier.append(r)
            best_y = r[y]
    return pd.DataFrame(frontier).sort_values(x)

pareto = pareto_frontier(cells, "n", "sharpe")
print("Pareto frontier (N coverage vs Sharpe):")
print(pareto[["cell_id", "arm", "delta", "dte", "lambda_long", "lambda_short",
              "n", "sharpe", "sx_norm"]].to_string(index=False))
print()

pareto.to_csv(ROOT / "pareto_frontier.csv", index=False)

# Best Pareto tradeoff: max sx_norm on the frontier
best_pareto = pareto.loc[pareto["sx_norm"].idxmax()]
print("Best Pareto-frontier cell by sx_norm:")
print(best_pareto)
print()

# Heatmap for long calls: Sharpe over (delta, DTE)
lc = cells[cells["arm"] == "long_call"].copy()
heat = lc.pivot(index="delta", columns="dte", values="sharpe")
heat = heat.sort_index(ascending=False)  # high delta on top
print("Long Call Sharpe heatmap (rows=delta, cols=DTE):")
print(heat.to_string())
print()

fig, ax = plt.subplots(figsize=(8, 5))
im = ax.imshow(heat.values, aspect="auto", cmap="RdYlGn", origin="upper",
               vmin=0.5, vmax=1.6)
ax.set_xticks(range(len(heat.columns)))
ax.set_xticklabels([f"DTE {c}" for c in heat.columns])
ax.set_yticks(range(len(heat.index)))
ax.set_yticklabels([f"Δ {d:.2f}" for d in heat.index])
for i in range(len(heat.index)):
    for j in range(len(heat.columns)):
        ax.text(j, i, f"{heat.values[i, j]:.2f}",
                ha="center", va="center", color="black", fontsize=10)
ax.set_title("Bucket A — Long Call Sharpe over (delta, DTE)\n"
             "Sharpe = (mean_rop / std_rop) × √(252 / mean_hold_days)")
fig.colorbar(im, ax=ax, label="Sharpe")
fig.tight_layout()
fig.savefig(ROOT / "heatmap_long_call_sharpe.png", dpi=140)
plt.close(fig)
print(f"Saved heatmap: {ROOT / 'heatmap_long_call_sharpe.png'}")

# Spread heatmap (lambda pair x DTE)
sp = cells[cells["arm"] == "spread"].copy()
sp["pair"] = sp.apply(lambda r: f"L{r['lambda_long']:.1f}/S{r['lambda_short']:.1f}", axis=1)
sp_heat = sp.pivot(index="pair", columns="dte", values="sharpe")
print("\nSpread Sharpe heatmap (rows=lambda pair, cols=DTE):")
print(sp_heat.to_string())

fig, ax = plt.subplots(figsize=(7, 7))
im = ax.imshow(sp_heat.values, aspect="auto", cmap="RdYlGn", origin="upper",
               vmin=0.3, vmax=2.1)
ax.set_xticks(range(len(sp_heat.columns)))
ax.set_xticklabels([f"DTE {c}" for c in sp_heat.columns])
ax.set_yticks(range(len(sp_heat.index)))
ax.set_yticklabels(sp_heat.index)
for i in range(len(sp_heat.index)):
    for j in range(len(sp_heat.columns)):
        v = sp_heat.values[i, j]
        if pd.notna(v):
            ax.text(j, i, f"{v:.2f}",
                    ha="center", va="center", color="black", fontsize=10)
ax.set_title("Bucket A — Spread Sharpe over (λ_long/λ_short, DTE)")
fig.colorbar(im, ax=ax, label="Sharpe")
fig.tight_layout()
fig.savefig(ROOT / "heatmap_spread_sharpe.png", dpi=140)
plt.close(fig)
print(f"Saved heatmap: {ROOT / 'heatmap_spread_sharpe.png'}")

# Scatter: Sharpe vs N (coverage) with Pareto highlighted
fig, ax = plt.subplots(figsize=(9, 6))
colors = {"long_call": "tab:blue", "atm_call": "tab:green", "spread": "tab:orange"}
for arm, sub in cells.groupby("arm"):
    ax.scatter(sub["n"], sub["sharpe"], s=40, c=colors[arm], label=arm, alpha=0.85)
ax.plot(pareto["n"], pareto["sharpe"], "k--", lw=1, label="Pareto frontier")
ax.scatter(pareto["n"], pareto["sharpe"], s=140, facecolors="none", edgecolors="black", lw=1.5)
ax.set_xlabel("Coverage N (out of 382)")
ax.set_ylabel("Sharpe = (μ/σ) × √(252/hold)")
ax.set_title("Bucket A Instrument Sweep — Sharpe vs Coverage (49 cells)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(ROOT / "scatter_sharpe_vs_n.png", dpi=140)
plt.close(fig)
print(f"Saved scatter: {ROOT / 'scatter_sharpe_vs_n.png'}")

# Sensitivities — long calls
print("\n=== Long-call sensitivity: Sharpe by delta (avg across DTE) ===")
print(lc.groupby("delta")["sharpe"].agg(["mean", "std", "min", "max"]).round(4))
print("\n=== Long-call sensitivity: Sharpe by DTE (avg across delta) ===")
print(lc.groupby("dte")["sharpe"].agg(["mean", "std", "min", "max"]).round(4))

# Variance decomposition — does delta or DTE drive more variance?
lc_var_delta = lc.groupby("delta")["sharpe"].mean().var(ddof=0)  # between-delta variance of (DTE-averaged) Sharpe
lc_var_dte = lc.groupby("dte")["sharpe"].mean().var(ddof=0)
print(f"\nVariance of Sharpe across delta-means: {lc_var_delta:.6f}")
print(f"Variance of Sharpe across DTE-means:   {lc_var_dte:.6f}")
print(f"--> {'DTE' if lc_var_dte > lc_var_delta else 'delta'} drives more between-group variance in long-call Sharpe")

# Spread sensitivity: narrow vs wide
print("\n=== Spread sensitivity: Sharpe by (λ_short - λ_long) width ===")
sp["width"] = sp["lambda_short"] - sp["lambda_long"]
print(sp.groupby("width")["sharpe"].agg(["mean", "std", "min", "max"]).round(4))
print("\n=== Spread sensitivity: Sharpe by DTE ===")
print(sp.groupby("dte")["sharpe"].agg(["mean", "std", "min", "max"]).round(4))
print("\n=== Spread sensitivity: Sharpe by λ_long (long-leg distance) ===")
print(sp.groupby("lambda_long")["sharpe"].agg(["mean", "std", "min", "max"]).round(4))

# Spread vs long-call comparison under fair coverage normalization
print("\n=== Arm comparison (median Sharpe and sx_norm across cells) ===")
arm_cmp = cells.groupby("arm").agg(
    n_cells=("cell_id", "size"),
    median_sharpe=("sharpe", "median"),
    max_sharpe=("sharpe", "max"),
    median_sx_norm=("sx_norm", "median"),
    max_sx_norm=("sx_norm", "max"),
    median_n=("n", "median"),
).round(4)
print(arm_cmp)

# Save summary JSON
summary = {
    "n_cells": int(len(cells)),
    "top5_by_sx_norm": top5.to_dict(orient="records"),
    "best_pareto_cell": best_pareto.to_dict(),
    "pareto_frontier": pareto[["cell_id","arm","delta","dte","lambda_long","lambda_short",
                                "n","sharpe","sx_norm"]].to_dict(orient="records"),
    "long_call_sharpe_by_delta": lc.groupby("delta")["sharpe"].mean().to_dict(),
    "long_call_sharpe_by_dte":   lc.groupby("dte")["sharpe"].mean().to_dict(),
    "spread_sharpe_by_width":    sp.groupby("width")["sharpe"].mean().to_dict(),
    "spread_sharpe_by_dte":      sp.groupby("dte")["sharpe"].mean().to_dict(),
    "variance_long_call_delta_means": float(lc_var_delta),
    "variance_long_call_dte_means":   float(lc_var_dte),
    "arm_comparison": arm_cmp.to_dict(),
}
with open(ROOT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2, default=str)
print(f"\nSaved summary: {ROOT / 'summary.json'}")
