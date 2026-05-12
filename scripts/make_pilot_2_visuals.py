"""Generate Pilot 2 visuals at 150 dpi."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OUT = Path("/home/user/workspace/optionsr_session_log/phase3_visuals")
OUT.mkdir(parents=True, exist_ok=True)

results = pd.read_parquet("/home/user/workspace/optionsr_research/bucket_a/pilot_2/results.parquet")
top25 = pd.read_parquet("/home/user/workspace/optionsr_research/bucket_a/pilot_2/top_25_orthogonal.parquet")
rho = pd.read_parquet("/home/user/workspace/optionsr_research/bucket_a/pilot_2/orthogonality_matrix.parquet")


# ---------------- Plot 1: top 25 IC bar chart ----------------
rc = results[results["is_random_control"]].iloc[0]
fig, ax = plt.subplots(figsize=(12, 9))
y = np.arange(len(top25))
ax.barh(y, top25["IC_A"], xerr=[top25["IC_A"] - top25["CI_A_lo"], top25["CI_A_hi"] - top25["IC_A"]],
        color="#2c7fb8", alpha=0.85, ecolor="#1c3f60", capsize=2, label="Measurement A IC (CI bars)")
# overlay measurement B IC point markers
ax.scatter(top25["IC_B"], y, marker="D", s=45, color="#d95f0e", label="Measurement B IC (558-trade)")
# random control band
ax.axvspan(rc["CI_A_lo"], rc["CI_A_hi"], color="grey", alpha=0.18, label=f"Random control 95pct CI ({rc['CI_A_lo']:+.3f},{rc['CI_A_hi']:+.3f})")
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(y)
ax.set_yticklabels(top25["feature"], fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("Spearman IC vs forward 5-day return")
ax.set_title("Bucket A Pilot 2 - Top 25 orthogonal features (rho_max=0.7)\nMeasurement A: 43,566 gate-on rows | Measurement B: 558 B-h=5 entries")
ax.legend(loc="lower right", fontsize=8)
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "bucket_a_pilot_2_top_25_ic.png", dpi=150)
plt.close(fig)


# ---------------- Plot 2: orthogonality heatmap ----------------
fig, ax = plt.subplots(figsize=(11, 10))
im = ax.imshow(rho.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")
ax.set_xticks(range(len(rho.index)))
ax.set_yticks(range(len(rho.index)))
ax.set_xticklabels(rho.index, rotation=90, fontsize=7)
ax.set_yticklabels(rho.index, fontsize=7)
ax.set_title("Top 25 orthogonal features - pairwise Spearman correlation\n(every off-diagonal cell has |rho| <= 0.7 by construction)")
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_label("Spearman rho")
fig.tight_layout()
fig.savefig(OUT / "bucket_a_pilot_2_orthogonality_heatmap.png", dpi=150)
plt.close(fig)


# ---------------- Plot 3: Measurement A vs B scatter ----------------
fig, ax = plt.subplots(figsize=(9, 8))
real = results[~results["is_random_control"]].dropna(subset=["IC_A", "IC_B"]).copy()
real["in_top25"] = real["feature"].isin(top25["feature"])
ax.scatter(real.loc[~real["in_top25"], "IC_A"], real.loc[~real["in_top25"], "IC_B"],
           s=10, alpha=0.35, color="grey", label="Other (~300)")
ax.scatter(real.loc[real["in_top25"], "IC_A"], real.loc[real["in_top25"], "IC_B"],
           s=55, color="#d95f0e", edgecolor="black", lw=0.5, label="Top 25 orthogonal")
# 1:1 line
lim = max(abs(real["IC_A"]).max(), abs(real["IC_B"]).max()) * 1.05
ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.7, alpha=0.6, label="1:1 line")
ax.axhline(0, color="k", lw=0.5)
ax.axvline(0, color="k", lw=0.5)
ax.set_xlabel("Measurement A IC (43,566 gate-on rows)")
ax.set_ylabel("Measurement B IC (558 B-h=5 trade entries)")
ax.set_title("Pilot 2 - IC alignment between full panel and trade sample\n(consistent sign in Q1+Q3 indicates the signal survives the entry filter)")
ax.legend(loc="lower right")
ax.grid(alpha=0.3)
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
fig.tight_layout()
fig.savefig(OUT / "bucket_a_pilot_2_ic_vs_trade_sample.png", dpi=150)
plt.close(fig)


# ---------------- Plot 4: top-25 category prefix distribution ----------------
def prefix(f: str) -> str:
    return f.split("__")[0] if "__" in f else f.split("_")[0]


counts = top25["feature"].map(prefix).value_counts()
fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(counts.index, counts.values, color="#2c7fb8", alpha=0.85, edgecolor="black")
for i, v in enumerate(counts.values):
    ax.text(i, v + 0.15, str(v), ha="center", fontsize=10)
ax.set_xlabel("Feature category prefix")
ax.set_ylabel("Count in top 25")
ax.set_title("Pilot 2 - top 25 orthogonal features by category prefix\n(tr_ = trend-state stack, sr_ = squeeze-rebound stack)")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "bucket_a_pilot_2_feature_category_distribution.png", dpi=150)
plt.close(fig)

print("wrote", OUT / "bucket_a_pilot_2_top_25_ic.png")
print("wrote", OUT / "bucket_a_pilot_2_orthogonality_heatmap.png")
print("wrote", OUT / "bucket_a_pilot_2_ic_vs_trade_sample.png")
print("wrote", OUT / "bucket_a_pilot_2_feature_category_distribution.png")
