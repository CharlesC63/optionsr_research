"""Generate Pilot 1.5 visuals: per-feature IC bar chart + orthogonality heatmap."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESULTS_PATH = Path("/home/user/workspace/optionsr_research/bucket_a/pilot_1_5/results.parquet")
ORTHO_PATH = Path("/home/user/workspace/optionsr_research/bucket_a/pilot_1_5/orthogonality.parquet")
OUT_DIR = Path("/home/user/workspace/optionsr_session_log/phase3_visuals")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _short(name: str) -> str:
    """Shorten a feature name for axis labels."""
    return (
        name.replace("t0__", "")
            .replace("_distance_pct", "_dist_pct")
            .replace("_above_21ema", "_>_ema21")
    )


def plot_feature_ic_bar():
    res = pd.read_parquet(RESULTS_PATH)
    res = res.copy()
    res["short"] = res["feature"].map(_short)
    # Sort gamma walls first, then baseline, then random
    gamma_rows = res[res["feature"].str.startswith("t0__")].copy()
    base_rows = res[res["feature"] == "dist_to_21ema_atr"]
    rand_rows = res[res["feature"] == "_random_uniform"]
    ordered = pd.concat([gamma_rows, base_rows, rand_rows], ignore_index=True)

    ic = ordered["sample_a_ic"].to_numpy()
    lo = ordered["sample_a_ci_low"].to_numpy()
    hi = ordered["sample_a_ci_high"].to_numpy()
    err = np.vstack([ic - lo, hi - ic])
    labels = ordered["short"].tolist()
    n = len(ordered)
    x = np.arange(n)

    colors = []
    for _, r in ordered.iterrows():
        if r["feature"] == "dist_to_21ema_atr":
            colors.append("#888888")
        elif r["feature"] == "_random_uniform":
            colors.append("#cccccc")
        elif r["verdict"] == "STRONG":
            colors.append("#1f7a3f")
        elif r["verdict"] == "WEAK":
            colors.append("#c98a2b")
        else:
            colors.append("#3f6f9f")

    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=150)
    ax.bar(x, ic, color=colors, edgecolor="black", linewidth=0.6)
    ax.errorbar(x, ic, yerr=err, fmt="none", ecolor="black", capsize=4, lw=1.0)
    ax.axhline(0, color="black", lw=0.7)
    base_val = float(base_rows["sample_a_ic"].iloc[0]) if len(base_rows) else 0.0
    rand_val = float(rand_rows["sample_a_ic"].iloc[0]) if len(rand_rows) else 0.0
    ax.axhline(base_val, color="#888888", lw=1.0, ls="--", label=f"baseline dist_to_21ema_atr = {base_val:+.4f}")
    ax.axhline(rand_val, color="#cccccc", lw=1.0, ls=":", label=f"random control = {rand_val:+.4f}")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Path-IC (Spearman) vs forward 5-day return")
    n_obs = int(ordered["sample_a_n"].iloc[0]) if len(ordered) else 0
    ax.set_title(f"Bucket A Pilot 1.5 — gamma-wall Path-IC, ORATS-27 cohort\nSample A (regime-gate-on panel), N = {n_obs} rows, 95% bootstrap CI")
    ax.legend(loc="best", fontsize=8)
    ax.grid(axis="y", lw=0.3, alpha=0.5)
    fig.tight_layout()
    out_path = OUT_DIR / "bucket_a_pilot_1_5_feature_ic.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print("wrote", out_path)


def plot_orthogonality():
    m = pd.read_parquet(ORTHO_PATH)
    # Rename for compactness
    rename = {c: _short(c) for c in m.columns}
    m = m.rename(index=rename, columns=rename)
    fig, ax = plt.subplots(figsize=(9, 7.5), dpi=150)
    im = ax.imshow(m.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(m.shape[1]))
    ax.set_yticks(np.arange(m.shape[0]))
    ax.set_xticklabels(m.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(m.index, fontsize=8)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            if np.isnan(v):
                continue
            color = "white" if abs(v) > 0.5 else "black"
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7, color=color)
    ax.set_title("Bucket A Pilot 1.5 — orthogonality (Spearman) of gamma walls vs equity-side regime features\nORATS-27 cohort, Sample A")
    cbar = fig.colorbar(im, ax=ax, shrink=0.7)
    cbar.set_label("Spearman rho")
    fig.tight_layout()
    out_path = OUT_DIR / "bucket_a_pilot_1_5_orthogonality.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print("wrote", out_path)


if __name__ == "__main__":
    plot_feature_ic_bar()
    plot_orthogonality()
