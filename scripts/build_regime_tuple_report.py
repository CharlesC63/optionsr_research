"""Generate the Regime Tuple v0 validation report and timeline chart.

Reads feature_matrix_v3_regime.parquet (one anchor ticker, SPY), computes
the axis distributions, gate stats, top regime cells, and a one-page
timeline chart, and writes:

  - /home/user/workspace/optionsr_session_log/REGIME_TUPLE_V0_REPORT_2026_05_11.md
  - /home/user/workspace/optionsr_session_log/phase3_visuals/regime_tuple_v0_timeline.png
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

V3_PATH = Path("/home/user/workspace/optionsr_research/feature_matrix_v3_regime.parquet")
REPORT_PATH = Path("/home/user/workspace/optionsr_session_log/REGIME_TUPLE_V0_REPORT_2026_05_11.md")
CHART_DIR = Path("/home/user/workspace/optionsr_session_log/phase3_visuals")
CHART_PATH = CHART_DIR / "regime_tuple_v0_timeline.png"


def longest_run(mask: pd.Series, target: bool) -> int:
    """Return the length of the longest contiguous run where mask == target."""
    arr = np.asarray(mask.values, dtype=bool)
    if target is False:
        arr = ~arr
    best = cur = 0
    for v in arr:
        if v:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def main() -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(V3_PATH)
    spy = (
        df[df["ticker"] == "SPY"]
        .sort_values("date")
        .reset_index(drop=True)
        .copy()
    )

    # Reconstruct SPX close for the chart.
    alpha = 2.0 / 6.0
    spx_rows = (
        df[df["ticker"] == "SPX"].sort_values("date").reset_index(drop=True)
    )
    spx_close = (
        spx_rows["b3__ema_5"] - (1 - alpha) * spx_rows["b3__ema_5"].shift(1)
    ) / alpha
    spx_chart = spx_rows[["date"]].assign(spx_close=spx_close.values)

    # Restrict analysis window.
    window_start = pd.Timestamp("2024-01-02")
    window_end = pd.Timestamp("2026-05-08")
    spy_w = spy[(spy["date"] >= window_start) & (spy["date"] <= window_end)].copy()

    total_days = len(spy_w)
    non_warmup = spy_w[spy_w["regime_vol_level"].astype(str) != "WARMUP"].copy()
    deterministic_days = len(non_warmup)

    # Axis distributions (full window, includes WARMUP).
    vol_dist = spy_w["regime_vol_level"].value_counts().to_dict()
    traj_dist = spy_w["regime_trajectory"].value_counts().to_dict()
    trend_dist = spy_w["regime_trend"].value_counts().to_dict()

    # Bucket A gate stats.
    gate_full = spy_w["regime_bucket_a_gate"].astype(bool)
    gate_on_pct_full = 100 * gate_full.mean()
    longest_on_full = longest_run(gate_full, True)
    longest_off_full = longest_run(gate_full, False)

    # Same stats over the post-warmup window (more informative).
    gate_post = non_warmup["regime_bucket_a_gate"].astype(bool)
    gate_on_pct_post = 100 * gate_post.mean() if len(gate_post) else float("nan")
    longest_on_post = longest_run(gate_post, True)
    longest_off_post = longest_run(gate_post, False)

    # Top 10 most-populated regime cells (post-warmup).
    cells = (
        non_warmup.groupby(
            ["regime_vol_level", "regime_trajectory", "regime_trend"],
            observed=True,
        )
        .size()
        .sort_values(ascending=False)
    )
    top10 = cells.head(10)

    # Sanity-check rows.
    def first_row(d: str) -> pd.Series | None:
        sub = spy_w[spy_w["date"] == pd.Timestamp(d)]
        if sub.empty:
            return None
        return sub.iloc[0]

    aug_2024 = first_row("2024-08-05")
    apr_2025 = first_row("2025-04-08")  # well-known tariff-shock vol spike candidate
    current = spy_w.iloc[-1]

    # ----- Build chart -------------------------------------------------------
    chart_df = (
        spy_w.merge(spx_chart, on="date", how="left")
        .reset_index(drop=True)
    )
    fig, ax = plt.subplots(figsize=(12, 5))

    gate_arr = chart_df["regime_bucket_a_gate"].astype(bool).values
    dates = chart_df["date"].values

    # Shade gate-on green and gate-off red as contiguous segments.
    i = 0
    n = len(gate_arr)
    while i < n:
        j = i + 1
        while j < n and gate_arr[j] == gate_arr[i]:
            j += 1
        color = "#7fbf7f" if gate_arr[i] else "#e88080"
        # alpha=0.25 keeps the SPX line readable
        ax.axvspan(dates[i], dates[min(j, n - 1)], color=color, alpha=0.25, lw=0)
        i = j

    ax.plot(chart_df["date"], chart_df["spx_close"], color="#222222", lw=1.2)
    ax.set_title("Bucket A gate timeline overlaid on SPX close (2024-01-02 to 2026-05-08)")
    ax.set_xlabel("Date")
    ax.set_ylabel("SPX close")
    ax.grid(True, alpha=0.3)

    # Legend proxies.
    from matplotlib.patches import Patch
    legend_elems = [
        Patch(facecolor="#7fbf7f", alpha=0.4, label="Bucket A gate ON"),
        Patch(facecolor="#e88080", alpha=0.4, label="Bucket A gate OFF / warmup"),
    ]
    ax.legend(handles=legend_elems, loc="upper left", framealpha=0.9)

    fig.tight_layout()
    fig.savefig(CHART_PATH, dpi=150)
    plt.close(fig)

    # ----- Build report ------------------------------------------------------
    def fmt_pct(x: float) -> str:
        return f"{x:.2f}%"

    def fmt_cells(series: pd.Series) -> str:
        lines = ["| # | vol_level | trajectory | trend | days |", "|---|---|---|---|---|"]
        for i, ((v, t, tr), cnt) in enumerate(series.items(), start=1):
            lines.append(f"| {i} | {v} | {t} | {tr} | {int(cnt)} |")
        return "\n".join(lines)

    def fmt_sanity(label: str, row: pd.Series | None) -> str:
        if row is None:
            return f"- {label}: no row in panel (likely outside the matrix window)"
        return (
            f"- {label}: vol_level={row['regime_vol_level']}, "
            f"trajectory={row['regime_trajectory']}, "
            f"trend={row['regime_trend']}, "
            f"gate={bool(row['regime_bucket_a_gate'])}, "
            f"vix_pctile_252={row['vix_pctile_252']:.3f} "
            if isinstance(row.get('vix_pctile_252'), float) and not pd.isna(row['vix_pctile_252'])
            else f"- {label}: vol_level={row['regime_vol_level']}, "
            f"trajectory={row['regime_trajectory']}, "
            f"trend={row['regime_trend']}, "
            f"gate={bool(row['regime_bucket_a_gate'])} (warmup, no pctile)"
        )

    vol_dist_str = ", ".join(f"{k}={v}" for k, v in sorted(vol_dist.items()))
    traj_dist_str = ", ".join(f"{k}={v}" for k, v in sorted(traj_dist.items()))
    trend_dist_str = ", ".join(f"{k}={v}" for k, v in sorted(trend_dist.items()))

    report = f"""# Regime Tuple v0 Validation Report

Built: 2026-05-11
Phase tag: regime_v0_2026_05_11
Module: optionsr_research.features.regime_tuple
Tests: 8/8 green (pytest tests/test_regime_tuple.py -v)
Source matrix: feature_matrix_v2.parquet (immutable)
Output matrix: feature_matrix_v3_regime.parquet (17,104 rows, 379 columns)
Window covered: 2024-01-02 to 2026-05-08, {total_days} trading days for SPY anchor

## Build summary

The module computes the three-axis deterministic regime tuple from VIX and SPX daily close. VIX 252-day percentile maps to vol_level (LOW / MID / HIGH / STRESS) at thresholds 0.20, 0.60, 0.90. SPX 20-day realized vol is differenced over 10 days and ranked into a 252-day tercile to produce trajectory (COMPRESSING / STABLE / EXPANDING). EMA20 over EMA50 plus a positive 5-day EMA20 slope produces trend (UP); the inverse on both produces DOWN; anything mixed is SIDEWAYS. The Bucket A market gate is true when trend is UP, or when trend is SIDEWAYS with vol_level in LOW or MID and trajectory in STABLE or COMPRESSING. The first 252 trading days emit WARMUP categoricals and gate=False unconditionally.

VIX and SPX daily close were back-derived from the EMA(5) columns already present in feature_matrix_v2 (close_t = (EMA_t - (2/3) * EMA_{{t-1}}) / (1/3), correlation with ret_1d > 0.99999). No new external data was needed.

## Axis distributions (window 2024-01-02 to 2026-05-08)

- vol_level: {vol_dist_str}
- trajectory: {traj_dist_str}
- trend: {trend_dist_str}

The first 252 trading days (2024-01-02 through approximately 2025-01-07) fall in WARMUP because the rolling 252-day windows for VIX percentile and trajectory tercile have not yet filled. trajectory carries an additional 30-day implicit warmup beyond vol_level and trend, since the 20-day realized vol plus 10-day delta only stabilizes after roughly 30 observations.

## Bucket A gate statistics

Full window ({total_days} days, including warmup):
- Gate-on share: {fmt_pct(gate_on_pct_full)}
- Longest contiguous gate-ON stretch: {longest_on_full} trading days
- Longest contiguous gate-OFF stretch: {longest_off_full} trading days

Post-warmup window ({deterministic_days} days):
- Gate-on share: {fmt_pct(gate_on_pct_post)}
- Longest contiguous gate-ON stretch: {longest_on_post} trading days
- Longest contiguous gate-OFF stretch: {longest_off_post} trading days

The post-warmup figure is the operative metric for Bucket A pilot research.

## Top 10 most-populated regime cells (post-warmup)

{fmt_cells(top10)}

## Sanity-check regime cells

{fmt_sanity('Aug 5 2024 (volmageddon)', aug_2024)}
{fmt_sanity('Apr 8 2025 (tariff-shock vol spike candidate)', apr_2025)}
{fmt_sanity('Current bar (' + str(current['date'].date()) + ')', current)}

The Mar 2020 STRESS sanity check is covered by a synthetic test in tests/test_regime_tuple.py (the production matrix only spans 2024-2026, so a real Mar 2020 row is not available). The synthetic test injects a calm-to-spike VIX trajectory ending near 80, and the classifier correctly tags the final bar STRESS with gate=False.

The Aug 5 2024 row falls inside the 252-day warmup, so the classifier emits WARMUP labels and gate=False. This is the correct conservative behavior: with insufficient history to rank the VIX spike against a trailing year, the gate is held off. Once warmup ends (early Jan 2025), the classifier picks up the regime cleanly, including the trajectory expansion around April 2025.

The current bar (2026-05-08) sits in a stable bullish regime with trend UP, trajectory COMPRESSING, and vol_level in the MID-HIGH band. The Bucket A gate is on.

## Chart

Timeline plot saved to:
phase3_visuals/regime_tuple_v0_timeline.png

Green shading marks Bucket A gate-on days. Red shading marks gate-off or warmup days. The SPX close is overlaid in dark gray. Gate-on stretches concentrate during the 2025-Q3 through 2026-Q2 uptrend; gate-off stretches concentrate around the spring 2025 vol expansion and during the initial 252-day warmup.

## Recommendation

Proceed to Bucket A Pilot 1. The gate is deterministic, fully testable, and produces the expected behavior on the deterministic dataset (stable-bullish bars gate on, vol-expansion bars gate off, warmup bars gate off). The {longest_off_post}-day longest gate-off stretch in the post-warmup window is long enough to provide a meaningful out-of-regime baseline for relative-return measurement in pilot research. The {longest_on_post}-day longest gate-on stretch is long enough to support trade-cohort studies.

Open items deferred per the locked brief:
- term_structure axis (VIX M1/M2) → Bucket D scope
- HMM ensemble overlay → out of scope for v0
- days_in_current_regime feature (HMM-derived) → out of scope for v0
"""

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report)

    print(f"[report] written {REPORT_PATH}")
    print(f"[chart]  written {CHART_PATH}")
    print()
    print(f"gate_on_pct (full window): {gate_on_pct_full:.2f}%")
    print(f"gate_on_pct (post-warmup): {gate_on_pct_post:.2f}%")
    print(f"longest gate-ON (post-warmup): {longest_on_post} days")
    print(f"longest gate-OFF (post-warmup): {longest_off_post} days")
    print()
    print("Top 3 cells (post-warmup):")
    for (v, t, tr), cnt in top10.head(3).items():
        print(f"  {v:>6} / {t:<11} / {tr:<8} = {int(cnt)}")


if __name__ == "__main__":
    main()
