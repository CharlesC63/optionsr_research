"""Task 1 — Regime Classifier Audit.

Step 1.1 Documents regime_tuple.py logic (done in markdown).
Step 1.2 Re-derive regime tuple for 10 random points using ONLY data <= (date-1 trading day).
Step 1.3 Component distributions + cross-tabs.
Step 1.4 Monthly time-series stability + 2026 YTD.
Writes REGIME_CLASSIFIER_AUDIT.md.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/home/user/workspace/optionsr_research/regime_audit_2026_05_12")
ROOT.mkdir(parents=True, exist_ok=True)
FM_PATH = Path(
    "/home/user/workspace/optionsr_research/feature_matrix_v3_regime_expanded_leakfree_plus_volume.parquet"
)
INDEX_PATH = Path(
    "/home/user/workspace/optionsr_research/data/index_close_2022_2026.parquet"
)
LOG_PATH = ROOT / "step1_audit.log"

# Test window from Standing Order
DATE_START = pd.Timestamp("2024-01-04")
DATE_END = pd.Timestamp("2026-05-07")

# Import regime_tuple
sys.path.insert(0, "/home/user/workspace/optionsr_research/src")
spec = importlib.util.spec_from_file_location(
    "regime_tuple",
    "/home/user/workspace/optionsr_research/src/optionsr_research/features/regime_tuple.py",
)
regime_tuple = importlib.util.module_from_spec(spec)
spec.loader.exec_module(regime_tuple)

log_lines: list[str] = []


def log(msg: str):
    print(msg)
    log_lines.append(msg)


def load_data():
    log("Loading feature matrix slim view")
    fm = pd.read_parquet(
        FM_PATH,
        columns=[
            "ticker", "date",
            "regime_trend", "regime_vol_level", "regime_trajectory",
            "regime_bucket_a_gate",
        ],
    )
    fm["date"] = pd.to_datetime(fm["date"])
    log(f"feature matrix rows={len(fm)}  tickers={fm['ticker'].nunique()}")
    log("Loading index close panel")
    idx = pd.read_parquet(INDEX_PATH)
    idx["date"] = pd.to_datetime(idx["date"])
    spx = idx[idx["ticker"] == "SPX"].sort_values("date").set_index("date")["close"]
    vix = idx[idx["ticker"] == "VIX"].sort_values("date").set_index("date")["close"]
    log(f"SPX bars={len(spx)} VIX bars={len(vix)}")
    return fm, spx, vix


def step_1_2_leakage_check(fm: pd.DataFrame, spx: pd.Series, vix: pd.Series):
    log("=" * 70)
    log("STEP 1.2 — leakage check: regenerate regime tuple from data <= (date - 1 trading day)")
    log("=" * 70)
    # Reduce feature matrix to one row per date (regime is broadcast)
    daily = (
        fm.drop_duplicates(subset=["date"])[
            ["date", "regime_trend", "regime_vol_level", "regime_trajectory",
             "regime_bucket_a_gate"]
        ]
        .sort_values("date")
        .reset_index(drop=True)
    )
    # Stay within test window for the random sample
    in_window = daily[(daily["date"] >= DATE_START) & (daily["date"] <= DATE_END)]
    rng = np.random.default_rng(42)
    sample = in_window.sample(10, random_state=rng.bit_generator).sort_values("date")
    log(f"Sampling 10 random dates from window {DATE_START.date()} -> {DATE_END.date()}")
    log(f"sample dates: {[str(d.date()) for d in sample['date']]}")

    # CASE A — using all data <= date (what stored value should match if computed at end of date)
    # CASE B — using all data <= date - 1 (true look-back, no lookahead at all)
    rows = []
    for _, r in sample.iterrows():
        d = r["date"]
        # CASE A: data up to and including bar d
        spx_a = spx.loc[:d]
        vix_a = vix.loc[:d]
        out_a = regime_tuple.compute_regime_tuple(vix_a, spx_a)
        a_row = out_a.loc[d]

        # CASE B: data strictly less than d (use bars whose date < d -> classifier from prior bar)
        spx_b = spx.loc[spx.index < d]
        vix_b = vix.loc[vix.index < d]
        out_b = regime_tuple.compute_regime_tuple(vix_b, spx_b)
        # No row for d in B; we compare the last available date's regime to the
        # stored value at d (i.e., the "yesterday classifier" applied to today)
        if len(out_b) == 0:
            continue
        b_row = out_b.iloc[-1]

        rows.append({
            "date": d.date(),
            "stored_trend": str(r["regime_trend"]),
            "stored_vol": str(r["regime_vol_level"]),
            "stored_traj": str(r["regime_trajectory"]),
            "stored_gate": bool(r["regime_bucket_a_gate"]),
            # case A (same-bar)
            "A_trend": str(a_row["regime_trend"]),
            "A_vol": str(a_row["regime_vol_level"]),
            "A_traj": str(a_row["regime_trajectory"]),
            "A_gate": bool(a_row["regime_bucket_a_gate"]),
            "A_match_full": (
                str(a_row["regime_trend"]) == str(r["regime_trend"]) and
                str(a_row["regime_vol_level"]) == str(r["regime_vol_level"]) and
                str(a_row["regime_trajectory"]) == str(r["regime_trajectory"]) and
                bool(a_row["regime_bucket_a_gate"]) == bool(r["regime_bucket_a_gate"])
            ),
            # case B (prior-bar)
            "B_trend": str(b_row["regime_trend"]),
            "B_vol": str(b_row["regime_vol_level"]),
            "B_traj": str(b_row["regime_trajectory"]),
            "B_gate": bool(b_row["regime_bucket_a_gate"]),
            "B_match_full": (
                str(b_row["regime_trend"]) == str(r["regime_trend"]) and
                str(b_row["regime_vol_level"]) == str(r["regime_vol_level"]) and
                str(b_row["regime_trajectory"]) == str(r["regime_trajectory"]) and
                bool(b_row["regime_bucket_a_gate"]) == bool(r["regime_bucket_a_gate"])
            ),
        })
    leak_df = pd.DataFrame(rows)
    leak_df.to_csv(ROOT / "leakage_sample_check.csv", index=False)
    a_match = int(leak_df["A_match_full"].sum())
    b_match = int(leak_df["B_match_full"].sum())
    log(f"CASE A (regenerated using close-of-bar SPX/VIX) match rate: {a_match}/10 full-tuple matches")
    log(f"CASE B (regenerated using prior-bar SPX/VIX only)   match rate: {b_match}/10 full-tuple matches")
    log("\n" + leak_df.to_string(index=False))
    return leak_df, a_match, b_match


def step_1_3_distributions(fm: pd.DataFrame):
    log("=" * 70)
    log("STEP 1.3 — distributions and cross-tabs over test window")
    log("=" * 70)
    # Restrict to test window AND universe drop will be handled later; here we
    # mirror the gate activation rate as reported in the brief (44096/89034).
    window = fm[(fm["date"] >= DATE_START) & (fm["date"] <= DATE_END)].copy()
    log(f"Bars in window 2024-01-04..2026-05-07: {len(window)}")
    log(f"Tickers in window: {window['ticker'].nunique()}")

    for col in ["regime_trend", "regime_vol_level", "regime_trajectory"]:
        vc = window[col].astype(str).value_counts(dropna=False)
        log(f"\n{col} value_counts:")
        log(vc.to_string())
        (ROOT / f"{col}_value_counts.csv").write_text(vc.to_csv())

    gate_vc = window["regime_bucket_a_gate"].fillna(False).astype(bool).value_counts()
    pct_true = float(window["regime_bucket_a_gate"].fillna(False).mean())
    log(f"\nregime_bucket_a_gate value_counts:\n{gate_vc.to_string()}")
    log(f"gate activation rate (window): {pct_true:.4%}")

    # Cross-tabs
    for col in ["regime_trend", "regime_vol_level", "regime_trajectory"]:
        ct = pd.crosstab(
            window[col].astype(str),
            window["regime_bucket_a_gate"].fillna(False).astype(bool),
            margins=True,
        )
        ct_rate = pd.crosstab(
            window[col].astype(str),
            window["regime_bucket_a_gate"].fillna(False).astype(bool),
            normalize="index",
        )
        log(f"\nCross-tab {col} x gate (counts):\n{ct.to_string()}")
        log(f"Cross-tab {col} x gate (row rates):\n{ct_rate.to_string()}")
        ct.to_csv(ROOT / f"crosstab_{col}_gate.csv")
        ct_rate.to_csv(ROOT / f"crosstab_{col}_gate_rates.csv")

    return {
        "bars_in_window": int(len(window)),
        "gate_true": int(window["regime_bucket_a_gate"].fillna(False).sum()),
        "gate_activation_rate": pct_true,
    }


def step_1_4_time_series(fm: pd.DataFrame):
    log("=" * 70)
    log("STEP 1.4 — gate activation rate by month")
    log("=" * 70)
    window = fm[(fm["date"] >= DATE_START) & (fm["date"] <= DATE_END)].copy()
    # Per-date (collapse across tickers — gate is broadcast)
    daily = (
        window.drop_duplicates(subset=["date"])[
            ["date", "regime_trend", "regime_vol_level", "regime_trajectory",
             "regime_bucket_a_gate"]
        ].sort_values("date").reset_index(drop=True)
    )
    daily["month"] = daily["date"].dt.to_period("M").astype(str)
    monthly = (
        daily.groupby("month")["regime_bucket_a_gate"]
        .agg(["size", "sum", "mean"])
        .rename(columns={"size": "trading_days", "sum": "gate_true_days", "mean": "gate_rate"})
        .reset_index()
    )
    log(f"\nMonthly gate activation:\n{monthly.to_string(index=False)}")
    monthly.to_csv(ROOT / "monthly_gate_activation.csv", index=False)

    # 2026 YTD breakout
    daily["year"] = daily["date"].dt.year
    yearly = (
        daily.groupby("year")["regime_bucket_a_gate"]
        .agg(["size", "sum", "mean"])
        .rename(columns={"size": "trading_days", "sum": "gate_true_days", "mean": "gate_rate"})
        .reset_index()
    )
    log(f"\nYearly gate activation:\n{yearly.to_string(index=False)}")
    yearly.to_csv(ROOT / "yearly_gate_activation.csv", index=False)

    # Sub-regime distribution in 2026 vs 2024-2025
    for split_yr, lbl in [(2026, "2026_YTD"), (None, "all")]:
        if split_yr is None:
            sub = daily
        else:
            sub = daily[daily["year"] == split_yr]
        for col in ["regime_trend", "regime_vol_level", "regime_trajectory"]:
            vc = sub[col].astype(str).value_counts()
            log(f"\n[{lbl}] {col}:\n{vc.to_string()}")

    return {
        "monthly": monthly.to_dict(orient="records"),
        "yearly": yearly.to_dict(orient="records"),
    }


def main():
    fm, spx, vix = load_data()
    leak_df, a_match, b_match = step_1_2_leakage_check(fm, spx, vix)
    dist = step_1_3_distributions(fm)
    ts = step_1_4_time_series(fm)

    summary = {
        "leakage_case_A_match": int(a_match),
        "leakage_case_B_match": int(b_match),
        "distribution": dist,
        "yearly_activation": ts["yearly"],
    }
    (ROOT / "step1_summary.json").write_text(json.dumps(summary, indent=2, default=str))

    LOG_PATH.write_text("\n".join(log_lines))
    log(f"\nLog written to {LOG_PATH}")


if __name__ == "__main__":
    main()
