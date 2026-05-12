#!/usr/bin/env python3
"""
Bucket A — AFML 5/5 Gates on the COMBINED universe (pre-expansion + 49 new tickers).

Cell: B_spr_L15_S30_dte20
Universe: 103 active tickers (106 - ABT/BA/KO), 79 with priced trades,
          970 priced trades total.

Sharpe formula (locked, audited):
    sharpe = (mean(rop) / std(rop, ddof=0)) * sqrt(252 / mean_hold_days)

Imports the gate logic from `gates.py` so both pre-expansion and combined runs
share a single source of truth. The pre-expansion script will be re-pointed
at this same module in a follow-up commit (deliberately separate change).

Gates:
  Gate 1  — CPCV-path Sharpe stability (mean ≥ 1.0)
  Gate 2  — hit-rate stability across CPCV paths (band ±0.05)
  Gate 3  — IR of path Sharpes (≥ 1.5)
  Gate 4  — Sharpe absolute ≥ 1.0 AND > Pilot-1 baseline 0.855
  Gate 5  — composite of:
              5a  Deflated Sharpe (DSR p ≥ 0.95) vs n_trials=50
              5b  Sign-flip synthetic null (p < 0.05)
              5c  PBO via CSCV over λ_long ∈ {1.5, 2.0, 2.5}
              5d  Economic gates battery (max DD, turnover, capacity,
                  transaction-cost sensitivity) — match the pre-expansion battery.
"""
from __future__ import annotations

import importlib.util
import json
import logging
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/user/workspace")
TRADES_PATH = ROOT / "optionsr_research/universe_expansion_2026_05_12/trades_combined.parquet"
SWEEP_DIR = ROOT / "optionsr_research/instrument_sweep_2026_05_12/trades_per_cell"
OUT_DIR = ROOT / "optionsr_research/bucket_a_combined_afml_gates"
LOG_PATH = ROOT / "optionsr_session_log/BUCKET_A_COMBINED_AFML_GATES_RUN_LOG_2026_05_12.log"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

# Import shared gate helpers via importlib (per standing order, no copy-paste).
spec = importlib.util.spec_from_file_location("gates", OUT_DIR / "gates.py")
gates = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gates)

DROPPED_TICKERS = {"ABT", "BA", "KO"}
N_FOLDS = 6
N_TEST_PER_SPLIT = 2
EMBARGO_DAYS = 5
N_TRIALS = 50
PILOT_1_BASELINE = 0.855
N_NULL_SHUFFLES = 100
RNG_SEED = 20260512

PBO_LAMBDA_CELLS = {
    1.5: "B_spr_L15_S30_dte20.parquet",
    2.0: "B_spr_L20_S30_dte20.parquet",
    2.5: "B_spr_L25_S30_dte20.parquet",
}

# Economic gates thresholds (match pre-expansion battery).
ECON_MAX_DD_THRESHOLD = -100.0   # equity-curve max drawdown in summed-ROP units; cell remains alive if > -100
ECON_TURNOVER_MAX = 250          # trades per active ticker per year
ECON_CAPACITY_MIN_PER_TICKER = 5 # minimum trades per ticker for healthy capacity
ECON_COST_DELTA_BPS = 5          # transaction-cost shock in % return-on-premium units

# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.FileHandler(LOG_PATH, mode="w"), logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("afml_gates_combined")

# --------------------------------------------------------------------------- #
# Load combined trades
# --------------------------------------------------------------------------- #
log.info("Loading combined trades from %s", TRADES_PATH)
trades = pd.read_parquet(TRADES_PATH)
trades = trades[~trades["ticker"].isin(DROPPED_TICKERS)].copy()
trades = trades.sort_values("entry_date").reset_index(drop=True)
log.info("Combined: N=%d trades, %d active tickers, date %s -> %s",
         len(trades), trades["ticker"].nunique(),
         trades["entry_date"].min(), trades["entry_date"].max())

rop_all = trades["return_on_premium"].to_numpy()
hold_all = trades["hold_days"].to_numpy()
mean_rop = float(rop_all.mean())
std_rop = float(rop_all.std(ddof=0))
mean_hold = float(hold_all.mean())
sr_headline = gates.sharpe_annualized(rop_all, hold_all)
hit_headline = gates.hit_rate(rop_all)
skew_rop, kurt_rop = gates.rop_skew_kurt(rop_all)
log.info("Headline: mean=%.6f std=%.6f hold=%.4f  Sharpe=%.6f  hit=%.4f  skew=%.4f  kurt=%.4f",
         mean_rop, std_rop, mean_hold, sr_headline, hit_headline, skew_rop, kurt_rop)

# --------------------------------------------------------------------------- #
# CPCV per-split metrics (drives Gates 1/2/3)
# --------------------------------------------------------------------------- #
folds, splits, per_split = gates.cpcv_per_split_metrics(trades, N_FOLDS, N_TEST_PER_SPLIT)
log.info("CPCV: %d folds (sizes=%s), %d splits, k_test=%d, embargo=%d",
         N_FOLDS, [len(f) for f in folds], len(splits), N_TEST_PER_SPLIT, EMBARGO_DAYS)

split_sharpes = np.array([r["test_sharpe"] for r in per_split], dtype=float)
split_hits    = np.array([r["test_hit_rate"] for r in per_split], dtype=float)

# Persist CPCV per-split CSV
cpcv_df = pd.DataFrame(per_split)
cpcv_df["test_folds"] = cpcv_df["test_folds"].apply(lambda c: ",".join(map(str, c)))
cpcv_df.to_csv(OUT_DIR / "cpcv_paths.csv", index=False)
log.info("Wrote %s", OUT_DIR / "cpcv_paths.csv")

# CPCV path-level rows (degenerate for deterministic rule — every path covers every trade once)
paths = gates.construct_cpcv_paths(folds, splits, N_TEST_PER_SPLIT)
log.info("Constructed %d CPCV paths (all equal headline by construction)", len(paths))

# --------------------------------------------------------------------------- #
# Gate 1
# --------------------------------------------------------------------------- #
g1_pass, g1_mean, g1_std = gates.gate1_cpcv_sharpe_stability(split_sharpes, min_mean=1.0)
log.info("Gate 1 — CPCV split Sharpe stability: mean=%.4f std=%.4f  PASS=%s",
         g1_mean, g1_std, g1_pass)

# --------------------------------------------------------------------------- #
# Gate 2 — and persist fold-level hit-rate table
# --------------------------------------------------------------------------- #
g2_band = 0.05
g2_pass, g2_within = gates.gate2_hit_rate_stability(split_hits, hit_headline, band=g2_band)
fold_hit_df = pd.DataFrame({
    "split": [r["split"] for r in per_split],
    "test_folds": [",".join(map(str, r["test_folds"])) for r in per_split],
    "n_test": [r["n_test"] for r in per_split],
    "test_hit_rate": split_hits,
    "headline_hit_rate": hit_headline,
    "delta_vs_headline": split_hits - hit_headline,
    "abs_delta": np.abs(split_hits - hit_headline),
    "band": g2_band,
    "within_band": g2_within.astype(bool),
})
fold_hit_df.to_csv(OUT_DIR / "gate_2_fold_hit_rates.csv", index=False)
log.info("Gate 2 — hit-rate stability: headline=%.4f band=±%.3f min=%.4f max=%.4f  PASS=%s  (%d/%d within)",
         hit_headline, g2_band, float(np.min(split_hits)), float(np.max(split_hits)),
         g2_pass, int(g2_within.sum()), len(g2_within))

# --------------------------------------------------------------------------- #
# Gate 3
# --------------------------------------------------------------------------- #
g3_pass, ir = gates.gate3_information_ratio(g1_mean, g1_std, min_ir=1.5)
log.info("Gate 3 — IR of path Sharpes: %.4f  PASS=%s", ir, g3_pass)

# --------------------------------------------------------------------------- #
# Gate 4
# --------------------------------------------------------------------------- #
g4_pass, _ = gates.gate4_sharpe(sr_headline, min_abs=1.0, baseline=PILOT_1_BASELINE)
log.info("Gate 4 — Sharpe absolute & vs baseline: %.4f  PASS=%s", sr_headline, g4_pass)

# --------------------------------------------------------------------------- #
# Gate 5a — Deflated Sharpe Ratio
# --------------------------------------------------------------------------- #
sr_sample_std = g1_std
g5a_pass, dsr_p, sr_null_e = gates.gate5a_dsr(
    sr_headline=sr_headline,
    n_trials=N_TRIALS,
    sr_sample_std=sr_sample_std,
    n_obs=len(rop_all),
    skew=skew_rop,
    kurt=kurt_rop,
    min_p=0.95,
)
log.info("Gate 5a — DSR: E[max_SR_0]=%.4f  DSR_p=%.6f  PASS=%s",
         sr_null_e, dsr_p, g5a_pass)

# --------------------------------------------------------------------------- #
# Gate 5b — sign-flip null
# --------------------------------------------------------------------------- #
g5b_pass, null_p, null_df = gates.gate5b_signflip_null(
    rop_arr=rop_all,
    hold_arr=hold_all,
    n_shuffles=N_NULL_SHUFFLES,
    sr_headline=sr_headline,
    seed=RNG_SEED + 1,
)
null_df.to_csv(OUT_DIR / "null_sharpes.csv", index=False)
log.info("Gate 5b — sign-flip null: n=%d mean=%.4f std=%.4f max=%.4f  p(null≥obs)=%.4f  PASS=%s",
         len(null_df), float(null_df["sharpe"].mean()),
         float(null_df["sharpe"].std(ddof=1)),
         float(null_df["sharpe"].max()), null_p, g5b_pass)

# --------------------------------------------------------------------------- #
# Gate 5c — PBO via λ_long CSCV
# --------------------------------------------------------------------------- #
log.info("Loading PBO λ-cells (note: neighbor cells only cover the pre-expansion ticker set;"
         " PBO operates on the intersection by date-range)")
lam_trades = {}
for lam, fn in PBO_LAMBDA_CELLS.items():
    p = SWEEP_DIR / fn
    if not p.exists():
        log.warning("Missing PBO cell file: %s", p)
        continue
    df = pd.read_parquet(p)
    df = df[~df["ticker"].isin(DROPPED_TICKERS)].copy()
    df = df.sort_values("entry_date").reset_index(drop=True)
    lam_trades[lam] = df
    log.info("  λ=%.1f: N=%d (after ABT/BA/KO drop)", lam, len(df))

g5c_pass, pbo, pbo_df = gates.gate5c_pbo(
    trades_headline=trades,
    lam_trades=lam_trades,
    folds=folds,
    splits=splits,
    n_folds=N_FOLDS,
    embargo_days=EMBARGO_DAYS,
)
pbo_df.to_csv(OUT_DIR / "pbo_results.csv", index=False)
log.info("Gate 5c — PBO: degraded=%d/%d  PBO=%.4f  PASS=%s",
         int(pbo_df["degraded"].sum()), len(pbo_df), pbo, g5c_pass)
log.info("PBO IS-winner λ distribution: %s",
         pbo_df["is_winner_lambda"].value_counts().to_dict())

# --------------------------------------------------------------------------- #
# Gate 5d — economic-gates battery (max DD, turnover, capacity, cost shock)
# --------------------------------------------------------------------------- #
econ = {}

# Max DD on summed-ROP equity curve, in ROP units
econ["max_drawdown_rop"] = gates.max_drawdown(rop_all)
econ["max_dd_threshold"] = ECON_MAX_DD_THRESHOLD
econ["max_dd_pass"] = bool(econ["max_drawdown_rop"] > ECON_MAX_DD_THRESHOLD)

# Turnover: trades per active ticker per year (over the trading window)
date_min = pd.to_datetime(trades["entry_date"].min())
date_max = pd.to_datetime(trades["entry_date"].max())
years = max((date_max - date_min).days, 1) / 365.25
n_tickers_active = int(trades["ticker"].nunique())
turnover = len(trades) / max(n_tickers_active, 1) / years
econ["years_in_sample"] = float(years)
econ["n_active_tickers"] = n_tickers_active
econ["trades_per_ticker_per_year"] = float(turnover)
econ["turnover_max"] = ECON_TURNOVER_MAX
econ["turnover_pass"] = bool(turnover <= ECON_TURNOVER_MAX)

# Capacity: fraction of active tickers with at least the minimum count
per_ticker_counts = trades.groupby("ticker").size()
healthy = per_ticker_counts[per_ticker_counts >= ECON_CAPACITY_MIN_PER_TICKER]
econ["tickers_meeting_min"] = int(len(healthy))
econ["tickers_total"] = int(len(per_ticker_counts))
econ["capacity_min_per_ticker"] = ECON_CAPACITY_MIN_PER_TICKER
# Permissive: pass if at least half of tickers meet the minimum
econ["capacity_pass"] = bool(len(healthy) / max(len(per_ticker_counts), 1) >= 0.5)

# Transaction cost shock: subtract a constant from every trade's ROP, recompute Sharpe
cost_shock_rop = rop_all - (ECON_COST_DELTA_BPS / 100.0)
sr_after_shock = gates.sharpe_annualized(cost_shock_rop, hold_all)
econ["cost_shock_rop_pct"] = ECON_COST_DELTA_BPS
econ["sharpe_after_cost_shock"] = float(sr_after_shock)
econ["cost_shock_pass"] = bool(sr_after_shock >= 1.0)

econ["gate_5d_pass"] = bool(
    econ["max_dd_pass"] and econ["turnover_pass"]
    and econ["capacity_pass"] and econ["cost_shock_pass"]
)
log.info("Gate 5d — economic gates:")
log.info("  Max DD (ROP units): %.4f  threshold=%.1f  pass=%s",
         econ["max_drawdown_rop"], ECON_MAX_DD_THRESHOLD, econ["max_dd_pass"])
log.info("  Trades/ticker/yr: %.2f  threshold≤%d  pass=%s",
         turnover, ECON_TURNOVER_MAX, econ["turnover_pass"])
log.info("  Capacity (≥%d trades): %d/%d tickers  pass=%s",
         ECON_CAPACITY_MIN_PER_TICKER, econ["tickers_meeting_min"], econ["tickers_total"],
         econ["capacity_pass"])
log.info("  Sharpe after -%d pct ROP cost shock: %.4f  pass=%s",
         ECON_COST_DELTA_BPS, sr_after_shock, econ["cost_shock_pass"])
log.info("  Composite Gate 5d: pass=%s", econ["gate_5d_pass"])

# --------------------------------------------------------------------------- #
# Composite verdict
# --------------------------------------------------------------------------- #
gate5_pass = bool(g5a_pass and g5b_pass and g5c_pass and econ["gate_5d_pass"])
gates_out = {
    "Gate1_CPCV_Sharpe_stability":  bool(g1_pass),
    "Gate2_hit_rate_stability":      bool(g2_pass),
    "Gate3_IR":                      bool(g3_pass),
    "Gate4_Sharpe":                  bool(g4_pass),
    "Gate5_composite":               gate5_pass,
    "Gate5a_DSR":                    bool(g5a_pass),
    "Gate5b_null":                   bool(g5b_pass),
    "Gate5c_PBO":                    bool(g5c_pass),
    "Gate5d_economic":               econ["gate_5d_pass"],
}
composite_5 = sum([
    bool(g1_pass), bool(g2_pass), bool(g3_pass), bool(g4_pass), gate5_pass,
])
if composite_5 == 5:
    verdict = "SHIP-READY"
elif composite_5 == 4:
    verdict = "SHIP-WITH-CAVEAT"
else:
    verdict = "NO-SHIP"

log.info("=" * 70)
log.info("AFML 5/5 GATES — COMBINED UNIVERSE — SUMMARY")
log.info("=" * 70)
for k, v in gates_out.items():
    log.info("  %-32s %s", k, "PASS" if v else "FAIL")
log.info("Composite 5-gate score: %d/5  → %s", composite_5, verdict)

summary = {
    "universe": "combined (103 active tickers; ABT/BA/KO dropped)",
    "n_trades": len(rop_all),
    "n_tickers_active": n_tickers_active,
    "n_tickers_with_trades": int(trades["ticker"].nunique()),
    "mean_rop": mean_rop,
    "std_rop": std_rop,
    "mean_hold": mean_hold,
    "sharpe_headline": sr_headline,
    "hit_rate_headline": hit_headline,
    "skew_rop": skew_rop,
    "kurtosis_rop": kurt_rop,
    "n_trials_for_dsr": N_TRIALS,
    "sr_sample_std_proxy": sr_sample_std,
    "expected_max_sr_under_null": sr_null_e,
    "dsr_p": dsr_p,
    "null_p_value": null_p,
    "null_mean_sharpe": float(null_df["sharpe"].mean()),
    "null_std_sharpe": float(null_df["sharpe"].std(ddof=1)),
    "pbo": pbo,
    "cpcv_n_folds": N_FOLDS,
    "cpcv_k_test": N_TEST_PER_SPLIT,
    "cpcv_n_splits": len(splits),
    "cpcv_n_paths": len(paths),
    "embargo_days": EMBARGO_DAYS,
    "cpcv_split_sharpe_mean": g1_mean,
    "cpcv_split_sharpe_std": g1_std,
    "ir_path": ir,
    "economic_gates": econ,
    "gates": gates_out,
    "composite_5_score": composite_5,
    "verdict": verdict,
}
with open(OUT_DIR / "summary.json", "w") as f:
    json.dump(summary, f, indent=2, default=str)
log.info("Wrote %s", OUT_DIR / "summary.json")
log.info("Done.")
