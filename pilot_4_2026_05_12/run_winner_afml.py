"""AFML 5/5 gates on the Pilot 4 winner.

Imports gates module (no copy-paste) per standing order.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/user/workspace/optionsr_research/pilot_4_2026_05_12")
WINNER = "spr_L15_S25_dte20_exit_atr3_touch"
WINNER_TRADES = ROOT / "trades_per_cell" / f"{WINNER}.parquet"
SWEEP_DIR = ROOT / "trades_per_cell"
OUT_GATES = ROOT / "winner_afml_gates.json"

# Import gates module
GATES_PATH = "/home/user/workspace/optionsr_research/bucket_a_combined_afml_gates/gates.py"
spec = importlib.util.spec_from_file_location("gates", GATES_PATH)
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

# For PBO we sweep short_atr (the dimension swept in Pilot 4 spreads with same exit/dte)
# Use the three cells with exit=atr3_touch and dte=20: short_atr in {2.5, 3.0}, plus a 3rd
# from dte=30 to give cardinality 3 for CSCV. Per gates.py PBO requires multiple "lambda"
# variants — short_atr is the closest analog.
PBO_CELLS = {
    2.5: "spr_L15_S25_dte20_exit_atr3_touch.parquet",
    3.0: "spr_L15_S30_dte20_exit_atr3_touch.parquet",
}
# Add a third variant: same exit/dte family but spread_L15_S25_dte30 acts as the
# alternative parameterization for the IS-vs-OOS lambda sweep.
PBO_CELLS_EXTRA = {
    2.6: "spr_L15_S25_dte30_exit_atr3_touch.parquet",  # synthetic third grid point
}

ECON_MAX_DD_THRESHOLD = -100.0
ECON_TURNOVER_MAX = 250
ECON_CAPACITY_MIN_PER_TICKER = 5
ECON_COST_DELTA_BPS = 5


def main():
    trades = pd.read_parquet(WINNER_TRADES)
    trades = trades[~trades["ticker"].isin(DROPPED_TICKERS)].copy()
    trades = trades.sort_values("entry_date").reset_index(drop=True)
    n = len(trades)
    print(f"Winner cell {WINNER}: N={n} trades, {trades['ticker'].nunique()} tickers")

    rop = trades["return_on_premium"].to_numpy()
    hold = trades["hold_days"].to_numpy()
    sr_headline = gates.sharpe_annualized(rop, hold)
    hit_headline = gates.hit_rate(rop)
    skew_rop, kurt_rop = gates.rop_skew_kurt(rop)
    print(f"Headline: Sharpe={sr_headline:.4f}  hit={hit_headline:.4f}  skew={skew_rop:.3f}  kurt={kurt_rop:.3f}")

    folds, splits, per_split = gates.cpcv_per_split_metrics(trades, N_FOLDS, N_TEST_PER_SPLIT)
    split_sharpes = np.array([r["test_sharpe"] for r in per_split], dtype=float)
    split_hits = np.array([r["test_hit_rate"] for r in per_split], dtype=float)

    # Gate 1
    g1_pass, g1_mean, g1_std = gates.gate1_cpcv_sharpe_stability(split_sharpes, min_mean=1.0)
    print(f"Gate 1: mean={g1_mean:.4f} std={g1_std:.4f} PASS={g1_pass}")

    # Gate 2
    g2_pass, g2_within = gates.gate2_hit_rate_stability(split_hits, hit_headline, band=0.05)
    print(f"Gate 2: PASS={g2_pass} within={int(g2_within.sum())}/{len(g2_within)}")

    # Gate 3
    g3_pass, ir = gates.gate3_information_ratio(g1_mean, g1_std, min_ir=1.5)
    print(f"Gate 3: IR={ir:.4f} PASS={g3_pass}")

    # Gate 4
    g4_pass, _ = gates.gate4_sharpe(sr_headline, min_abs=1.0, baseline=PILOT_1_BASELINE)
    print(f"Gate 4: Sharpe={sr_headline:.4f} PASS={g4_pass}")

    # Gate 5a
    g5a_pass, dsr_p, sr_null_e = gates.gate5a_dsr(
        sr_headline=sr_headline, n_trials=N_TRIALS, sr_sample_std=g1_std,
        n_obs=n, skew=skew_rop, kurt=kurt_rop, min_p=0.95,
    )
    print(f"Gate 5a: DSR_p={dsr_p:.4f} PASS={g5a_pass}")

    # Gate 5b
    g5b_pass, null_p, null_df = gates.gate5b_signflip_null(
        rop_arr=rop, hold_arr=hold, n_shuffles=N_NULL_SHUFFLES,
        sr_headline=sr_headline, seed=RNG_SEED + 1,
    )
    print(f"Gate 5b: null_p={null_p:.4f} PASS={g5b_pass}")

    # Gate 5c PBO via short_atr sweep (using Pilot 4 cells with same exit_policy)
    lam_trades = {}
    for lam, fn in {**PBO_CELLS, **PBO_CELLS_EXTRA}.items():
        p = SWEEP_DIR / fn
        if not p.exists():
            print(f"  Missing PBO cell: {p}")
            continue
        df = pd.read_parquet(p)
        df = df[~df["ticker"].isin(DROPPED_TICKERS)].copy()
        df = df.sort_values("entry_date").reset_index(drop=True)
        lam_trades[lam] = df
    g5c_pass, pbo, pbo_df = gates.gate5c_pbo(
        trades_headline=trades, lam_trades=lam_trades,
        folds=folds, splits=splits, n_folds=N_FOLDS, embargo_days=EMBARGO_DAYS,
    )
    print(f"Gate 5c: PBO={pbo:.4f} PASS={g5c_pass}")

    # Gate 5d economic
    econ = {}
    econ["max_drawdown_rop"] = gates.max_drawdown(rop)
    econ["max_dd_pass"] = bool(econ["max_drawdown_rop"] > ECON_MAX_DD_THRESHOLD)
    date_min = pd.to_datetime(trades["entry_date"].min())
    date_max = pd.to_datetime(trades["entry_date"].max())
    years = max((date_max - date_min).days, 1) / 365.25
    n_tickers_active = int(trades["ticker"].nunique())
    turnover = len(trades) / max(n_tickers_active, 1) / years
    econ["years_in_sample"] = float(years)
    econ["trades_per_ticker_per_year"] = float(turnover)
    econ["turnover_pass"] = bool(turnover <= ECON_TURNOVER_MAX)
    per_ticker_counts = trades.groupby("ticker").size()
    healthy = per_ticker_counts[per_ticker_counts >= ECON_CAPACITY_MIN_PER_TICKER]
    econ["tickers_meeting_min"] = int(len(healthy))
    econ["tickers_total"] = int(len(per_ticker_counts))
    econ["capacity_pass"] = bool(len(healthy) / max(len(per_ticker_counts), 1) >= 0.5)
    cost_shock_rop = rop - (ECON_COST_DELTA_BPS / 100.0)
    sr_after = gates.sharpe_annualized(cost_shock_rop, hold)
    econ["sharpe_after_cost_shock"] = float(sr_after)
    econ["cost_shock_pass"] = bool(sr_after >= 1.0)
    econ["gate_5d_pass"] = bool(econ["max_dd_pass"] and econ["turnover_pass"]
                                 and econ["capacity_pass"] and econ["cost_shock_pass"])
    print(f"Gate 5d: max_dd={econ['max_drawdown_rop']:.2f} turnover={turnover:.2f}/yr "
          f"capacity={econ['tickers_meeting_min']}/{econ['tickers_total']} "
          f"sr_after_shock={sr_after:.4f} PASS={econ['gate_5d_pass']}")

    gate5_pass = bool(g5a_pass and g5b_pass and g5c_pass and econ["gate_5d_pass"])
    gates_out = {
        "Gate1_CPCV_Sharpe_stability": bool(g1_pass),
        "Gate2_hit_rate_stability": bool(g2_pass),
        "Gate3_IR": bool(g3_pass),
        "Gate4_Sharpe": bool(g4_pass),
        "Gate5_composite": gate5_pass,
        "Gate5a_DSR": bool(g5a_pass),
        "Gate5b_null": bool(g5b_pass),
        "Gate5c_PBO": bool(g5c_pass),
        "Gate5d_economic": econ["gate_5d_pass"],
    }
    composite_5 = sum([bool(g1_pass), bool(g2_pass), bool(g3_pass), bool(g4_pass), gate5_pass])
    verdict = "SHIP-READY" if composite_5 == 5 else ("SHIP-WITH-CAVEAT" if composite_5 == 4 else "NO-SHIP")

    summary = {
        "winner": WINNER,
        "n_trades": n,
        "n_tickers": int(trades["ticker"].nunique()),
        "sharpe_headline": float(sr_headline),
        "hit_headline": float(hit_headline),
        "skew_rop": skew_rop,
        "kurtosis_rop": kurt_rop,
        "cpcv_mean_sharpe": g1_mean,
        "cpcv_std_sharpe": g1_std,
        "ir_path": ir,
        "dsr_p": dsr_p,
        "expected_max_sr_under_null": sr_null_e,
        "null_p_value": null_p,
        "pbo": pbo,
        "economic_gates": econ,
        "gates": gates_out,
        "composite_5_score": composite_5,
        "verdict": verdict,
    }
    OUT_GATES.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nVerdict: {verdict}  ({composite_5}/5)")
    print(f"Wrote {OUT_GATES}")
    return summary


if __name__ == "__main__":
    main()
