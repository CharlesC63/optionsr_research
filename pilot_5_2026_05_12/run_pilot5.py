"""Pilot 5 sweep — ENTRY-SIDE filters on top of the Pilot 4 winner contract.

Standing order:
  - Re-read BUCKET_A_LOCKED_SPEC_2026_05_12.md (done)
  - Sharpe formula: (mean_rop / std_rop) * sqrt(252 / mean_hold_days)
  - Universe: 103 active tickers (ABT/BA/KO dropped universally), 2024-01-04..2026-05-07
  - Contract LOCKED to Pilot 4 winner: spr_L15_S25_dte20_exit_atr3_touch
    (long_atr=1.5, short_atr=2.5, dte=20, exit=atr3_touch)
  - DO NOT sweep contract params. Pilot 5 sweeps only ENTRY-SIDE filters.

Strategy:
  Master trades parquet is the Pilot 4 winner cell trades file (972 trades).
  Every Pilot 5 cell is a SUBSET of those trades:
    - Family 1 (dot_count_min in {5,7,10}, hist in {{0},{3},{0,3}}, dot_color in
      {{1,2,3},{2,3},{3}}): subset by columns already present in
      entry_signals.parquet (sqz_dot_count, hist_color, dot_color).
    - Family 2 (volume filter on top of P4 baseline): merge volume feature
      columns at entry date and apply binary mask.
    - Family 3 (confirmation filter on top of P4 baseline): merge confirmation
      columns at entry date and apply binary mask.

Sanity check: the Family 1 cell (dot_count_min=5, hist={0,3}, dot_color={1,2,3})
AND the Family 2 control AND Family 3 control with no filter all equal the
Pilot 4 winner exactly (N=972, Sharpe 1.4641, deflated 1.9324).
"""
from __future__ import annotations

import importlib.util
import json
import logging
import math
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path("/home/user/workspace/optionsr_research/pilot_5_2026_05_12")
TRADES_DIR = ROOT / "trades_per_cell"
SUMMARY_DIR = ROOT / "summary_per_cell"
LOG_PATH = ROOT / "logs" / "run_pilot5.log"
for d in (TRADES_DIR, SUMMARY_DIR, LOG_PATH.parent):
    d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.FileHandler(LOG_PATH, mode="w"), logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("pilot5")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASELINE_N = 558
PILOT_4_WINNER_TRADES = Path(
    "/home/user/workspace/optionsr_research/pilot_4_2026_05_12/trades_per_cell/"
    "spr_L15_S25_dte20_exit_atr3_touch.parquet"
)
PILOT_4_ENTRY_SIGNALS = Path(
    "/home/user/workspace/optionsr_research/pilot_4_2026_05_12/entry_signals.parquet"
)
FEATURE_MATRIX = Path(
    "/home/user/workspace/optionsr_research/feature_matrix_v3_regime_expanded_leakfree_plus_volume.parquet"
)
DROPPED_TICKERS = {"ABT", "BA", "KO"}

# Pilot 4 winner headline numbers for sanity check
P4_HEADLINE = {
    "n": 972,
    "sharpe": 1.4641019475307808,
    "sx_deflated": 1.9323569403228038,
    "hit": 0.5277777777777778,
}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics(trades: pd.DataFrame) -> dict:
    rop = trades["return_on_premium"].dropna()
    n = len(rop)
    if n == 0:
        return {
            "n": 0, "sharpe": None, "sx_deflated_558": None, "hit": None,
            "mean_rop": None, "std_rop": None, "mean_hold": None,
            "max_dd": None, "total_pnl": None,
            "exit_reason_breakdown": {},
        }
    mean_rop = float(rop.mean())
    std_rop = float(rop.std(ddof=0))
    mean_hold = float(trades["hold_days"].mean())
    win_rate = float((rop > 0).mean())
    sharpe = ((mean_rop / std_rop) * math.sqrt(252.0 / mean_hold)
              if std_rop > 0 and mean_hold > 0 else float("nan"))
    sx_def = sharpe * math.sqrt(n / BASELINE_N) if np.isfinite(sharpe) else float("nan")
    cumret = rop.cumsum().values
    peak = np.maximum.accumulate(cumret)
    max_dd = float((cumret - peak).min())
    total_pnl = float(trades["pnl"].sum())
    exit_dist = trades["exit_reason"].value_counts().to_dict()
    return {
        "n": int(n),
        "sharpe": float(sharpe) if np.isfinite(sharpe) else None,
        "sx_deflated_558": float(sx_def) if np.isfinite(sx_def) else None,
        "hit": win_rate,
        "mean_rop": mean_rop,
        "std_rop": std_rop,
        "mean_hold": mean_hold,
        "max_dd": max_dd,
        "total_pnl": total_pnl,
        "exit_reason_breakdown": {str(k): int(v) for k, v in exit_dist.items()},
    }


def write_cell(cell_name: str, family: str, meta: dict, trades: pd.DataFrame) -> dict:
    trades = trades.copy()
    trades["cell_id"] = cell_name
    trades.to_parquet(TRADES_DIR / f"{cell_name}.parquet", index=False)
    metrics = compute_metrics(trades)
    summary = {"cell_name": cell_name, "family": family, **meta, **metrics}
    with open(SUMMARY_DIR / f"{cell_name}.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    log.info(
        "  %-55s N=%-4d Sharpe=%6.3f Sx_def=%6.3f hit=%.3f max_dd=%7.2f",
        cell_name, metrics["n"],
        metrics["sharpe"] if metrics["sharpe"] is not None else float("nan"),
        metrics["sx_deflated_558"] if metrics["sx_deflated_558"] is not None else float("nan"),
        metrics["hit"] if metrics["hit"] is not None else float("nan"),
        metrics["max_dd"] if metrics["max_dd"] is not None else float("nan"),
    )
    return summary


# ---------------------------------------------------------------------------
# Load master trades + entry-time annotations
# ---------------------------------------------------------------------------
def load_master() -> pd.DataFrame:
    """Master = Pilot 4 winner trades (972 rows). Merge entry-time annotation cols."""
    log.info("Loading Pilot 4 winner trades from %s", PILOT_4_WINNER_TRADES)
    master = pd.read_parquet(PILOT_4_WINNER_TRADES)
    master = master[~master["ticker"].isin(DROPPED_TICKERS)].copy()
    master["entry_date"] = pd.to_datetime(master["entry_date"])
    log.info("Master trades: %d", len(master))

    log.info("Loading Pilot 4 entry_signals.parquet for dot/hist annotations")
    entries = pd.read_parquet(PILOT_4_ENTRY_SIGNALS)
    entries = entries[~entries["ticker"].isin(DROPPED_TICKERS)].copy()
    entries["date"] = pd.to_datetime(entries["date"])
    # Merge dot_color, hist_color, sqz_dot_count from entries on (ticker, entry_date)
    annot = entries[["ticker", "date", "sqz_dot_count", "dot_color", "hist_color"]]
    master = master.merge(
        annot.rename(columns={"date": "entry_date"}),
        on=["ticker", "entry_date"], how="left", validate="m:1"
    )
    miss = master[["sqz_dot_count", "dot_color", "hist_color"]].isna().sum().sum()
    if miss > 0:
        raise RuntimeError(f"Annotation merge missing {miss} values")
    log.info("Annotated master with dot_count/dot_color/hist_color")

    # Merge feature matrix columns for volume + confirm filters at entry date
    log.info("Loading feature matrix slim view for filter columns")
    fm_cols = [
        "ticker", "date",
        # volume
        "vol__zscore_20", "vol__ratio_sma50", "vol__dollar_volume",
        "obv_slope_20", "vol__vwap_distance",
        # confirmation
        "raf__major_buy_event", "b3__b3_bull",
        "ten_x__long_entry_bar", "hilo__up_signal_any_major",
    ]
    fm = pd.read_parquet(FEATURE_MATRIX, columns=fm_cols)
    fm["date"] = pd.to_datetime(fm["date"])
    master = master.merge(
        fm.rename(columns={"date": "entry_date"}),
        on=["ticker", "entry_date"], how="left", validate="m:1"
    )

    # Per-ticker dollar volume median for dollar-volume filter (whole period)
    dv_med = fm.groupby("ticker")["vol__dollar_volume"].median().rename("vol__dollar_volume_med_ticker")
    master = master.merge(dv_med, on="ticker", how="left")

    log.info("Master fully annotated: cols=%d", master.shape[1])
    return master


# ---------------------------------------------------------------------------
# Sanity: confirm master reproduces Pilot 4 winner numbers exactly
# ---------------------------------------------------------------------------
def sanity_check_master(master: pd.DataFrame) -> bool:
    m = compute_metrics(master)
    ok_n = m["n"] == P4_HEADLINE["n"]
    ok_sr = abs(m["sharpe"] - P4_HEADLINE["sharpe"]) < 1e-9
    ok_def = abs(m["sx_deflated_558"] - P4_HEADLINE["sx_deflated"]) < 1e-9
    ok_hit = abs(m["hit"] - P4_HEADLINE["hit"]) < 1e-9
    log.info("Master sanity: N match=%s Sharpe match=%s Sx_deflated match=%s hit match=%s",
             ok_n, ok_sr, ok_def, ok_hit)
    log.info("  Got: N=%d Sharpe=%.10f Sx=%.10f hit=%.10f",
             m["n"], m["sharpe"], m["sx_deflated_558"], m["hit"])
    log.info("  P4 : N=%d Sharpe=%.10f Sx=%.10f hit=%.10f",
             P4_HEADLINE["n"], P4_HEADLINE["sharpe"], P4_HEADLINE["sx_deflated"], P4_HEADLINE["hit"])
    return ok_n and ok_sr and ok_def and ok_hit


# ---------------------------------------------------------------------------
# Family 1 — Entry threshold sweep (27 cells)
# ---------------------------------------------------------------------------
DOT_COUNT_OPTS = [5, 7, 10]
HIST_COLOR_OPTS = {
    "h0":    {0},
    "h3":    {3},
    "h03":   {0, 3},
}
DOT_COLOR_OPTS = {
    "dc123": {1, 2, 3},
    "dc23":  {2, 3},
    "dc3":   {3},
}


def run_family1(master: pd.DataFrame) -> list[dict]:
    log.info("=" * 70)
    log.info("FAMILY 1 — ENTRY THRESHOLD SWEEP (27 cells)")
    log.info("=" * 70)
    summaries = []
    for dot_min, (hl, hs), (dl, ds) in product(
        DOT_COUNT_OPTS, HIST_COLOR_OPTS.items(), DOT_COLOR_OPTS.items()
    ):
        cell = f"f1_dot{dot_min}_{hl}_{dl}"
        mask = (
            (master["sqz_dot_count"] >= dot_min)
            & (master["hist_color"].isin(list(hs)))
            & (master["dot_color"].isin(list(ds)))
        )
        sub = master.loc[mask].copy()
        meta = {
            "dot_count_min": dot_min,
            "histogram_color_filter": sorted(hs),
            "dot_color_filter": sorted(ds),
        }
        s = write_cell(cell, "entry_threshold", meta, sub)
        summaries.append(s)
    return summaries


# ---------------------------------------------------------------------------
# Family 2 — Volume filter sweep (6 cells)
# ---------------------------------------------------------------------------
def run_family2(master: pd.DataFrame) -> list[dict]:
    log.info("=" * 70)
    log.info("FAMILY 2 — VOLUME FILTER SWEEP (6 cells)")
    log.info("=" * 70)
    summaries = []
    # Baseline P4 entry rule already imposed by master subset, so for the
    # volume sweep the master itself IS the control.
    cells = [
        ("f2_vol_control",       None,                                      "no_filter"),
        ("f2_vol_zscore20_pos",  master["vol__zscore_20"] > 0,              "vol__zscore_20 > 0"),
        ("f2_vol_ratio_sma50",   master["vol__ratio_sma50"] > 1.0,          "vol__ratio_sma50 > 1.0"),
        ("f2_vol_dollar_above_median",
            master["vol__dollar_volume"] > master["vol__dollar_volume_med_ticker"],
            "vol__dollar_volume > per_ticker_median"),
        ("f2_vol_obv_slope_pos", master["obv_slope_20"] > 0,                "obv_slope_20 > 0"),
        ("f2_vol_below_vwap",    master["vol__vwap_distance"] < 0,          "vol__vwap_distance < 0"),
    ]
    for cell, mask, desc in cells:
        if mask is None:
            sub = master.copy()
        else:
            sub = master.loc[mask.fillna(False)].copy()
        meta = {"filter_desc": desc}
        s = write_cell(cell, "volume_filter", meta, sub)
        summaries.append(s)
    return summaries


# ---------------------------------------------------------------------------
# Family 3 — Secondary confirmation sweep (4 cells)
# ---------------------------------------------------------------------------
def run_family3(master: pd.DataFrame) -> list[dict]:
    log.info("=" * 70)
    log.info("FAMILY 3 — SECONDARY CONFIRMATION SWEEP (4 cells)")
    log.info("=" * 70)
    summaries = []
    cells = [
        ("f3_raf_major_buy_event",   master["raf__major_buy_event"].astype("boolean").fillna(False).astype(bool),
            "raf__major_buy_event == True"),
        ("f3_b3_bull",               master["b3__b3_bull"].astype("boolean").fillna(False).astype(bool),
            "b3__b3_bull == True"),
        ("f3_ten_x_long_entry_bar",  master["ten_x__long_entry_bar"].astype("boolean").fillna(False).astype(bool),
            "ten_x__long_entry_bar == True"),
        ("f3_hilo_up_signal_any_major",
            master["hilo__up_signal_any_major"].astype("boolean").fillna(False).astype(bool),
            "hilo__up_signal_any_major == True"),
    ]
    for cell, mask, desc in cells:
        sub = master.loc[mask].copy()
        meta = {"filter_desc": desc}
        s = write_cell(cell, "confirmation", meta, sub)
        summaries.append(s)
    return summaries


# ---------------------------------------------------------------------------
# Leaderboard
# ---------------------------------------------------------------------------
def write_leaderboard(all_summaries: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(all_summaries)
    cols = ["cell_name", "family", "n", "sharpe", "sx_deflated_558", "hit",
            "mean_rop", "std_rop", "mean_hold", "max_dd", "total_pnl",
            "exit_reason_breakdown"]
    df_out = df[cols].rename(
        columns={"sx_deflated_558": "Sx_deflated", "sharpe": "Sharpe"}
    )
    df_out = df_out.sort_values("Sx_deflated", ascending=False, na_position="last")
    df_out.to_csv(ROOT / "leaderboard.csv", index=False)
    log.info("Wrote leaderboard.csv with %d rows", len(df_out))
    return df_out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    log.info("=" * 70)
    log.info("PILOT 5 SWEEP START")
    log.info("=" * 70)

    master = load_master()
    ok = sanity_check_master(master)
    if not ok:
        log.error("MASTER SANITY CHECK FAILED — HALTING")
        raise SystemExit(1)
    log.info("Master sanity OK: reproduces Pilot 4 winner exactly")

    all_summaries: list[dict] = []
    all_summaries += run_family1(master)
    all_summaries += run_family2(master)
    all_summaries += run_family3(master)

    log.info("Total cells: %d", len(all_summaries))
    lb = write_leaderboard(all_summaries)
    log.info("Top 10:\n%s",
             lb.head(10)[["cell_name", "family", "n", "Sharpe", "Sx_deflated",
                          "hit", "max_dd"]].to_string(index=False))

    # Family 2 control sanity confirmation
    ctrl = next(s for s in all_summaries if s["cell_name"] == "f2_vol_control")
    ok_ctrl = (
        ctrl["n"] == P4_HEADLINE["n"]
        and abs(ctrl["sharpe"] - P4_HEADLINE["sharpe"]) < 1e-9
        and abs(ctrl["sx_deflated_558"] - P4_HEADLINE["sx_deflated"]) < 1e-9
    )
    log.info("Family 2 control reproduces P4 winner: %s", ok_ctrl)

    # Also verify Family 1 baseline cell (dot5_h03_dc123) reproduces P4 winner
    f1_base = next(s for s in all_summaries if s["cell_name"] == "f1_dot5_h03_dc123")
    ok_f1_base = (
        f1_base["n"] == P4_HEADLINE["n"]
        and abs(f1_base["sharpe"] - P4_HEADLINE["sharpe"]) < 1e-9
    )
    log.info("Family 1 baseline cell f1_dot5_h03_dc123 reproduces P4 winner: %s", ok_f1_base)

    log.info("Pilot 5 sweep elapsed=%.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
