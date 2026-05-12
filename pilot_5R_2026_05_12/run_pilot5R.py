"""Pilot 5R — RAF retest sweep (12 cells + 1 control) on Pilot 4 SHIP contract.

Standing order:
  - Re-read BUCKET_A_LOCKED_SPEC_2026_05_12.md (done)
  - Sharpe formula: (mean_rop / std_rop) * sqrt(252 / mean_hold_days)
  - Universe: 103 active tickers (ABT/BA/KO dropped), 2024-01-04..2026-05-07
  - Contract LOCKED to Pilot 4 SHIP: spr_L15_S25_dte20_exit_atr3_touch
  - Squeeze Ultra entry LOCKED.

Pilot 5's `f3_raf_major_buy_event` failed (N=120, deflated Sx 0.64) because a
single-bar event-day-only gate is too narrow. Pilot 5R re-tests the RAF family
with broader / softer / lookback-window / strength variants.

The master trades parquet is the Pilot 4 SHIP cell trades file (972 trades).
We import functions via importlib from pilot_5_2026_05_12/run_pilot5.py to
reuse the proven filter overlay pipeline (compute_metrics, write_cell,
sanity_check_master), with one critical addition:

  - Per-ticker rolling lookback over `raf__major_buy_event` for B/D2 cells.
    Sort by date per ticker, compute `.rolling(N).max()` (== .any()) on the
    full feature matrix BEFORE merging onto trades. This uses only past bars
    (inclusive of entry day's bar — `raf__major_buy_event` itself is computed
    end-of-day with shift, so the inclusive-of-entry window is leak-free).

Cells:
  CONTROL: ctrl_no_raf — unfiltered Pilot 4 SHIP master (N=972 expected)

  Family A — RAF regime as soft filter:
    A1_raf_state_gt0 — raf__state > 0
    A2_raf_state_ge1 — raf__state >= 1   (same as A1 for integer state but reported)
    A3_raf_state_ge2 — raf__state >= 2
    A4_raf_k2_bull   — raf__k2_regime == 1

  Family B — RAF event lookback:
    B1_raf_buy_last3  — raf__major_buy_event any of last 3 trading days
    B2_raf_buy_last5  — last 5 days
    B3_raf_buy_last10 — last 10 days

  Family C — RAF strength gates:
    C1_raf_buy_value_pos — raf__major_buy_event==1 AND raf__major_buy_value > 0
    C2_raf_hh_up         — raf__hh_up == 1
    C3_raf_adx_gt20      — raf__adx_value > 20

  Family D — Composite:
    D1_raf_state_pos_and_adx_gt20  — raf__state > 0 AND raf__adx_value > 20
    D2_raf_state_pos_and_buy_last5 — raf__state > 0 AND raf__major_buy_event
                                      fired in last 5 days
"""
from __future__ import annotations

import importlib.util
import json
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path("/home/user/workspace/optionsr_research/pilot_5R_2026_05_12")
TRADES_DIR = ROOT / "trades_per_cell"
SUMMARY_DIR = ROOT / "summary_per_cell"
LOG_PATH = ROOT / "logs" / "run_pilot5R.log"
for d in (TRADES_DIR, SUMMARY_DIR, LOG_PATH.parent):
    d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.FileHandler(LOG_PATH, mode="w"), logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("pilot5R")

BASELINE_N = 558
PILOT_4_BASELINE_SX_DEF = 1.9323569403228038
SHIP_BAR_DELTA = 0.10
SHIP_BAR = PILOT_4_BASELINE_SX_DEF + SHIP_BAR_DELTA  # 2.0324

PILOT_4_WINNER_TRADES = Path(
    "/home/user/workspace/optionsr_research/pilot_4_2026_05_12/trades_per_cell/"
    "spr_L15_S25_dte20_exit_atr3_touch.parquet"
)
FEATURE_MATRIX = Path(
    "/home/user/workspace/optionsr_research/feature_matrix_v3_regime_expanded_leakfree_plus_volume.parquet"
)
DROPPED_TICKERS = {"ABT", "BA", "KO"}

P4_HEADLINE = {
    "n": 972,
    "sharpe": 1.4641019475307808,
    "sx_deflated": 1.9323569403228038,
    "hit": 0.5277777777777778,
}


def _import(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Import Pilot 5 module for compute_metrics (audited Sharpe formula)
_p5 = _import(
    "_p5",
    "/home/user/workspace/optionsr_research/pilot_5_2026_05_12/run_pilot5.py",
)
compute_metrics = _p5.compute_metrics


# ---------------------------------------------------------------------------
# RAF rolling lookback (per ticker)
# ---------------------------------------------------------------------------
def build_raf_lookback_columns(fm: pd.DataFrame, windows=(3, 5, 10)) -> pd.DataFrame:
    """Add rolling-window .any() columns for raf__major_buy_event over the past
    N bars, inclusive of current bar. Sort per ticker by date first; use
    `.rolling(N).max()` on the int 0/1 column. min_periods=1 so early bars
    return whatever events have happened to date.

    Leak-free: raf__major_buy_event at bar T is computed at end-of-day T from
    bars up to and including T. The rolling window [T-N+1, T] uses only bars
    ≤ T, so this is safe to use as a same-day filter for an entry at T's
    next-open or T's close-based signal evaluation.
    """
    out = fm[["ticker", "date", "raf__major_buy_event"]].copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values(["ticker", "date"]).reset_index(drop=True)
    # Coerce to int (the column is already 0/1 int8 in feature matrix but be safe)
    evt = out["raf__major_buy_event"].fillna(0).astype("int8")
    out["raf__major_buy_event_int"] = evt
    for w in windows:
        col = f"raf__major_buy_event_last{w}"
        out[col] = (
            out.groupby("ticker", sort=False)["raf__major_buy_event_int"]
            .rolling(w, min_periods=1).max()
            .reset_index(level=0, drop=True)
            .astype("int8")
        )
    # Return only the new cols + keys
    keep = ["ticker", "date"] + [f"raf__major_buy_event_last{w}" for w in windows]
    return out[keep]


# ---------------------------------------------------------------------------
# Load master with RAF annotations
# ---------------------------------------------------------------------------
def load_master_with_raf() -> pd.DataFrame:
    log.info("Loading Pilot 4 SHIP winner trades from %s", PILOT_4_WINNER_TRADES)
    master = pd.read_parquet(PILOT_4_WINNER_TRADES)
    master = master[~master["ticker"].isin(DROPPED_TICKERS)].copy()
    master["entry_date"] = pd.to_datetime(master["entry_date"])
    log.info("Master trades: %d  unique tickers=%d", len(master), master["ticker"].nunique())

    log.info("Loading feature matrix RAF columns")
    raf_cols = [
        "ticker", "date",
        "raf__state", "raf__k2_regime", "raf__major_buy_event",
        "raf__major_buy_value", "raf__hh_up", "raf__adx_value",
    ]
    fm = pd.read_parquet(FEATURE_MATRIX, columns=raf_cols)
    fm["date"] = pd.to_datetime(fm["date"])

    # Build rolling-window features over the full feature matrix (leak-free).
    log.info("Building rolling-window RAF event-lookback columns (3/5/10)")
    lb = build_raf_lookback_columns(fm, windows=(3, 5, 10))

    # Merge static RAF cols at entry date
    static_cols = ["raf__state", "raf__k2_regime", "raf__major_buy_event",
                   "raf__major_buy_value", "raf__hh_up", "raf__adx_value"]
    annot = fm[["ticker", "date"] + static_cols].rename(columns={"date": "entry_date"})
    master = master.merge(annot, on=["ticker", "entry_date"], how="left", validate="m:1")

    # Merge lookback cols at entry date
    lb_cols = [c for c in lb.columns if c.startswith("raf__major_buy_event_last")]
    lb_annot = lb.rename(columns={"date": "entry_date"})
    master = master.merge(
        lb_annot[["ticker", "entry_date"] + lb_cols],
        on=["ticker", "entry_date"], how="left", validate="m:1",
    )

    # Audit any missing values
    miss = master[static_cols + lb_cols].isna().sum()
    log.info("Missing values per RAF col after merge:")
    for c, v in miss.items():
        if v > 0:
            log.info("  %s: %d NaN", c, int(v))
    log.info("Master fully annotated: rows=%d cols=%d", len(master), master.shape[1])
    return master


# ---------------------------------------------------------------------------
# Sanity: control reproduces Pilot 4 SHIP exactly
# ---------------------------------------------------------------------------
def sanity_check_master(master: pd.DataFrame) -> bool:
    m = compute_metrics(master)
    ok_n = m["n"] == P4_HEADLINE["n"]
    ok_sr = abs(m["sharpe"] - P4_HEADLINE["sharpe"]) < 1e-9
    ok_def = abs(m["sx_deflated_558"] - P4_HEADLINE["sx_deflated"]) < 1e-9
    ok_hit = abs(m["hit"] - P4_HEADLINE["hit"]) < 1e-9
    log.info("Master sanity: N match=%s Sharpe match=%s Sx_def match=%s hit match=%s",
             ok_n, ok_sr, ok_def, ok_hit)
    log.info("  Got: N=%d Sharpe=%.10f Sx=%.10f hit=%.10f",
             m["n"], m["sharpe"], m["sx_deflated_558"], m["hit"])
    log.info("  P4 : N=%d Sharpe=%.10f Sx=%.10f hit=%.10f",
             P4_HEADLINE["n"], P4_HEADLINE["sharpe"],
             P4_HEADLINE["sx_deflated"], P4_HEADLINE["hit"])
    return ok_n and ok_sr and ok_def and ok_hit


# ---------------------------------------------------------------------------
# Write cell helper — extends Pilot 5's write_cell with RAF diagnostics
# ---------------------------------------------------------------------------
def write_cell(cell_name: str, family: str, filter_desc: str, meta: dict,
               trades: pd.DataFrame, master_n: int = 972) -> dict:
    trades = trades.copy()
    trades["cell_id"] = cell_name
    trades.to_parquet(TRADES_DIR / f"{cell_name}.parquet", index=False)
    metrics = compute_metrics(trades)
    # RAF diagnostics
    raf_diag = {
        "avg_raf_state_at_entry": (
            float(trades["raf__state"].mean()) if "raf__state" in trades.columns
            and len(trades) > 0 else None
        ),
        "avg_raf_adx_at_entry": (
            float(trades["raf__adx_value"].mean()) if "raf__adx_value" in trades.columns
            and len(trades) > 0 else None
        ),
    }
    retention_pct = (metrics["n"] / master_n) if master_n > 0 else None
    summary = {
        "cell_name": cell_name,
        "family": family,
        "filter_desc": filter_desc,
        **meta,
        **metrics,
        **raf_diag,
        "retention_pct": retention_pct,
    }
    with open(SUMMARY_DIR / f"{cell_name}.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    log.info(
        "  %-40s N=%-4d Sharpe=%6.3f Sx_def=%6.3f hit=%.3f maxDD=%7.2f ret=%.3f",
        cell_name, metrics["n"],
        metrics["sharpe"] if metrics["sharpe"] is not None else float("nan"),
        metrics["sx_deflated_558"] if metrics["sx_deflated_558"] is not None else float("nan"),
        metrics["hit"] if metrics["hit"] is not None else float("nan"),
        metrics["max_dd"] if metrics["max_dd"] is not None else float("nan"),
        retention_pct if retention_pct is not None else float("nan"),
    )
    return summary


# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------
def run_control(master: pd.DataFrame) -> dict:
    log.info("=" * 70)
    log.info("CONTROL: ctrl_no_raf")
    log.info("=" * 70)
    return write_cell("ctrl_no_raf", "control", "no RAF filter (Pilot 4 SHIP)",
                      {}, master, master_n=len(master))


def run_family_A(master: pd.DataFrame) -> list[dict]:
    log.info("=" * 70)
    log.info("FAMILY A — RAF regime as soft filter")
    log.info("=" * 70)
    out = []
    out.append(write_cell(
        "A1_raf_state_gt0", "A_regime_soft", "raf__state > 0", {},
        master.loc[(master["raf__state"] > 0).fillna(False)], master_n=len(master)))
    out.append(write_cell(
        "A2_raf_state_ge1", "A_regime_soft", "raf__state >= 1", {},
        master.loc[(master["raf__state"] >= 1).fillna(False)], master_n=len(master)))
    out.append(write_cell(
        "A3_raf_state_ge2", "A_regime_soft", "raf__state >= 2", {},
        master.loc[(master["raf__state"] >= 2).fillna(False)], master_n=len(master)))
    out.append(write_cell(
        "A4_raf_k2_bull", "A_regime_soft", "raf__k2_regime == 1", {},
        master.loc[(master["raf__k2_regime"] == 1).fillna(False)], master_n=len(master)))
    return out


def run_family_B(master: pd.DataFrame) -> list[dict]:
    log.info("=" * 70)
    log.info("FAMILY B — RAF event lookback")
    log.info("=" * 70)
    out = []
    for w in (3, 5, 10):
        col = f"raf__major_buy_event_last{w}"
        cell = f"B{ {3:'1',5:'2',10:'3'}[w] }_raf_buy_last{w}"
        out.append(write_cell(
            cell, "B_event_lookback",
            f"raf__major_buy_event fired in last {w} trading days (inclusive)",
            {"lookback_days": w},
            master.loc[(master[col] == 1).fillna(False)], master_n=len(master)))
    return out


def run_family_C(master: pd.DataFrame) -> list[dict]:
    log.info("=" * 70)
    log.info("FAMILY C — RAF strength gates")
    log.info("=" * 70)
    out = []
    mask_c1 = (master["raf__major_buy_event"] == 1) & (master["raf__major_buy_value"] > 0)
    out.append(write_cell(
        "C1_raf_buy_value_pos", "C_strength",
        "raf__major_buy_event==1 AND raf__major_buy_value > 0", {},
        master.loc[mask_c1.fillna(False)], master_n=len(master)))
    out.append(write_cell(
        "C2_raf_hh_up", "C_strength", "raf__hh_up == 1", {},
        master.loc[(master["raf__hh_up"] == 1).fillna(False)], master_n=len(master)))
    out.append(write_cell(
        "C3_raf_adx_gt20", "C_strength", "raf__adx_value > 20", {},
        master.loc[(master["raf__adx_value"] > 20).fillna(False)], master_n=len(master)))
    return out


def run_family_D(master: pd.DataFrame) -> list[dict]:
    log.info("=" * 70)
    log.info("FAMILY D — Composite")
    log.info("=" * 70)
    out = []
    mask_d1 = (master["raf__state"] > 0) & (master["raf__adx_value"] > 20)
    out.append(write_cell(
        "D1_raf_state_pos_and_adx_gt20", "D_composite",
        "raf__state > 0 AND raf__adx_value > 20", {},
        master.loc[mask_d1.fillna(False)], master_n=len(master)))
    mask_d2 = (master["raf__state"] > 0) & (master["raf__major_buy_event_last5"] == 1)
    out.append(write_cell(
        "D2_raf_state_pos_and_buy_last5", "D_composite",
        "raf__state > 0 AND raf__major_buy_event in last 5 days", {},
        master.loc[mask_d2.fillna(False)], master_n=len(master)))
    return out


# ---------------------------------------------------------------------------
# Leaderboard
# ---------------------------------------------------------------------------
def write_leaderboard(all_summaries: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(all_summaries)
    # Sort by Sx_def descending; keep ctrl at top via stable index trick after sort
    df_out = df.copy()
    df_out = df_out.rename(columns={"sx_deflated_558": "Sx_def_558", "sharpe": "Sharpe"})
    cols = ["cell_name", "family", "filter_desc", "n", "Sharpe", "Sx_def_558",
            "hit", "mean_rop", "max_dd", "total_pnl", "retention_pct",
            "avg_raf_state_at_entry", "avg_raf_adx_at_entry",
            "exit_reason_breakdown"]
    cols = [c for c in cols if c in df_out.columns]
    df_out = df_out[cols]
    # Sort by Sx_def desc, NaN last
    df_out = df_out.sort_values("Sx_def_558", ascending=False, na_position="last")
    df_out.to_csv(ROOT / "leaderboard.csv", index=False)
    log.info("Wrote leaderboard.csv with %d rows", len(df_out))
    return df_out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    log.info("=" * 70)
    log.info("PILOT 5R — RAF RETEST SWEEP START")
    log.info("=" * 70)
    log.info("SHIP bar: Pilot 4 Sx_def (%.4f) + 0.10 = %.4f", PILOT_4_BASELINE_SX_DEF, SHIP_BAR)

    master = load_master_with_raf()
    ok = sanity_check_master(master)
    if not ok:
        log.error("MASTER SANITY CHECK FAILED — HALTING")
        with open(ROOT / "HALT_REASON.md", "w") as f:
            f.write("# HALT — Master sanity check failed\n\n"
                    "Pilot 5R `ctrl_no_raf` did not reproduce Pilot 4 SHIP numbers exactly.\n"
                    "Pipeline audit required before any results can be trusted.\n")
        raise SystemExit(1)
    log.info("Master sanity OK: reproduces Pilot 4 SHIP exactly")

    all_summaries: list[dict] = []
    all_summaries.append(run_control(master))
    all_summaries += run_family_A(master)
    all_summaries += run_family_B(master)
    all_summaries += run_family_C(master)
    all_summaries += run_family_D(master)

    log.info("Total cells: %d (1 control + 12 RAF cells)", len(all_summaries))
    lb = write_leaderboard(all_summaries)
    log.info("Leaderboard (full):\n%s",
             lb[["cell_name", "family", "n", "Sharpe", "Sx_def_558",
                 "hit", "max_dd", "retention_pct"]].to_string(index=False))

    log.info("Pilot 5R sweep elapsed=%.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
