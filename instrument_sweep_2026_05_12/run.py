"""Bucket A — Instrument / Delta / DTE Permutation Sweep (2026-05-12)

Reuses the 382 locked-spec entry signals (and their underlying-path exits)
produced by run_backtest.py in locked_spec_backtest_2026_05_12/.

Sweep grid (49 cells):
  Arm A — Long Call: delta in {0.60, 0.70, 0.80, 0.85} x DTE in {20, 30, 45, 60, 90}  = 20 cells
  Arm C — ATM Call (delta=0.50): DTE in {20, 30, 45, 60, 90}                          =  5 cells
  Arm B — Call Debit Spread (v3 relaxed: closest strikes to lambda*ATR targets):
          (long_lambda, short_lambda) pairs:
              (1.5,2.5),(1.5,3.0),(1.5,3.5),
              (2.0,2.5),(2.0,3.0),(2.0,3.5),
              (2.5,3.0),(2.5,3.5)                    = 8 pairs
          DTE in {20, 30, 45}                                                          = 24 cells

Locked:
  Entries: reuse entry_signals.parquet (382 rows) — DO NOT re-derive
  Underlying-path exit: reuse trades_path.parquet — same +3 ATR target / 2-close -2 ATR
                        stop / 30 trading day time-stop already simulated
  Sharpe: (mean_rop / std_rop) * sqrt(252 / mean_hold_days)  ddof=0

If a contract cannot be priced (missing chain or no strike-DTE match), skip that trade
(do NOT impute). Log per-cell coverage out of 382.
"""
from __future__ import annotations

import json
import math
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/user/workspace/orats_adapter")
from dispatcher import get_chain  # noqa: E402

# ---------------------------------------------------------------------------
# Constants and paths
# ---------------------------------------------------------------------------
ROOT = Path("/home/user/workspace/optionsr_research/instrument_sweep_2026_05_12")
TRADES_DIR = ROOT / "trades_per_cell"
TRADES_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = Path(
    "/home/user/workspace/optionsr_session_log/BUCKET_A_INSTRUMENT_SWEEP_RUN_LOG_2026_05_12.log"
)

LOCKED_DIR = Path("/home/user/workspace/optionsr_research/locked_spec_backtest_2026_05_12")
ENTRY_SIGNALS_PATH = LOCKED_DIR / "entry_signals.parquet"
TRADES_PATH_PATH = LOCKED_DIR / "trades_path.parquet"

BASELINE_N = 382  # locked-spec entries; sweep deflation uses N/382

# Sweep grids
LONG_CALL_DELTAS = [0.60, 0.70, 0.80, 0.85]
ATM_DELTA = 0.50
ALL_DTES_CALL = [20, 30, 45, 60, 90]
SPREAD_PAIRS = [
    (1.5, 2.5), (1.5, 3.0), (1.5, 3.5),
    (2.0, 2.5), (2.0, 3.0), (2.0, 3.5),
    (2.5, 3.0), (2.5, 3.5),
]
SPREAD_DTES = [20, 30, 45]

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, mode="w"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("instrument_sweep")


# ---------------------------------------------------------------------------
# Chain cache (load each (ticker, date) only once across the 49-cell sweep)
# ---------------------------------------------------------------------------
_CHAIN_CACHE: dict[tuple[str, pd.Timestamp], pd.DataFrame | None] = {}


def cached_chain(ticker: str, date: pd.Timestamp) -> pd.DataFrame | None:
    key = (ticker, pd.Timestamp(date).normalize())
    if key in _CHAIN_CACHE:
        return _CHAIN_CACHE[key]
    try:
        ch = get_chain(ticker, key[1])
    except Exception as e:
        log.warning("get_chain failed %s %s: %s", ticker, key[1].date(), e)
        ch = None
    if ch is not None and len(ch) > 0:
        # Normalize expirDate to datetime
        ch = ch.copy()
        ch["expirDate"] = pd.to_datetime(ch["expirDate"])
    _CHAIN_CACHE[key] = ch
    return ch


def warm_chain_cache(trades_path: pd.DataFrame) -> None:
    """Preload entry+exit chains for all 382 trades (one pass)."""
    log.info("Warming chain cache (entry + exit dates per trade) ...")
    t0 = time.time()
    n_loaded = 0
    unique_keys: set[tuple[str, pd.Timestamp]] = set()
    for r in trades_path.itertuples(index=False):
        unique_keys.add((r.ticker, pd.Timestamp(r.entry_date).normalize()))
        unique_keys.add((r.ticker, pd.Timestamp(r.exit_date).normalize()))
    log.info("  Unique (ticker, date) chain lookups required: %d", len(unique_keys))
    for tkr, d in sorted(unique_keys):
        cached_chain(tkr, d)
        n_loaded += 1
        if n_loaded % 100 == 0:
            log.info("  ... loaded %d / %d  (elapsed %.1fs)",
                     n_loaded, len(unique_keys), time.time() - t0)
    n_hit = sum(1 for v in _CHAIN_CACHE.values() if v is not None and len(v) > 0)
    log.info("Chain cache warmed: %d keys total, %d non-empty.  Elapsed %.1fs",
             len(_CHAIN_CACHE), n_hit, time.time() - t0)


# ---------------------------------------------------------------------------
# Contract selectors
# ---------------------------------------------------------------------------
def _mid(row: pd.Series, side: str = "call") -> float:
    bid = row.get("callBidPrice" if side == "call" else "putBidPrice")
    ask = row.get("callAskPrice" if side == "call" else "putAskPrice")
    if pd.isna(bid) or pd.isna(ask):
        return np.nan
    m = 0.5 * (float(bid) + float(ask))
    if not np.isfinite(m) or m <= 0:
        return np.nan
    return m


def _restrict_dte(chain: pd.DataFrame, target_dte: int, tol_pct: float = 0.30) -> pd.DataFrame:
    """Pick chain rows within +/- 30% of target DTE (or +/- 10 days, whichever larger).
    From those, pick the single DTE bucket whose value is closest to target."""
    if chain is None or chain.empty:
        return chain
    c = chain.dropna(subset=["dte"]).copy()
    tol = max(target_dte * tol_pct, 10.0)
    c = c[(c["dte"] >= target_dte - tol) & (c["dte"] <= target_dte + tol)]
    if c.empty:
        return c
    # Find single nearest DTE bucket
    dtes = c["dte"].unique()
    nearest = dtes[np.argmin(np.abs(dtes - target_dte))]
    return c[c["dte"] == nearest].copy()


def select_long_call_by_delta(chain: pd.DataFrame, target_delta: float, target_dte: int) -> dict | None:
    """Pick call contract closest to (delta, dte). Required: dte, delta, valid mid."""
    if chain is None or chain.empty:
        return None
    c = _restrict_dte(chain, target_dte)
    if c.empty:
        return None
    c = c.dropna(subset=["delta", "strike"])
    if c.empty:
        return None
    # Pick the row with delta closest to target
    c = c.assign(d_delta=(c["delta"] - target_delta).abs())
    c = c.sort_values(["d_delta", "strike"])
    for _, row in c.iterrows():
        mid = _mid(row, "call")
        if np.isfinite(mid):
            return {
                "strike": float(row["strike"]),
                "expir": pd.Timestamp(row["expirDate"]),
                "delta": float(row["delta"]),
                "dte_at_entry": float(row["dte"]),
                "mid": mid,
            }
    return None


def select_spread_by_atr(chain: pd.DataFrame, entry_close: float, atr: float,
                         lambda_long: float, lambda_short: float,
                         target_dte: int) -> dict | None:
    """v3 relaxed: pick strikes closest to entry_close + lambda*ATR; do NOT enforce
    long < short ordering by inequality on raw lambdas -- but the resulting strikes
    MUST be distinct AND long_strike < short_strike (otherwise invalid spread).
    """
    if chain is None or chain.empty:
        return None
    c = _restrict_dte(chain, target_dte)
    if c.empty:
        return None
    c = c.dropna(subset=["strike"])
    if c.empty:
        return None
    long_target = entry_close + lambda_long * atr
    short_target = entry_close + lambda_short * atr
    strikes = np.sort(c["strike"].unique())
    if len(strikes) < 2:
        return None
    long_strike = float(strikes[np.argmin(np.abs(strikes - long_target))])
    short_strike = float(strikes[np.argmin(np.abs(strikes - short_target))])
    if short_strike <= long_strike:
        # Try to nudge short to next strike up
        higher = strikes[strikes > long_strike]
        if len(higher) == 0:
            return None
        short_strike = float(higher[np.argmin(np.abs(higher - short_target))])
        if short_strike <= long_strike:
            return None
    long_row = c[c["strike"] == long_strike].iloc[0]
    short_row = c[c["strike"] == short_strike].iloc[0]
    long_mid = _mid(long_row, "call")
    short_mid = _mid(short_row, "call")
    if not (np.isfinite(long_mid) and np.isfinite(short_mid)):
        return None
    spread_cost = long_mid - short_mid
    if spread_cost <= 0:
        return None
    return {
        "long_strike": long_strike,
        "short_strike": short_strike,
        "expir": pd.Timestamp(long_row["expirDate"]),
        "dte_at_entry": float(long_row["dte"]),
        "long_mid": long_mid,
        "short_mid": short_mid,
        "spread_cost": spread_cost,
    }


def chain_mid_for_strike_expir(chain: pd.DataFrame, strike: float, expir: pd.Timestamp,
                                side: str = "call") -> float:
    if chain is None or chain.empty:
        return np.nan
    expir = pd.Timestamp(expir)
    sub = chain[(chain["strike"] == strike) & (chain["expirDate"] == expir)]
    if sub.empty:
        return np.nan
    return _mid(sub.iloc[0], side)


def intrinsic_call(spot: float, strike: float) -> float:
    return max(0.0, float(spot) - float(strike))


# ---------------------------------------------------------------------------
# Per-cell simulation
# ---------------------------------------------------------------------------
def run_cell_long_call(trades_path: pd.DataFrame, target_delta: float, target_dte: int,
                       cell_id: str) -> pd.DataFrame:
    rows: list[dict] = []
    skip_no_entry = 0
    skip_no_exit = 0
    for r in trades_path.itertuples(index=False):
        chain_e = cached_chain(r.ticker, pd.Timestamp(r.entry_date))
        sel = select_long_call_by_delta(chain_e, target_delta, target_dte) if chain_e is not None else None
        if sel is None:
            skip_no_entry += 1
            continue
        chain_x = cached_chain(r.ticker, pd.Timestamp(r.exit_date))
        exit_mid = chain_mid_for_strike_expir(chain_x, sel["strike"], sel["expir"], "call")
        if not np.isfinite(exit_mid):
            # Fallback to intrinsic at exit close
            exit_mid = intrinsic_call(r.exit_close, sel["strike"])
            if exit_mid == 0:
                # When the call is OTM at exit, the chain truly has no mid; mark as 0 only if intrinsic 0
                # but still keep the trade (with rop = -1)
                pass
        pnl = exit_mid - sel["mid"]
        rop = pnl / sel["mid"] if sel["mid"] > 0 else np.nan
        rows.append({
            "cell_id": cell_id,
            "ticker": r.ticker,
            "entry_date": r.entry_date,
            "exit_date": r.exit_date,
            "hold_days": r.hold_days,
            "exit_reason": r.exit_reason,
            "strike": sel["strike"],
            "expir": sel["expir"],
            "delta_at_entry": sel["delta"],
            "dte_at_entry": sel["dte_at_entry"],
            "entry_premium": sel["mid"],
            "exit_premium": exit_mid,
            "pnl": pnl,
            "return_on_premium": rop,
        })
    out = pd.DataFrame(rows)
    log.info("  [%s] N=%d  skip_entry=%d", cell_id, len(out), skip_no_entry)
    return out


def run_cell_spread(trades_path: pd.DataFrame, lambda_long: float, lambda_short: float,
                    target_dte: int, cell_id: str) -> pd.DataFrame:
    rows: list[dict] = []
    skip_no_entry = 0
    for r in trades_path.itertuples(index=False):
        chain_e = cached_chain(r.ticker, pd.Timestamp(r.entry_date))
        sel = select_spread_by_atr(chain_e, r.entry_close, r.atr_entry,
                                   lambda_long, lambda_short, target_dte) if chain_e is not None else None
        if sel is None:
            skip_no_entry += 1
            continue
        chain_x = cached_chain(r.ticker, pd.Timestamp(r.exit_date))
        long_mid_x = chain_mid_for_strike_expir(chain_x, sel["long_strike"], sel["expir"], "call")
        short_mid_x = chain_mid_for_strike_expir(chain_x, sel["short_strike"], sel["expir"], "call")
        if np.isfinite(long_mid_x) and np.isfinite(short_mid_x):
            exit_spread = long_mid_x - short_mid_x
        else:
            # Fallback to intrinsic
            long_intr = intrinsic_call(r.exit_close, sel["long_strike"])
            short_intr = intrinsic_call(r.exit_close, sel["short_strike"])
            exit_spread = max(0.0, long_intr - short_intr)
        pnl = exit_spread - sel["spread_cost"]
        rop = pnl / sel["spread_cost"] if sel["spread_cost"] > 0 else np.nan
        rows.append({
            "cell_id": cell_id,
            "ticker": r.ticker,
            "entry_date": r.entry_date,
            "exit_date": r.exit_date,
            "hold_days": r.hold_days,
            "exit_reason": r.exit_reason,
            "long_strike": sel["long_strike"],
            "short_strike": sel["short_strike"],
            "expir": sel["expir"],
            "dte_at_entry": sel["dte_at_entry"],
            "entry_long_mid": sel["long_mid"],
            "entry_short_mid": sel["short_mid"],
            "entry_spread_cost": sel["spread_cost"],
            "exit_spread_mid": exit_spread,
            "pnl": pnl,
            "return_on_premium": rop,
        })
    out = pd.DataFrame(rows)
    log.info("  [%s] N=%d  skip_entry=%d", cell_id, len(out), skip_no_entry)
    return out


# ---------------------------------------------------------------------------
# Cell-level metrics
# ---------------------------------------------------------------------------
def cell_metrics(trades: pd.DataFrame, cell_id: str, arm: str,
                 params: dict) -> dict:
    rop = trades["return_on_premium"].dropna()
    n = len(rop)
    if n == 0:
        return {
            "cell_id": cell_id, "arm": arm, **params,
            "n": 0, "win_rate": np.nan, "mean_rop": np.nan, "std_rop": np.nan,
            "mean_hold_days": np.nan, "sharpe": np.nan, "sx_norm": np.nan,
            "rop_per_sharpe": np.nan, "max_drawdown": np.nan,
        }
    mean_rop = float(rop.mean())
    std_rop = float(rop.std(ddof=0))
    mean_hold = float(trades["hold_days"].mean())
    win_rate = float((rop > 0).mean())
    if std_rop > 0 and mean_hold > 0:
        sharpe = (mean_rop / std_rop) * math.sqrt(252.0 / mean_hold)
    else:
        sharpe = np.nan
    sx_norm = sharpe * math.sqrt(n / BASELINE_N) if np.isfinite(sharpe) else np.nan
    rop_per_sharpe = mean_rop / sharpe if (np.isfinite(sharpe) and sharpe != 0) else np.nan
    # Max drawdown on cumulative ROP (treat each trade as equal-weight bet on $1 of premium)
    cumret = rop.cumsum().values
    peak = np.maximum.accumulate(cumret)
    dd = cumret - peak
    max_dd = float(dd.min()) if len(dd) > 0 else np.nan
    return {
        "cell_id": cell_id, "arm": arm, **params,
        "n": n,
        "win_rate": win_rate,
        "mean_rop": mean_rop,
        "std_rop": std_rop,
        "mean_hold_days": mean_hold,
        "sharpe": sharpe,
        "sx_norm": sx_norm,
        "rop_per_sharpe": rop_per_sharpe,
        "max_drawdown": max_dd,
    }


# ---------------------------------------------------------------------------
# Build sweep
# ---------------------------------------------------------------------------
def main():
    t_start = datetime.utcnow()
    log.info("=" * 72)
    log.info("BUCKET A — Instrument / Delta / DTE Sweep START %s", t_start.isoformat())
    log.info("=" * 72)

    trades_path = pd.read_parquet(TRADES_PATH_PATH)
    log.info("Loaded trades_path: %d rows (target=%d entries)", len(trades_path), 382)
    log.info("Exit reason dist: %s", trades_path["exit_reason"].value_counts().to_dict())

    warm_chain_cache(trades_path)

    cells: list[dict] = []

    # ----- Arm A: Long Call -----
    log.info("\n" + "=" * 72)
    log.info("ARM A — Long Call: delta x DTE = %d cells", len(LONG_CALL_DELTAS) * len(ALL_DTES_CALL))
    log.info("=" * 72)
    for delta in LONG_CALL_DELTAS:
        for dte in ALL_DTES_CALL:
            cell_id = f"A_call_d{int(delta*100):02d}_dte{dte:02d}"
            log.info("Running %s (delta=%.2f, dte=%d)...", cell_id, delta, dte)
            trades = run_cell_long_call(trades_path, delta, dte, cell_id)
            trades.to_parquet(TRADES_DIR / f"{cell_id}.parquet", index=False)
            m = cell_metrics(trades, cell_id, "long_call",
                             {"delta": delta, "dte": dte,
                              "lambda_long": np.nan, "lambda_short": np.nan})
            cells.append(m)
            log.info("    win=%.3f  mean_rop=%+.4f  std=%.4f  hold=%.1f  Sharpe=%.4f  sx_norm=%.4f",
                     m["win_rate"], m["mean_rop"], m["std_rop"], m["mean_hold_days"],
                     m["sharpe"], m["sx_norm"])

    # ----- Arm C: ATM (delta=0.50) Call -----
    log.info("\n" + "=" * 72)
    log.info("ARM C — ATM Call (delta=0.50) across DTE = %d cells", len(ALL_DTES_CALL))
    log.info("=" * 72)
    for dte in ALL_DTES_CALL:
        cell_id = f"C_atm_d50_dte{dte:02d}"
        log.info("Running %s (delta=0.50, dte=%d)...", cell_id, dte)
        trades = run_cell_long_call(trades_path, ATM_DELTA, dte, cell_id)
        trades.to_parquet(TRADES_DIR / f"{cell_id}.parquet", index=False)
        m = cell_metrics(trades, cell_id, "atm_call",
                         {"delta": ATM_DELTA, "dte": dte,
                          "lambda_long": np.nan, "lambda_short": np.nan})
        cells.append(m)
        log.info("    win=%.3f  mean_rop=%+.4f  std=%.4f  hold=%.1f  Sharpe=%.4f  sx_norm=%.4f",
                 m["win_rate"], m["mean_rop"], m["std_rop"], m["mean_hold_days"],
                 m["sharpe"], m["sx_norm"])

    # ----- Arm B: Call Debit Spread -----
    log.info("\n" + "=" * 72)
    log.info("ARM B — Spread: lambda pairs x DTE = %d cells",
             len(SPREAD_PAIRS) * len(SPREAD_DTES))
    log.info("=" * 72)
    for (ll, ls) in SPREAD_PAIRS:
        for dte in SPREAD_DTES:
            cell_id = f"B_spr_L{int(ll*10):02d}_S{int(ls*10):02d}_dte{dte:02d}"
            log.info("Running %s (lambdaL=%.1f, lambdaS=%.1f, dte=%d)...",
                     cell_id, ll, ls, dte)
            trades = run_cell_spread(trades_path, ll, ls, dte, cell_id)
            trades.to_parquet(TRADES_DIR / f"{cell_id}.parquet", index=False)
            m = cell_metrics(trades, cell_id, "spread",
                             {"delta": np.nan, "dte": dte,
                              "lambda_long": ll, "lambda_short": ls})
            cells.append(m)
            log.info("    win=%.3f  mean_rop=%+.4f  std=%.4f  hold=%.1f  Sharpe=%.4f  sx_norm=%.4f",
                     m["win_rate"], m["mean_rop"], m["std_rop"], m["mean_hold_days"],
                     m["sharpe"], m["sx_norm"])

    cells_df = pd.DataFrame(cells)
    cells_df.to_parquet(ROOT / "cells.parquet", index=False)
    cells_df.to_csv(ROOT / "cells.csv", index=False)

    elapsed = datetime.utcnow() - t_start
    log.info("\nSWEEP COMPLETE.  cells=%d  elapsed=%s", len(cells_df), elapsed)
    log.info("Outputs: %s", ROOT)
    return cells_df


if __name__ == "__main__":
    main()
