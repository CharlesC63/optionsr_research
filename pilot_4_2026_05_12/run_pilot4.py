"""Pilot 4 sweep: 24 spread + 3 long-call cells over 4 exit policies.

Imports (no copy/paste, per standing order):
  - entry build / path-sim from locked_spec_backtest_2026_05_12/run_backtest.py
  - spread + long-call pricing helpers from instrument_sweep_2026_05_12/run.py
  - combined-universe entry/path build from universe_expansion_2026_05_12/run_combined.py
  - exit policies from pilot_4_2026_05_12/exit_policies.py

Sharpe formula (locked): (mean_rop / std_rop) * sqrt(252 / mean_hold_days)
Universe: 103 active tickers (106 - ABT/BA/KO)
Date window: 2024-01-04 to 2026-05-07
DTE handling: "30+" maps to a 45-day pricing target with a >=30 floor when
selecting strikes (cell name uses literal "30plus").
"""
from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from datetime import datetime
from itertools import product

import numpy as np
import pandas as pd

# ---- Paths
ROOT = Path("/home/user/workspace/optionsr_research/pilot_4_2026_05_12")
TRADES_DIR = ROOT / "trades_per_cell"
SUMMARY_DIR = ROOT / "summary_per_cell"
PATH_DIR = ROOT / "trades_path_per_exit"
LOG_PATH = ROOT / "logs" / "run_pilot4.log"
for d in (TRADES_DIR, SUMMARY_DIR, PATH_DIR, LOG_PATH.parent):
    d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.FileHandler(LOG_PATH, mode="w"), logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("pilot4")

# Constants
BASELINE_N = 558
DROPPED_TICKERS = {"ABT", "BA", "KO"}
DATE_START = pd.Timestamp("2024-01-04")
DATE_END = pd.Timestamp("2026-05-07")

# Sweep cells
SPREAD_LONG_ATR = 1.5
SHORT_ATR_OPTS = [2.5, 3.0]
DTE_OPTS = [20, 30, 45]  # 45 stands in for "30+"
DTE_LABELS = {20: "20", 30: "30", 45: "30plus"}
EXIT_POLICIES_ORDER = ["atr3_touch", "trailing", "ema_cross", "squeeze_ultra_exit"]
LONG_CALL_DELTAS = [0.65, 0.70, 0.75]


def _import(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Import sibling modules (no copy-paste)
sys.path.insert(0, "/home/user/workspace/orats_adapter")
sys.path.insert(0, str(ROOT))
_combined = _import(
    "_combined",
    "/home/user/workspace/optionsr_research/universe_expansion_2026_05_12/run_combined.py",
)
_isweep = _import(
    "_isweep",
    "/home/user/workspace/optionsr_research/instrument_sweep_2026_05_12/run.py",
)
exit_pol = _import("exit_policies", str(ROOT / "exit_policies.py"))

ORATS_TICKERS_57 = _combined.ORATS_TICKERS_57
NEW_TICKERS_49 = _combined.NEW_TICKERS_49
UNIVERSE_ACTIVE = sorted(
    (set(ORATS_TICKERS_57) | set(NEW_TICKERS_49)) - DROPPED_TICKERS
)
log.info("Universe size active=%d", len(UNIVERSE_ACTIVE))

# Helpers reused
cached_chain = _isweep.cached_chain
select_spread_by_atr = _isweep.select_spread_by_atr
select_long_call_by_delta = _isweep.select_long_call_by_delta
chain_mid_for_strike_expir = _isweep.chain_mid_for_strike_expir
intrinsic_call = _isweep.intrinsic_call


# ---------------------------------------------------------------------------
# 1) Build entries (reuse from universe_expansion run_combined)
# ---------------------------------------------------------------------------
def build_entries_and_full_df():
    entries, df_full = _combined.build_combined_entry_table(UNIVERSE_ACTIVE)
    return entries, df_full


# ---------------------------------------------------------------------------
# 2) Path-simulate under a given exit policy
# ---------------------------------------------------------------------------
def simulate_path_with_policy(df: pd.DataFrame, entries: pd.DataFrame, policy_name: str) -> pd.DataFrame:
    fn = exit_pol.EXIT_POLICIES[policy_name]
    extras_cols = exit_pol.policy_extras(policy_name)
    grouped = {t: g.reset_index(drop=True) for t, g in df.groupby("ticker", sort=False)}
    rows: list[dict] = []
    for t, sub in entries.groupby("ticker", sort=False):
        bars = grouped.get(t)
        if bars is None:
            continue
        idx_of = {d: i for i, d in enumerate(bars["date"].values)}
        close_arr = bars["close"].to_numpy()
        high_arr = bars["high"].to_numpy()
        date_arr = bars["date"].to_numpy()
        extras_arrs = {col: bars[col].to_numpy() for col in extras_cols}
        for r in sub.itertuples(index=False):
            entry_idx = idx_of.get(r.date)
            if entry_idx is None:
                continue
            entry_close = float(r.entry_close)
            atr = float(r.atr_entry)
            # Forward window k=1..30 (positional from entry+1)
            end = min(entry_idx + exit_pol.TIME_STOP_DAYS, len(bars) - 1)
            if end <= entry_idx:
                continue
            fwd_high = high_arr[entry_idx + 1 : end + 1]
            fwd_close = close_arr[entry_idx + 1 : end + 1]
            extra = {}
            if "b3__ema_21" in extras_cols:
                extra["ema21_arr"] = extras_arrs["b3__ema_21"][entry_idx + 1 : end + 1]
            if "sqz_u__squeeze_type" in extras_cols:
                extra["squeeze_type_arr"] = extras_arrs["sqz_u__squeeze_type"][entry_idx + 1 : end + 1]
            if "sqz_u__momentum_color" in extras_cols:
                extra["hist_color_arr"] = extras_arrs["sqz_u__momentum_color"][entry_idx + 1 : end + 1]
            k, why = fn(entry_close, atr, fwd_high, fwd_close, extra=extra)
            if k is None:
                continue
            exit_pos = entry_idx + 1 + k
            rows.append({
                "ticker": t,
                "entry_date": r.date,
                "exit_date": date_arr[exit_pos],
                "entry_close": entry_close,
                "exit_close": float(close_arr[exit_pos]),
                "atr_entry": atr,
                "hold_days": exit_pos - entry_idx,
                "exit_reason": why,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3) Cell pricing — spread and long_call
# ---------------------------------------------------------------------------
def price_spread_cell(trades_path: pd.DataFrame, lam_long: float, lam_short: float,
                      dte_target: int, cell_id: str) -> pd.DataFrame:
    rows: list[dict] = []
    skip = 0
    for r in trades_path.itertuples(index=False):
        chain_e = cached_chain(r.ticker, pd.Timestamp(r.entry_date))
        sel = select_spread_by_atr(chain_e, r.entry_close, r.atr_entry,
                                   lam_long, lam_short, dte_target) if chain_e is not None else None
        if sel is None:
            skip += 1
            continue
        chain_x = cached_chain(r.ticker, pd.Timestamp(r.exit_date))
        long_mid_x = chain_mid_for_strike_expir(chain_x, sel["long_strike"], sel["expir"], "call")
        short_mid_x = chain_mid_for_strike_expir(chain_x, sel["short_strike"], sel["expir"], "call")
        if np.isfinite(long_mid_x) and np.isfinite(short_mid_x):
            exit_spread = long_mid_x - short_mid_x
        else:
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
    log.info("  %s priced N=%d skip=%d", cell_id, len(rows), skip)
    return pd.DataFrame(rows)


def price_long_call_cell(trades_path: pd.DataFrame, target_delta: float, target_dte: int,
                         cell_id: str) -> pd.DataFrame:
    rows: list[dict] = []
    skip = 0
    for r in trades_path.itertuples(index=False):
        chain_e = cached_chain(r.ticker, pd.Timestamp(r.entry_date))
        sel = select_long_call_by_delta(chain_e, target_delta, target_dte) if chain_e is not None else None
        if sel is None:
            skip += 1
            continue
        chain_x = cached_chain(r.ticker, pd.Timestamp(r.exit_date))
        exit_mid = chain_mid_for_strike_expir(chain_x, sel["strike"], sel["expir"], "call")
        if not np.isfinite(exit_mid):
            exit_mid = intrinsic_call(r.exit_close, sel["strike"])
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
    log.info("  %s priced N=%d skip=%d", cell_id, len(rows), skip)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4) Metrics
# ---------------------------------------------------------------------------
def cell_summary(trades: pd.DataFrame, meta: dict) -> dict:
    rop = trades["return_on_premium"].dropna()
    n = len(rop)
    if n == 0:
        return {**meta, "n": 0}
    mean_rop = float(rop.mean())
    std_rop = float(rop.std(ddof=0))
    mean_hold = float(trades["hold_days"].mean())
    win_rate = float((rop > 0).mean())
    sharpe = (mean_rop / std_rop) * math.sqrt(252.0 / mean_hold) if std_rop > 0 and mean_hold > 0 else float("nan")
    sx_def = sharpe * math.sqrt(n / BASELINE_N) if np.isfinite(sharpe) else float("nan")
    cumret = rop.cumsum().values
    peak = np.maximum.accumulate(cumret)
    max_dd = float((cumret - peak).min())
    total_pnl = float(trades["pnl"].sum())
    exit_dist = trades["exit_reason"].value_counts().to_dict()
    return {
        **meta,
        "n": int(n),
        "hit": win_rate,
        "mean_rop": mean_rop,
        "std_rop": std_rop,
        "mean_hold": mean_hold,
        "sharpe": float(sharpe) if np.isfinite(sharpe) else None,
        "sx_deflated_558": float(sx_def) if np.isfinite(sx_def) else None,
        "max_dd": max_dd,
        "total_pnl": total_pnl,
        "exit_reason_breakdown": {str(k): int(v) for k, v in exit_dist.items()},
    }


# ---------------------------------------------------------------------------
# 5) Main
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    log.info("=" * 70)
    log.info("PILOT 4 SWEEP START")
    log.info("=" * 70)

    # Step 1: entries
    entries, df_full = build_entries_and_full_df()
    log.info("Entries built: %d  tickers=%d", len(entries), entries["ticker"].nunique())
    entries.to_parquet(ROOT / "entry_signals.parquet", index=False)

    # Step 2: warm chain cache across all entry+exit dates (we'll use max horizon = 30d)
    # First produce one path per exit policy.
    paths_by_policy: dict[str, pd.DataFrame] = {}
    for pol in EXIT_POLICIES_ORDER:
        log.info("--- Simulating underlying path under exit=%s ---", pol)
        tp = simulate_path_with_policy(df_full, entries, pol)
        log.info("    paths=%d  exit_dist=%s",
                 len(tp), tp["exit_reason"].value_counts().to_dict())
        tp.to_parquet(PATH_DIR / f"trades_path_{pol}.parquet", index=False)
        paths_by_policy[pol] = tp

    # Warm chain cache: aggregate unique (ticker,date) pairs across all paths
    all_keys: set[tuple[str, pd.Timestamp]] = set()
    for pol, tp in paths_by_policy.items():
        for r in tp.itertuples(index=False):
            all_keys.add((r.ticker, pd.Timestamp(r.entry_date).normalize()))
            all_keys.add((r.ticker, pd.Timestamp(r.exit_date).normalize()))
    log.info("Warming chain cache: %d unique (ticker,date) lookups", len(all_keys))
    t_cache = time.time()
    for i, (tk, d) in enumerate(sorted(all_keys), 1):
        cached_chain(tk, d)
        if i % 500 == 0:
            log.info("  cache %d/%d  elapsed=%.0fs", i, len(all_keys), time.time() - t_cache)
    log.info("Cache warmed in %.0fs", time.time() - t_cache)

    # Step 3: run cells
    all_summaries: list[dict] = []

    # Family 1 — spread sweep
    for short_atr, dte, exit_p in product(SHORT_ATR_OPTS, DTE_OPTS, EXIT_POLICIES_ORDER):
        dte_lbl = DTE_LABELS[dte]
        cell_name = f"spr_L15_S{int(short_atr*10):02d}_dte{dte_lbl}_exit_{exit_p}"
        log.info("Running cell %s", cell_name)
        tp = paths_by_policy[exit_p]
        trades = price_spread_cell(tp, SPREAD_LONG_ATR, short_atr, dte, cell_name)
        trades.to_parquet(TRADES_DIR / f"{cell_name}.parquet", index=False)
        meta = {
            "cell_name": cell_name,
            "family": "spread",
            "exit_policy": exit_p,
            "long_atr": SPREAD_LONG_ATR,
            "short_atr": short_atr,
            "dte": dte_lbl,
            "delta": None,
        }
        s = cell_summary(trades, meta)
        with open(SUMMARY_DIR / f"{cell_name}.json", "w") as f:
            json.dump(s, f, indent=2, default=str)
        all_summaries.append(s)

    # Family 2 — long call delta sweep (exit=atr3_touch, dte=30)
    for delta in LONG_CALL_DELTAS:
        cell_name = f"lc_d{int(delta*100):02d}_dte30_exit_atr3"
        log.info("Running cell %s", cell_name)
        tp = paths_by_policy["atr3_touch"]
        trades = price_long_call_cell(tp, delta, 30, cell_name)
        trades.to_parquet(TRADES_DIR / f"{cell_name}.parquet", index=False)
        meta = {
            "cell_name": cell_name,
            "family": "long_call",
            "exit_policy": "atr3_touch",
            "long_atr": None,
            "short_atr": None,
            "dte": "30",
            "delta": delta,
        }
        s = cell_summary(trades, meta)
        with open(SUMMARY_DIR / f"{cell_name}.json", "w") as f:
            json.dump(s, f, indent=2, default=str)
        all_summaries.append(s)

    # Step 4: leaderboard
    df = pd.DataFrame(all_summaries)
    # exit percentages
    def pct(d, key):
        if not isinstance(d, dict):
            return None
        total = sum(d.values())
        if total == 0:
            return None
        return d.get(key, 0) / total
    df["exit_pct_policy"] = df["exit_reason_breakdown"].apply(lambda d: pct(d, "policy"))
    df["exit_pct_stop"] = df["exit_reason_breakdown"].apply(lambda d: pct(d, "stop"))
    df["exit_pct_time"] = df["exit_reason_breakdown"].apply(lambda d: pct(d, "time"))
    df["exit_pct_atr3"] = df.apply(
        lambda r: r["exit_pct_policy"] if r["exit_policy"] == "atr3_touch" else None, axis=1
    )
    df = df.sort_values("sx_deflated_558", ascending=False, na_position="last")
    cols = ["cell_name", "family", "exit_policy", "long_atr", "short_atr", "dte", "delta",
            "n", "sharpe", "sx_deflated_558", "hit", "max_dd", "total_pnl",
            "exit_pct_atr3", "exit_pct_stop", "exit_pct_time", "exit_pct_policy"]
    df_out = df[cols].rename(columns={"sx_deflated_558": "Sx_deflated", "sharpe": "Sharpe"})
    df_out.to_csv(ROOT / "leaderboard.csv", index=False)
    log.info("Wrote leaderboard.csv with %d rows", len(df_out))
    log.info("Top 5:\n%s", df_out.head(5).to_string(index=False))

    log.info("Sweep elapsed=%.1fs", time.time() - t0)
    return df_out


if __name__ == "__main__":
    main()
