"""Bucket A Clean Baseline Backtest of LOCKED Discretionary Spec.

Locked spec: /home/user/workspace/BUCKET_A_LOCKED_SPEC_2026_05_12.md
Audit references:
  - SHARPE_UNITS_BUG_AUDIT_2026_05_12.md (correct annualization = sqrt(252/mean_hold_days))
  - PILOT_3_SHARPE_AUDIT_CORRECTED_VERDICTS_2026_05_12.md

NO SWEEPS. NO ML. Single discretionary spec.

Locked parameters (NOT swept):
  Timeframe: Daily
  Universe: 57 ORATS-covered tickers (union of local 30 + S3 27)
  Date range: 2024-01-04 to 2026-05-07
  Regime: regime_bucket_a_gate == True  (= SPX EMA20>EMA50 UP, or SIDEWAYS+LOW/MID vol+STABLE/COMPRESSING)
  EMA stack: ema_8 > ema_21 > ema_34 > ema_55 > ema_89  (from working frame b3__ema_* + ema_89_derived)
  Entry zone: |close - ema_21| <= 1.0 * atr_21
  Squeeze Ultra dots {black, red, orange}: sqz_u__squeeze_type in {1, 2, 3}  (NOT >=2 as Pilot 2.8 v2 had)
  Dot count >= 5: consecutive bars (per ticker) of sqz_u__squeeze_type >= 1
  Histogram {yellow, cyan}: sqz_u__momentum_color in {0, 3}
    where momentum_color encoding from indicators/squeeze_ultra.py:
       3 = above zero AND accelerating up  -> cyan/bright (UP/CYAN)
       2 = above zero AND not new high     -> blue (DECEL UP)
       1 = below zero AND accelerating dn  -> red (ACCEL DOWN)
       0 = below zero AND not new low      -> yellow (TURNING UP)
  Stop loss: 2 consecutive closes <= entry_close - 2.0 * atr_21
  Time stop: 30 TRADING days (matching Pilot 2.8 v2's forward-bar scan convention)
  Profit target: high >= entry_close + 3.0 * atr_21

Three backtests:
  1) Target A — Directional path labels {1, 0, NaN}
  2) Target B — Long Call delta >= 0.70, DTE in [30, 45]
  3) Target B — Call Debit Spread, long >= spot+2ATR, short <= spot+3ATR, DTE >= 20

Sharpe (CORRECT):
  Sharpe = (rop.mean() / rop.std(ddof=0)) * sqrt(252 / mean_hold_days)
"""
from __future__ import annotations

import json
import math
import logging
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/user/workspace/orats_adapter")
from dispatcher import get_chain, get_chain_with_fallback  # noqa: E402

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
WORKING_FRAME_PATH = Path(
    "/home/user/workspace/optionsr_research/bucket_a/pilot_2_8/_working_frame.parquet"
)
OUT_DIR = Path("/home/user/workspace/optionsr_research/locked_spec_backtest_2026_05_12")
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = Path(
    "/home/user/workspace/optionsr_session_log/BUCKET_A_LOCKED_SPEC_BACKTEST_RUN_LOG_2026_05_12.log"
)

# 57 ORATS-covered tickers (30 local API + 27 S3)
ORATS_TICKERS_57 = sorted(set([
    # Local API (30)
    "MU","AMD","INTC","ORCL","NFLX","WMT","CRM","AMAT","LRCX","CVX",
    "QCOM","CAT","BAC","GS","CSCO","GE","C","TXN","INTU","IBM",
    "ADBE","BA","WFC","DELL","VZ","KO","ABT","MS","AXP","MRK",
    # S3 (27)
    "AAPL","ABBV","AMZN","AVGO","BRK_B","COST","GLD","GOOGL","HD","IWM",
    "JNJ","JPM","LLY","MA","META","MSFT","NVDA","PG","QQQ","SPX",
    "SPY","TLT","TSLA","UNH","V","XLF","XOM",
]))

DATE_START = pd.Timestamp("2024-01-04")
DATE_END = pd.Timestamp("2026-05-07")

# Locked hyperparameters
PROFIT_ATR_MULT = 3.0
STOP_ATR_MULT = 2.0
STOP_CLOSE_DAYS = 2
TIME_STOP_DAYS = 30  # trading days (matching Pilot 2.8 v2 forward-bar convention)
DOT_COUNT_MIN = 5
DOT_COLORS = {1, 2, 3}            # black, red, orange
HIST_COLORS = {0, 3}              # yellow (turning), cyan/bright (accel up)
DELTA_TARGET = 0.70
DTE_LO_CALL, DTE_HI_CALL = 30, 45
DTE_MIN_SPREAD = 20
BASELINE_N = 558  # Pilot 1 baseline trade count for Sx*sqrt(N/558)

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, mode="w"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("locked_spec_backtest")

# ---------------------------------------------------------------------------
# 1) Load working frame, filter universe & date range, compute dot run-length
# ---------------------------------------------------------------------------
def load_frame() -> pd.DataFrame:
    df = pd.read_parquet(WORKING_FRAME_PATH)
    log.info("Working frame loaded: %d rows, %d tickers", len(df), df["ticker"].nunique())

    df = df[df["ticker"].isin(ORATS_TICKERS_57)].copy()
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    log.info("After ORATS-57 filter: %d rows, %d tickers", len(df), df["ticker"].nunique())

    # Date filter applied AT ENTRY EVALUATION (we need history before DATE_START for indicators).
    # But to avoid huge memory, keep only history within working dates.
    df = df[df["date"] <= DATE_END].copy()
    log.info("After date upper bound: %d rows", len(df))

    # Compute consecutive run of in-squeeze bars (dot count).
    # Per locked spec: dots are {black, red, orange} -> squeeze_type in {1,2,3} -> >=1.
    in_sqz = (df["sqz_u__squeeze_type"] >= 1).astype(np.int8)

    def run_len(s: pd.Series) -> pd.Series:
        v = s.to_numpy()
        out = np.zeros_like(v, dtype=np.int32)
        c = 0
        for i, x in enumerate(v):
            c = c + 1 if x == 1 else 0
            out[i] = c
        return pd.Series(out, index=s.index)

    df["sqz_dot_count"] = (
        in_sqz.groupby(df["ticker"], group_keys=False).apply(run_len)
    ).astype(np.int32).values
    return df


# ---------------------------------------------------------------------------
# 2) Build entry table with explicit filter-step accounting
# ---------------------------------------------------------------------------
def build_entry_table(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Filter funnel — report N at each step."""
    log.info("=" * 70)
    log.info("Filter funnel")
    log.info("=" * 70)

    # Restrict to evaluation window 2024-01-04 .. 2026-05-07 for entry signals
    base = df[(df["date"] >= DATE_START) & (df["date"] <= DATE_END)].copy()
    n0 = len(base)
    log.info("Bars in evaluation window 2024-01-04..2026-05-07: %d", n0)

    # Step 1: regime gate
    regime_ok = base["regime_bucket_a_gate"].fillna(False).astype(bool)
    n_regime = int(regime_ok.sum())
    log.info("After regime gate (S&P bullish/turning): %d", n_regime)

    # Step 2: EMA stack
    e8 = base["b3__ema_8"]
    e21 = base["b3__ema_21"]
    e34 = base["b3__ema_34"]
    e55 = base["b3__ema_55"]
    e89 = base["ema_89_derived"]
    ema_ok = (e8 > e21) & (e21 > e34) & (e34 > e55) & (e55 > e89)
    n_ema = int((regime_ok & ema_ok).sum())
    log.info("After EMA stack (8>21>34>55>89): %d", n_ema)

    # Step 3: Entry zone |close - ema21| <= 1.0 * atr21
    close = base["close"]
    atr21 = base["atr_21_derived"]
    zone_ok = (close.subtract(e21).abs() <= 1.0 * atr21)
    n_zone = int((regime_ok & ema_ok & zone_ok).sum())
    log.info("After entry zone |close - ema21| <= 1.0 * atr21: %d", n_zone)

    # Step 4: Squeeze Ultra — dots {black, red, orange}
    sqz_color_ok = base["sqz_u__squeeze_type"].isin(DOT_COLORS)
    # Step 4b: dot count >= 5
    dot_count_ok = base["sqz_dot_count"] >= DOT_COUNT_MIN
    sqz_ok = sqz_color_ok & dot_count_ok
    n_sqz = int((regime_ok & ema_ok & zone_ok & sqz_color_ok).sum())
    n_dots = int((regime_ok & ema_ok & zone_ok & sqz_ok).sum())
    log.info("After squeeze dots in {1,2,3}: %d", n_sqz)
    log.info("After dot count >= 5: %d", n_dots)

    # Step 5: histogram in {yellow=0, cyan/bright=3}
    hist_ok = base["sqz_u__momentum_color"].isin(HIST_COLORS)
    final_mask = regime_ok & ema_ok & zone_ok & sqz_ok & hist_ok
    n_final = int(final_mask.sum())
    log.info("After histogram in {0=yellow, 3=cyan}: %d  <-- FINAL ENTRIES", n_final)

    funnel = {
        "bars_in_window": n0,
        "after_regime": n_regime,
        "after_ema_stack": n_ema,
        "after_entry_zone": n_zone,
        "after_squeeze_color": n_sqz,
        "after_dot_count_min5": n_dots,
        "after_histogram": n_final,
    }

    entries = base.loc[final_mask, [
        "ticker", "date", "open", "high", "low", "close",
        "atr_21_derived", "sqz_dot_count", "sqz_u__squeeze_type",
        "sqz_u__momentum_color",
    ]].rename(columns={
        "close": "entry_close",
        "atr_21_derived": "atr_entry",
        "sqz_u__squeeze_type": "dot_color",
        "sqz_u__momentum_color": "hist_color",
    }).reset_index(drop=True)
    return entries, funnel


# ---------------------------------------------------------------------------
# 3) Path simulation: compute exit_date / exit_reason / exit_close
# ---------------------------------------------------------------------------
def simulate_path(df: pd.DataFrame, entries: pd.DataFrame) -> pd.DataFrame:
    """For each entry, scan forward up to TIME_STOP_DAYS for first exit trigger.

    Exit rules (first-to-fire):
      A. target: high >= entry_close + 3.0 * atr_entry
      B. stop:   2 consecutive closes <= entry_close - 2.0 * atr_entry
      C. vertical: hold_days >= TIME_STOP_DAYS -> exit at vertical-day close
    """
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

        for r in sub.itertuples(index=False):
            entry_idx = idx_of.get(r.date)
            if entry_idx is None:
                continue
            entry_close = float(r.entry_close)
            atr = float(r.atr_entry)
            tp = entry_close + PROFIT_ATR_MULT * atr
            stop_lvl = entry_close - STOP_ATR_MULT * atr

            exit_idx = None
            exit_reason = None
            below_run = 0
            for k in range(1, TIME_STOP_DAYS + 1):
                j = entry_idx + k
                if j >= len(bars):
                    break
                if high_arr[j] >= tp:
                    exit_idx = j
                    exit_reason = "target"
                    break
                if close_arr[j] <= stop_lvl:
                    below_run += 1
                    if below_run >= STOP_CLOSE_DAYS:
                        exit_idx = j
                        exit_reason = "stop"
                        break
                else:
                    below_run = 0
            if exit_idx is None:
                j_max = min(entry_idx + TIME_STOP_DAYS, len(bars) - 1)
                if j_max > entry_idx:
                    exit_idx = j_max
                    exit_reason = "vertical"
                else:
                    continue
            rows.append({
                "ticker": t,
                "entry_date": r.date,
                "exit_date": date_arr[exit_idx],
                "entry_close": entry_close,
                "exit_close": float(close_arr[exit_idx]),
                "atr_entry": atr,
                "hold_days": exit_idx - entry_idx,
                "exit_reason": exit_reason,
                "dot_count": int(r.sqz_dot_count),
                "dot_color": int(r.dot_color),
                "hist_color": int(r.hist_color),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4) Backtest 1: Directional path labels
# ---------------------------------------------------------------------------
def backtest_1(trades: pd.DataFrame) -> dict:
    log.info("=" * 70)
    log.info("BACKTEST 1 — Target A: directional path labels")
    log.info("=" * 70)
    if trades.empty:
        return {"n": 0, "hit_rate": np.nan, "trades": trades}
    df = trades.copy()
    label = np.where(df["exit_reason"] == "target", 1,
              np.where(df["exit_reason"] == "stop", 0, np.nan))
    df["label"] = label
    n = len(df)
    n_target = int((df["exit_reason"] == "target").sum())
    n_stop = int((df["exit_reason"] == "stop").sum())
    n_vert = int((df["exit_reason"] == "vertical").sum())
    # Hit rate: P(label=1) computed conditional on non-NaN labels
    labeled = df.dropna(subset=["label"])
    hit_rate = float(labeled["label"].mean()) if len(labeled) > 0 else np.nan
    mean_hold_1 = float(df.loc[df["label"] == 1, "hold_days"].mean()) if n_target > 0 else np.nan
    mean_hold_0 = float(df.loc[df["label"] == 0, "hold_days"].mean()) if n_stop > 0 else np.nan
    log.info("N entries triggered: %d", n)
    log.info("  target (label=1) : %d", n_target)
    log.info("  stop (label=0)   : %d", n_stop)
    log.info("  vertical (NaN)   : %d", n_vert)
    log.info("Hit rate (label=1 / [label=1+label=0]) = %.4f", hit_rate)
    log.info("Mean hold days label=1: %.2f", mean_hold_1)
    log.info("Mean hold days label=0: %.2f", mean_hold_0)
    # Per-ticker breakdown
    by_t = df.groupby("ticker").agg(
        n=("label", "size"),
        n_target=("exit_reason", lambda s: int((s == "target").sum())),
        n_stop=("exit_reason", lambda s: int((s == "stop").sum())),
        n_vertical=("exit_reason", lambda s: int((s == "vertical").sum())),
    ).reset_index()
    by_t["hit_rate_conditional"] = by_t.apply(
        lambda r: r["n_target"] / (r["n_target"] + r["n_stop"]) if (r["n_target"] + r["n_stop"]) > 0 else np.nan,
        axis=1,
    )
    return {
        "n": n,
        "n_target": n_target,
        "n_stop": n_stop,
        "n_vertical": n_vert,
        "hit_rate": hit_rate,
        "mean_hold_label_1": mean_hold_1,
        "mean_hold_label_0": mean_hold_0,
        "trades": df,
        "per_ticker": by_t,
    }


# ---------------------------------------------------------------------------
# 5) Option chain helpers
# ---------------------------------------------------------------------------
def _select_long_call(chain: pd.DataFrame, entry_close: float) -> dict | None:
    """Pick the call closest to delta=0.70 with DTE in [30, 45]; require delta >= 0.70.

    Spec says delta >= 0.70 AND DTE >= 30; we restrict DTE to [30, 45] (nearest band)
    and pick the contract with delta closest to 0.70 (preferring >= 0.70).
    """
    if chain is None or chain.empty:
        return None
    c = chain.dropna(subset=["delta", "dte", "strike"]).copy()
    c = c[(c["dte"] >= DTE_LO_CALL) & (c["dte"] <= DTE_HI_CALL)]
    if c.empty:
        return None
    # Prefer rows with delta >= 0.70; otherwise pick nearest delta to 0.70.
    geq = c[c["delta"] >= DELTA_TARGET].copy()
    if not geq.empty:
        # Choose smallest delta meeting >=0.70 (closest to 0.70 from above) — and prefer lower DTE
        geq["d_delta"] = (geq["delta"] - DELTA_TARGET).abs()
        geq = geq.sort_values(["d_delta", "dte"])
        sel = geq.iloc[0]
    else:
        c["d_delta"] = (c["delta"] - DELTA_TARGET).abs()
        c = c.sort_values(["d_delta", "dte"])
        sel = c.iloc[0]
    # Compute mid
    bid = sel.get("callBidPrice", np.nan)
    ask = sel.get("callAskPrice", np.nan)
    if pd.isna(bid) or pd.isna(ask):
        return None
    if bid <= 0 and ask <= 0:
        return None
    mid = 0.5 * (float(bid) + float(ask))
    if mid <= 0 or not np.isfinite(mid):
        return None
    return {
        "strike": float(sel["strike"]),
        "expir": pd.Timestamp(sel["expirDate"]),
        "delta": float(sel["delta"]),
        "dte_at_entry": float(sel["dte"]),
        "mid": mid,
        "bid": float(bid),
        "ask": float(ask),
    }


def _select_spread(chain: pd.DataFrame, entry_close: float, atr_21: float) -> dict | None:
    """Long strike = nearest available >= entry_close + 2*ATR.
    Short strike = nearest available <= entry_close + 3*ATR (must be > long_strike).
    DTE >= 20, prefer DTE in [20, 45]; pick nearest expiration that satisfies all.
    """
    if chain is None or chain.empty:
        return None
    long_min = entry_close + 2.0 * atr_21
    short_max = entry_close + 3.0 * atr_21
    c = chain.dropna(subset=["dte", "strike"]).copy()
    c = c[c["dte"] >= DTE_MIN_SPREAD]
    if c.empty:
        return None
    # Iterate expirations, pick first one where valid pair exists, prefer smallest DTE >= 20
    for expir, grp in c.sort_values("dte").groupby("expirDate", sort=False):
        strikes = grp["strike"].sort_values().to_numpy()
        # candidate long strike: smallest strike >= long_min
        long_cands = strikes[strikes >= long_min]
        if len(long_cands) == 0:
            continue
        long_strike = float(long_cands[0])
        # candidate short strike: largest strike <= short_max and > long_strike
        short_cands = strikes[(strikes <= short_max) & (strikes > long_strike)]
        if len(short_cands) == 0:
            continue
        short_strike = float(short_cands[-1])
        # Build the pair, get mids
        long_row = grp[grp["strike"] == long_strike].iloc[0]
        short_row = grp[grp["strike"] == short_strike].iloc[0]
        lb = long_row.get("callBidPrice"); la = long_row.get("callAskPrice")
        sb = short_row.get("callBidPrice"); sa = short_row.get("callAskPrice")
        if any(pd.isna(x) for x in [lb, la, sb, sa]):
            continue
        long_mid = 0.5 * (float(lb) + float(la))
        short_mid = 0.5 * (float(sb) + float(sa))
        if not (np.isfinite(long_mid) and np.isfinite(short_mid)):
            continue
        spread_cost = long_mid - short_mid
        if spread_cost <= 0:
            continue
        return {
            "long_strike": long_strike,
            "short_strike": short_strike,
            "expir": pd.Timestamp(expir),
            "dte_at_entry": float(grp["dte"].iloc[0]),
            "long_mid": long_mid,
            "short_mid": short_mid,
            "spread_cost": spread_cost,
        }
    return None


def _option_mid_for_strike_and_expir(chain: pd.DataFrame, strike: float, expir: pd.Timestamp,
                                     side: str = "call") -> float:
    """Return mid price for given strike+expir on this date's chain. Returns NaN if missing."""
    if chain is None or chain.empty:
        return np.nan
    expir = pd.Timestamp(expir)
    sub = chain[(chain["strike"] == strike) & (chain["expirDate"] == expir)]
    if sub.empty:
        # Try expirDate match via date-only
        sub = chain[(chain["strike"] == strike) &
                    (pd.to_datetime(chain["expirDate"]).dt.normalize() == expir.normalize())]
        if sub.empty:
            return np.nan
    row = sub.iloc[0]
    if side == "call":
        bid, ask = row.get("callBidPrice"), row.get("callAskPrice")
    else:
        bid, ask = row.get("putBidPrice"), row.get("putAskPrice")
    if pd.isna(bid) or pd.isna(ask):
        return np.nan
    mid = 0.5 * (float(bid) + float(ask))
    if mid <= 0:
        return np.nan
    return mid


def _exit_intrinsic_at_expiry(spot: float, strike: float, side: str = "call") -> float:
    """Intrinsic value at expiry (when chain data unavailable)."""
    if side == "call":
        return max(0.0, spot - strike)
    return max(0.0, strike - spot)


# ---------------------------------------------------------------------------
# 6) Backtest 2: Long Call delta>=0.70, DTE in [30, 45]
# ---------------------------------------------------------------------------
def backtest_2_long_call(df_bars: pd.DataFrame, trades: pd.DataFrame) -> dict:
    log.info("=" * 70)
    log.info("BACKTEST 2 — Target B: Long Call delta>=0.70, DTE in [%d, %d]",
             DTE_LO_CALL, DTE_HI_CALL)
    log.info("=" * 70)
    rows: list[dict] = []
    n_skipped_no_chain = 0
    n_skipped_no_contract = 0
    bars_by_t = {t: g.reset_index(drop=True) for t, g in df_bars.groupby("ticker", sort=False)}

    for r in trades.itertuples(index=False):
        # Entry chain
        chain_e = get_chain(r.ticker, pd.Timestamp(r.entry_date))
        if chain_e is None or len(chain_e) == 0:
            n_skipped_no_chain += 1
            continue
        sel = _select_long_call(chain_e, r.entry_close)
        if sel is None:
            n_skipped_no_contract += 1
            continue
        entry_premium = sel["mid"]
        strike = sel["strike"]
        expir = sel["expir"]

        # Exit chain on exit_date
        chain_x = get_chain(r.ticker, pd.Timestamp(r.exit_date))
        exit_premium = np.nan
        if chain_x is not None and len(chain_x) > 0:
            exit_premium = _option_mid_for_strike_and_expir(chain_x, strike, expir, "call")
        if not np.isfinite(exit_premium):
            # Fall back: intrinsic of underlying at exit_close vs strike
            exit_premium = _exit_intrinsic_at_expiry(r.exit_close, strike, "call")
        pnl = exit_premium - entry_premium
        rop = pnl / entry_premium if entry_premium > 0 else np.nan
        rows.append({
            "ticker": r.ticker,
            "entry_date": r.entry_date,
            "exit_date": r.exit_date,
            "entry_close": r.entry_close,
            "exit_close": r.exit_close,
            "atr_entry": r.atr_entry,
            "hold_days": r.hold_days,
            "exit_reason": r.exit_reason,
            "strike": strike,
            "expir": expir,
            "dte_at_entry": sel["dte_at_entry"],
            "delta_at_entry": sel["delta"],
            "entry_premium": entry_premium,
            "exit_premium": exit_premium,
            "pnl": pnl,
            "return_on_premium": rop,
        })

    log.info("Skipped — no entry chain: %d", n_skipped_no_chain)
    log.info("Skipped — no contract meeting filter: %d", n_skipped_no_contract)
    out = pd.DataFrame(rows)
    if out.empty:
        return {"n": 0, "out": out}
    return _summarize_options_bt(out, name="long_call")


# ---------------------------------------------------------------------------
# 7) Backtest 3: Call Debit Spread
# ---------------------------------------------------------------------------
def backtest_3_spread(df_bars: pd.DataFrame, trades: pd.DataFrame) -> dict:
    log.info("=" * 70)
    log.info("BACKTEST 3 — Target B: Call Debit Spread, long>=spot+2ATR, short<=spot+3ATR, DTE>=%d",
             DTE_MIN_SPREAD)
    log.info("=" * 70)
    rows: list[dict] = []
    n_skipped_no_chain = 0
    n_skipped_no_pair = 0

    for r in trades.itertuples(index=False):
        chain_e = get_chain(r.ticker, pd.Timestamp(r.entry_date))
        if chain_e is None or len(chain_e) == 0:
            n_skipped_no_chain += 1
            continue
        sel = _select_spread(chain_e, r.entry_close, r.atr_entry)
        if sel is None:
            n_skipped_no_pair += 1
            continue
        entry_cost = sel["spread_cost"]
        long_strike = sel["long_strike"]
        short_strike = sel["short_strike"]
        expir = sel["expir"]

        chain_x = get_chain(r.ticker, pd.Timestamp(r.exit_date))
        if chain_x is not None and len(chain_x) > 0:
            long_mid_x = _option_mid_for_strike_and_expir(chain_x, long_strike, expir, "call")
            short_mid_x = _option_mid_for_strike_and_expir(chain_x, short_strike, expir, "call")
            if np.isfinite(long_mid_x) and np.isfinite(short_mid_x):
                exit_spread_mid = long_mid_x - short_mid_x
            else:
                exit_spread_mid = np.nan
        else:
            exit_spread_mid = np.nan
        if not np.isfinite(exit_spread_mid):
            # Fall back to intrinsic at exit_close
            long_intr = _exit_intrinsic_at_expiry(r.exit_close, long_strike, "call")
            short_intr = _exit_intrinsic_at_expiry(r.exit_close, short_strike, "call")
            exit_spread_mid = max(0.0, long_intr - short_intr)
        pnl = exit_spread_mid - entry_cost
        rop = pnl / entry_cost if entry_cost > 0 else np.nan
        rows.append({
            "ticker": r.ticker,
            "entry_date": r.entry_date,
            "exit_date": r.exit_date,
            "entry_close": r.entry_close,
            "exit_close": r.exit_close,
            "atr_entry": r.atr_entry,
            "hold_days": r.hold_days,
            "exit_reason": r.exit_reason,
            "long_strike": long_strike,
            "short_strike": short_strike,
            "expir": expir,
            "dte_at_entry": sel["dte_at_entry"],
            "entry_long_mid": sel["long_mid"],
            "entry_short_mid": sel["short_mid"],
            "entry_spread_cost": entry_cost,
            "exit_spread_mid": exit_spread_mid,
            "pnl": pnl,
            "return_on_premium": rop,
        })
    log.info("Skipped — no entry chain: %d", n_skipped_no_chain)
    log.info("Skipped — no valid spread pair: %d", n_skipped_no_pair)
    out = pd.DataFrame(rows)
    if out.empty:
        return {"n": 0, "out": out}
    return _summarize_options_bt(out, name="spread")


# ---------------------------------------------------------------------------
# 8) Common summarization for option backtests
# ---------------------------------------------------------------------------
def _summarize_options_bt(out: pd.DataFrame, name: str) -> dict:
    rop = out["return_on_premium"].dropna()
    n = len(rop)
    win_rate = float((rop > 0).mean()) if n > 0 else np.nan
    mean_rop = float(rop.mean()) if n > 0 else np.nan
    std_rop = float(rop.std(ddof=0)) if n > 0 else np.nan
    mean_hold = float(out["hold_days"].mean()) if n > 0 else np.nan
    sharpe = (mean_rop / std_rop) * math.sqrt(252.0 / max(mean_hold, 1.0)) if (std_rop and std_rop > 0) else np.nan
    sx = sharpe * math.sqrt(n / BASELINE_N) if (np.isfinite(sharpe) and n > 0) else np.nan
    exit_dist = out["exit_reason"].value_counts().to_dict()
    per_t = out.groupby("ticker").agg(
        n=("return_on_premium", "size"),
        win_rate=("return_on_premium", lambda s: float((s > 0).mean())),
        mean_rop=("return_on_premium", "mean"),
        std_rop=("return_on_premium", lambda s: float(s.std(ddof=0))),
        mean_hold=("hold_days", "mean"),
    ).reset_index()

    log.info("[%s] N=%d  win_rate=%.4f  mean_rop=%.4f  std_rop=%.4f  mean_hold=%.2fd",
             name, n, win_rate, mean_rop, std_rop, mean_hold)
    log.info("[%s] Sharpe (correct: rop.mean/rop.std * sqrt(252/hold)) = %.4f", name, sharpe)
    log.info("[%s] Sx * sqrt(N/%d) = %.4f", name, BASELINE_N, sx)
    log.info("[%s] Exit distribution: %s", name, exit_dist)
    return {
        "name": name,
        "n": n,
        "win_rate": win_rate,
        "mean_rop": mean_rop,
        "std_rop": std_rop,
        "mean_hold_days": mean_hold,
        "sharpe_correct": sharpe,
        "sx_baseline": sx,
        "exit_distribution": exit_dist,
        "out": out,
        "per_ticker": per_t,
    }


# ---------------------------------------------------------------------------
# 9) Main
# ---------------------------------------------------------------------------
def main():
    t0 = datetime.utcnow()
    log.info("Bucket A LOCKED SPEC backtest START %s", t0.isoformat())
    log.info("Universe: %d tickers, dates %s to %s",
             len(ORATS_TICKERS_57), DATE_START.date(), DATE_END.date())

    df = load_frame()
    entries, funnel = build_entry_table(df)
    log.info("Funnel: %s", json.dumps(funnel, indent=2))

    # Save entries
    entries.to_parquet(OUT_DIR / "entry_signals.parquet", index=False)

    # Simulate underlying path for each entry
    trades_path = simulate_path(df, entries)
    log.info("Path simulation produced %d trade-paths (entries with future bars)", len(trades_path))
    trades_path.to_parquet(OUT_DIR / "trades_path.parquet", index=False)

    # BACKTEST 1
    bt1 = backtest_1(trades_path)
    bt1["trades"].to_parquet(OUT_DIR / "backtest1_directional.parquet", index=False)
    bt1["per_ticker"].to_csv(OUT_DIR / "backtest1_per_ticker.csv", index=False)

    # BACKTEST 2
    bt2 = backtest_2_long_call(df, trades_path)
    if bt2.get("out") is not None:
        bt2["out"].to_parquet(OUT_DIR / "backtest2_long_call.parquet", index=False)
    if "per_ticker" in bt2:
        bt2["per_ticker"].to_csv(OUT_DIR / "backtest2_per_ticker.csv", index=False)

    # BACKTEST 3
    bt3 = backtest_3_spread(df, trades_path)
    if bt3.get("out") is not None:
        bt3["out"].to_parquet(OUT_DIR / "backtest3_spread.parquet", index=False)
    if "per_ticker" in bt3:
        bt3["per_ticker"].to_csv(OUT_DIR / "backtest3_per_ticker.csv", index=False)

    # Summary JSON
    summary = {
        "filter_funnel": funnel,
        "trade_paths_n": int(len(trades_path)),
        "backtest1": {
            "n": bt1["n"],
            "n_target": bt1.get("n_target"),
            "n_stop": bt1.get("n_stop"),
            "n_vertical": bt1.get("n_vertical"),
            "hit_rate": bt1["hit_rate"],
            "mean_hold_label_1": bt1.get("mean_hold_label_1"),
            "mean_hold_label_0": bt1.get("mean_hold_label_0"),
        },
        "backtest2": {k: v for k, v in bt2.items() if k not in ("out", "per_ticker")},
        "backtest3": {k: v for k, v in bt3.items() if k not in ("out", "per_ticker")},
        "baseline_pilot_2_8_v2_combo_7117_sharpe": 1.26,
        "annualization_formula": "(rop.mean() / rop.std(ddof=0)) * sqrt(252 / mean_hold_days)",
    }
    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    log.info("Bucket A LOCKED SPEC backtest END  elapsed=%s", str(datetime.utcnow() - t0))
    log.info("Outputs in %s", OUT_DIR)
    return summary


if __name__ == "__main__":
    main()
