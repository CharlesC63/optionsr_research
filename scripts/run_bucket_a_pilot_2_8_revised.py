"""Bucket A Pilot 2.8-Revised — Options-aware parameter sweep.

Treat as PARAMETER DISCOVERY ONLY (not AFML gate trial).
Train objective: OPTIONS P&L using ORATS quotes (not stock returns).

Outputs:
  /home/user/workspace/optionsr_research/pilot_2_8_revised_leaderboard.csv
  /home/user/workspace/optionsr_research/pilot_2_8_revised_top20_trades.csv
  /home/user/workspace/optionsr_research/pilot_2_8_revised_runs/<combo_id>.parquet
  /home/user/workspace/optionsr_session_log/BUCKET_A_PILOT_2_8_REVISED_RESULTS_2026_05_12.md
  /home/user/workspace/optionsr_session_log/BUCKET_A_PILOT_2_8_REVISED_USER_SPEC_DIAGNOSTIC_2026_05_12.md

See /home/user/workspace/optionsr_session_log/BUCKET_A_PILOT_2_8_REVISED_BRIEF_2026_05_12.md
"""
from __future__ import annotations

import io
import json
import logging
import os
import sys
import time
import traceback
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# ORATS adapter helpers
sys.path.insert(0, "/home/user/workspace/orats_adapter")
from adapter_v2 import _s3_client, _list_orats_keys, _get_parquet_s3, S3_BUCKET  # noqa: E402

# ---------------------------------------------------------------------------
# Constants / paths
# ---------------------------------------------------------------------------
ORATS_TICKERS = [
    "AAPL", "ABBV", "AMZN", "AVGO", "BRK_B", "COST", "GLD", "GOOGL", "HD",
    "IWM", "JNJ", "JPM", "LLY", "MA", "META", "MSFT", "NVDA", "PG", "QQQ",
    "SPX", "SPY", "TLT", "TSLA", "UNH", "V", "XLF", "XOM",
]

WORKING_FRAME_PATH = Path(
    "/home/user/workspace/optionsr_research/bucket_a/pilot_2_8/_working_frame.parquet"
)
OUT_ROOT = Path("/home/user/workspace/optionsr_research")
RUNS_DIR = OUT_ROOT / "pilot_2_8_revised_runs"
CHAIN_CACHE_DIR = OUT_ROOT / "pilot_2_8_revised_chain_cache"
LEADERBOARD_CSV = OUT_ROOT / "pilot_2_8_revised_leaderboard.csv"
TOP20_TRADES_CSV = OUT_ROOT / "pilot_2_8_revised_top20_trades.csv"
RESULTS_MD = Path(
    "/home/user/workspace/optionsr_session_log/BUCKET_A_PILOT_2_8_REVISED_RESULTS_2026_05_12.md"
)
USER_SPEC_MD = Path(
    "/home/user/workspace/optionsr_session_log/BUCKET_A_PILOT_2_8_REVISED_USER_SPEC_DIAGNOSTIC_2026_05_12.md"
)
LOG_PATH = Path(
    f"/home/user/workspace/optionsr_session_log/PILOT_2_8_REVISED_RUN_LOG_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}.log"
)

RUNS_DIR.mkdir(parents=True, exist_ok=True)
CHAIN_CACHE_DIR.mkdir(parents=True, exist_ok=True)

BASELINE_N = 558  # Pilot 1 baseline
EMBARGO_DAYS = 5

# Parameter axes
AXES_SQZ_MIN_DOTS = [2, 3, 5]
AXES_HISTOGRAM_STATES = [(0,), (2,), (0, 2)]
AXES_VERTICAL_DAYS = [10, 20, 30]
AXES_PROFIT_ATR_MULT = [2.0, 2.5, 3.0]
AXES_STOP_CLOSE_DAYS = [1, 2]
AXES_INSTRUMENT = ["long_call", "debit_spread"]
AXES_TARGET_DELTA = [0.50, 0.70, 0.90]  # long_call only
AXES_TARGET_DTE = [30, 45, 60]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("pilot_2_8_rev")


# ---------------------------------------------------------------------------
# 1) Working frame: filter to 27 ORATS tickers; compute consecutive squeeze
# ---------------------------------------------------------------------------
def load_working_frame() -> pd.DataFrame:
    df = pd.read_parquet(WORKING_FRAME_PATH)
    df = df[df["ticker"].isin(ORATS_TICKERS)].copy()
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    log.info("Working frame: %d rows across %d tickers", len(df), df["ticker"].nunique())

    # Consecutive-bar squeeze counter (>=2 == squeezing) per ticker
    in_sqz = (df["sqz_u__squeeze_type"] >= 2).astype(int)

    def run_len_groups(s: pd.Series) -> pd.Series:
        v = s.to_numpy()
        out = np.zeros_like(v, dtype=np.int32)
        c = 0
        for i, x in enumerate(v):
            c = c + 1 if x == 1 else 0
            out[i] = c
        return pd.Series(out, index=s.index)

    df["sqz_consec_bars"] = (
        in_sqz.groupby(df["ticker"], group_keys=False).apply(run_len_groups)
    ).astype(np.int32).values
    return df


# ---------------------------------------------------------------------------
# 2) Entry-bar enumeration
# ---------------------------------------------------------------------------
def build_entry_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return rows that satisfy locked entry conditions 1-4 (not yet 5/6).

    Locked conditions:
      regime_bucket_a_gate == True
      EMA stack: ema_8 > ema_21 > ema_34 > ema_55 > ema_89
      |close - ema_21| <= 1.0 * atr_21
      sqz_u__is_squeeze_over == 0
    """
    e8 = df["b3__ema_8"]
    e21 = df["b3__ema_21"]
    e34 = df["b3__ema_34"]
    e55 = df["b3__ema_55"]
    e89 = df["ema_89_derived"]
    close = df["close"]
    atr21 = df["atr_21_derived"]

    cond1 = df["regime_bucket_a_gate"].fillna(False).astype(bool)
    cond2 = (e8 > e21) & (e21 > e34) & (e34 > e55) & (e55 > e89)
    cond3 = (close.subtract(e21).abs() <= 1.0 * atr21)
    cond4 = (df["sqz_u__is_squeeze_over"] == 0)

    base_ok = cond1 & cond2 & cond3 & cond4
    e = df.loc[base_ok, [
        "ticker", "date", "close", "high", "low",
        "atr_21_derived", "sqz_consec_bars", "sqz_u__momentum_color",
    ]].copy()
    e = e.rename(columns={
        "close": "entry_close",
        "atr_21_derived": "atr_entry",
        "sqz_u__momentum_color": "hist_color",
    })
    log.info("Base-eligible entry bars (cond1-4): %d", len(e))
    return e


# ---------------------------------------------------------------------------
# 3) Exit-bar computation
# ---------------------------------------------------------------------------
def compute_exit_dates(
    df: pd.DataFrame,
    entries: pd.DataFrame,
    vertical_days: int,
    profit_atr_mult: float,
    stop_close_days: int,
) -> pd.DataFrame:
    """For each entry, scan forward up to vertical_days for first exit trigger.

    Exit rules (first-to-fire wins):
      A. high >= entry_close + profit_atr_mult * atr_entry
      B. stop_close_days consecutive closes < entry_close - 1.0 * atr_entry
      C. hold_days >= vertical_days -> exit at vertical close
    """
    # Pre-index per ticker for fast slicing
    out_rows: list[dict] = []
    grouped = {t: g.reset_index(drop=True) for t, g in df.groupby("ticker", sort=False)}

    for t, sub in entries.groupby("ticker", sort=False):
        bars = grouped.get(t)
        if bars is None:
            continue
        # Build a date->index map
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
            tp = entry_close + profit_atr_mult * atr
            stop_level = entry_close - 1.0 * atr

            exit_idx = None
            exit_reason = None
            below_run = 0
            for k in range(1, vertical_days + 1):
                j = entry_idx + k
                if j >= len(bars):
                    break  # ran off the end
                if high_arr[j] >= tp:
                    exit_idx = j
                    exit_reason = "target"
                    break
                if close_arr[j] < stop_level:
                    below_run += 1
                    if below_run >= stop_close_days:
                        exit_idx = j
                        exit_reason = "stop"
                        break
                else:
                    below_run = 0
            if exit_idx is None:
                # Vertical barrier: exit at last bar within window if available
                j_max = min(entry_idx + vertical_days, len(bars) - 1)
                if j_max > entry_idx:
                    exit_idx = j_max
                    exit_reason = "vertical"
                else:
                    # No room past entry, skip
                    continue
            out_rows.append({
                "ticker": t,
                "entry_date": r.date,
                "exit_date": date_arr[exit_idx],
                "entry_close": entry_close,
                "exit_close": float(close_arr[exit_idx]),
                "atr_entry": atr,
                "hold_days": exit_idx - entry_idx,
                "exit_reason": exit_reason,
                "hist_color": int(r.hist_color) if pd.notna(r.hist_color) else -1,
                "sqz_consec_bars": int(r.sqz_consec_bars),
            })
    out = pd.DataFrame(out_rows)
    return out


def apply_embargo(trades: pd.DataFrame) -> pd.DataFrame:
    """5-day embargo on adjacent trades same ticker."""
    if trades.empty:
        return trades
    trades = trades.sort_values(["ticker", "entry_date"]).reset_index(drop=True)
    keep = []
    last_entry: dict[str, pd.Timestamp] = {}
    for r in trades.itertuples(index=False):
        last = last_entry.get(r.ticker)
        if last is None or (r.entry_date - last).days >= EMBARGO_DAYS:
            keep.append(True)
            last_entry[r.ticker] = r.entry_date
        else:
            keep.append(False)
    return trades.loc[keep].reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4) ORATS chain cache (per ticker+date), with lazy S3 fetch
# ---------------------------------------------------------------------------
_ORATS_KEYS_INDEX_CACHE: dict[str, list[str]] = {}


def orats_keys_for(symbol: str, s3) -> list[str]:
    if symbol not in _ORATS_KEYS_INDEX_CACHE:
        _ORATS_KEYS_INDEX_CACHE[symbol] = _list_orats_keys(s3, symbol)
    return _ORATS_KEYS_INDEX_CACHE[symbol]


def date_to_key(symbol: str, dt: pd.Timestamp, key_list: list[str]) -> str | None:
    """Find ORATS key for a (symbol, trade_date). File name pattern: SYMBOL_YYYYMMDD.parquet."""
    ymd = pd.Timestamp(dt).strftime("%Y%m%d")
    needle = f"{symbol}_{ymd}.parquet"
    for k in key_list:
        if k.endswith(needle):
            return k
    return None


def fetch_chain(symbol: str, dt: pd.Timestamp, s3) -> pd.DataFrame | None:
    """Return ORATS strikes DataFrame for (symbol, trade_date) or None if missing."""
    key_list = orats_keys_for(symbol, s3)
    k = date_to_key(symbol, dt, key_list)
    if k is None:
        return None
    try:
        return _get_parquet_s3(s3, k, cache=True)
    except Exception as e:
        log.warning("fetch_chain miss %s %s: %s", symbol, dt, e)
        return None


def fetch_chain_with_fallback(symbol: str, dt: pd.Timestamp, s3,
                              bars_df: pd.DataFrame,
                              search_dir: int = 1) -> tuple[pd.DataFrame | None, pd.Timestamp | None]:
    """Try dt, then dt+1d, dt-1d (in trading-day terms via bars_df)."""
    out = fetch_chain(symbol, dt, s3)
    if out is not None and len(out) > 0:
        return out, dt
    sub = bars_df[bars_df["ticker"] == symbol].sort_values("date")
    dates = sub["date"].to_numpy()
    try:
        i = int(np.searchsorted(dates, np.datetime64(dt)))
    except Exception:
        return None, None
    candidates = []
    if search_dir > 0:
        if i + 1 < len(dates):
            candidates.append(dates[i + 1])
        if i - 1 >= 0:
            candidates.append(dates[i - 1])
    else:
        if i - 1 >= 0:
            candidates.append(dates[i - 1])
        if i + 1 < len(dates):
            candidates.append(dates[i + 1])
    for cand in candidates:
        cand_ts = pd.Timestamp(cand)
        out = fetch_chain(symbol, cand_ts, s3)
        if out is not None and len(out) > 0:
            return out, cand_ts
    return None, None


# ---------------------------------------------------------------------------
# 5) Contract selection
# ---------------------------------------------------------------------------
def _ensure_expir_dt(chain: pd.DataFrame) -> pd.DataFrame:
    if "expirDate" in chain.columns and not pd.api.types.is_datetime64_any_dtype(chain["expirDate"]):
        chain = chain.copy()
        chain["expirDate"] = pd.to_datetime(chain["expirDate"], errors="coerce")
    return chain


def select_long_call(chain: pd.DataFrame, target_delta: float, target_dte: int) -> dict | None:
    """Pick a call contract matching target_delta with |dte - target_dte| <= 7."""
    if chain is None or chain.empty:
        return None
    c = _ensure_expir_dt(chain)
    c = c[(c["dte"] >= max(1, target_dte - 7)) & (c["dte"] <= target_dte + 7)]
    # ORATS delta column is call delta (in [0,1])
    c = c.dropna(subset=["delta"])
    if c.empty:
        return None
    c = c[(c["callBidPrice"] >= 0) & (c["callAskPrice"] > 0)]
    if c.empty:
        return None
    c = c.assign(dd=(c["delta"] - target_delta).abs())
    pick = c.sort_values(["dd", "dte"]).iloc[0]
    return {
        "expirDate": pd.Timestamp(pick["expirDate"]),
        "strike": float(pick["strike"]),
        "dte": int(pick["dte"]),
        "delta": float(pick["delta"]),
        "bid": float(pick["callBidPrice"]),
        "ask": float(pick["callAskPrice"]),
        "mid": 0.5 * (float(pick["callBidPrice"]) + float(pick["callAskPrice"])),
        "underlying": float(pick["stockPrice"]),
    }


def select_debit_spread(chain: pd.DataFrame, entry_close: float, atr_21: float,
                        target_dte: int) -> dict | None:
    """Pick long leg >= close+2 ATR, short leg >= close+3 ATR, same expiry,
    |dte - target_dte| <= 7. Net debit calculation."""
    if chain is None or chain.empty:
        return None
    long_min = entry_close + 2.0 * atr_21
    short_min = entry_close + 3.0 * atr_21
    c = _ensure_expir_dt(chain)
    c = c[(c["dte"] >= max(1, target_dte - 7)) & (c["dte"] <= target_dte + 7)]
    c = c[(c["callBidPrice"] >= 0) & (c["callAskPrice"] > 0)]
    if c.empty:
        return None
    # Group by expiry
    best = None
    for expiry, grp in c.groupby("expirDate"):
        long_cand = grp[grp["strike"] >= long_min].sort_values("strike")
        short_cand = grp[grp["strike"] >= short_min].sort_values("strike")
        if long_cand.empty or short_cand.empty:
            continue
        ll = long_cand.iloc[0]
        ss = short_cand.iloc[0]
        if float(ss["strike"]) <= float(ll["strike"]):
            continue
        dte_val = int(ll["dte"])
        candidate = {
            "expirDate": pd.Timestamp(expiry),
            "long_strike": float(ll["strike"]),
            "short_strike": float(ss["strike"]),
            "dte": dte_val,
            "long_ask": float(ll["callAskPrice"]),
            "long_bid": float(ll["callBidPrice"]),
            "short_ask": float(ss["callAskPrice"]),
            "short_bid": float(ss["callBidPrice"]),
            "long_delta": float(ll["delta"]),
            "short_delta": float(ss["delta"]),
            "underlying": float(ll["stockPrice"]),
            "dte_diff": abs(dte_val - target_dte),
        }
        # debit = pay ask on long, receive bid on short
        candidate["entry_debit"] = candidate["long_ask"] - candidate["short_bid"]
        if best is None or candidate["dte_diff"] < best["dte_diff"]:
            best = candidate
    return best


def quote_long_call_exit(chain: pd.DataFrame, expir: pd.Timestamp, strike: float) -> dict | None:
    """Find the same contract at exit date and return (bid, ask, dte)."""
    if chain is None or chain.empty:
        return None
    chain = _ensure_expir_dt(chain)
    expir_ts = pd.Timestamp(expir)
    c = chain[(chain["expirDate"] == expir_ts) & (np.isclose(chain["strike"], strike))]
    if c.empty:
        return None
    r = c.iloc[0]
    return {
        "bid": float(r["callBidPrice"]),
        "ask": float(r["callAskPrice"]),
        "dte": int(r["dte"]),
        "delta": float(r["delta"]),
    }


def quote_spread_exit(chain: pd.DataFrame, expir: pd.Timestamp,
                      long_strike: float, short_strike: float) -> dict | None:
    if chain is None or chain.empty:
        return None
    chain = _ensure_expir_dt(chain)
    expir_ts = pd.Timestamp(expir)
    ll = chain[(chain["expirDate"] == expir_ts) & (np.isclose(chain["strike"], long_strike))]
    ss = chain[(chain["expirDate"] == expir_ts) & (np.isclose(chain["strike"], short_strike))]
    if ll.empty or ss.empty:
        return None
    return {
        "long_bid": float(ll.iloc[0]["callBidPrice"]),
        "long_ask": float(ll.iloc[0]["callAskPrice"]),
        "short_bid": float(ss.iloc[0]["callBidPrice"]),
        "short_ask": float(ss.iloc[0]["callAskPrice"]),
        "dte": int(ll.iloc[0]["dte"]),
    }


# ---------------------------------------------------------------------------
# 6) Pre-fetch all needed chain files (one S3 call per (ticker, date))
# ---------------------------------------------------------------------------
def prefetch_chains(needed_pairs: set[tuple[str, pd.Timestamp]], bars_df: pd.DataFrame) -> dict:
    """Fetch all needed (ticker, date) chain files in parallel; return dict keyed by (ticker, ts)
    -> DataFrame (or None on miss). Resolves ±1 trading day fallback on miss."""
    s3 = _s3_client()
    chains: dict[tuple[str, pd.Timestamp], pd.DataFrame | None] = {}
    pairs_list = sorted(needed_pairs)
    log.info("Prefetching %d (ticker, date) ORATS files...", len(pairs_list))

    def _fetch(pair):
        t, dt = pair
        df, used_dt = fetch_chain_with_fallback(t, dt, s3, bars_df)
        return pair, df, used_dt

    # Threaded for I/O bound S3 fetch with on-disk cache
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_fetch, p) for p in pairs_list]
        done = 0
        for fut in as_completed(futs):
            pair, df, used_dt = fut.result()
            chains[pair] = df
            done += 1
            if done % 500 == 0:
                log.info("  prefetched %d/%d", done, len(pairs_list))
    log.info("Prefetch done. Hits: %d / %d",
             sum(1 for v in chains.values() if v is not None), len(chains))
    return chains


# ---------------------------------------------------------------------------
# 7) Combo evaluation
# ---------------------------------------------------------------------------
def compute_pnl_trades(
    trades: pd.DataFrame,
    chains: dict[tuple[str, pd.Timestamp], pd.DataFrame | None],
    instrument: str,
    target_delta: float | None,
    target_dte: int,
    bars_df: pd.DataFrame,
) -> pd.DataFrame:
    """Apply contract selection + P&L per trade. Returns trades with pnl filled."""
    rows = []
    for r in trades.itertuples(index=False):
        chain_entry = chains.get((r.ticker, pd.Timestamp(r.entry_date)))
        if chain_entry is None:
            continue
        if instrument == "long_call":
            ent = select_long_call(chain_entry, target_delta, target_dte)
            if ent is None or ent["ask"] <= 0:
                continue
            chain_exit = chains.get((r.ticker, pd.Timestamp(r.exit_date)))
            if chain_exit is None:
                # ±1 fallback
                s3 = _s3_client()
                chain_exit, _ = fetch_chain_with_fallback(r.ticker, pd.Timestamp(r.exit_date),
                                                          s3, bars_df)
                if chain_exit is None:
                    continue
            ex_q = quote_long_call_exit(chain_exit, ent["expirDate"], ent["strike"])
            if ex_q is None:
                continue
            entry_price = ent["ask"]
            exit_price = ex_q["bid"]
            pnl = (exit_price - entry_price) * 100.0
            rows.append({
                "ticker": r.ticker,
                "entry_date": r.entry_date,
                "exit_date": r.exit_date,
                "hold_days": r.hold_days,
                "exit_reason": r.exit_reason,
                "entry_close": r.entry_close,
                "exit_close": r.exit_close,
                "atr_entry": r.atr_entry,
                "instrument": instrument,
                "target_delta": target_delta,
                "target_dte": target_dte,
                "selected_dte": ent["dte"],
                "selected_delta": ent["delta"],
                "strike": ent["strike"],
                "expir_date": ent["expirDate"],
                "entry_price": entry_price,
                "exit_price": exit_price,
                "pnl": pnl,
                "return_on_premium": (exit_price - entry_price) / entry_price if entry_price > 0 else np.nan,
            })
        else:  # debit_spread
            ent = select_debit_spread(chain_entry, r.entry_close, r.atr_entry, target_dte)
            if ent is None or ent["entry_debit"] <= 0:
                continue
            chain_exit = chains.get((r.ticker, pd.Timestamp(r.exit_date)))
            if chain_exit is None:
                s3 = _s3_client()
                chain_exit, _ = fetch_chain_with_fallback(r.ticker, pd.Timestamp(r.exit_date),
                                                          s3, bars_df)
                if chain_exit is None:
                    continue
            ex_q = quote_spread_exit(chain_exit, ent["expirDate"], ent["long_strike"], ent["short_strike"])
            if ex_q is None:
                continue
            entry_debit = ent["entry_debit"]
            exit_credit = ex_q["long_bid"] - ex_q["short_ask"]  # what we receive selling the spread
            pnl = (exit_credit - entry_debit) * 100.0
            rows.append({
                "ticker": r.ticker,
                "entry_date": r.entry_date,
                "exit_date": r.exit_date,
                "hold_days": r.hold_days,
                "exit_reason": r.exit_reason,
                "entry_close": r.entry_close,
                "exit_close": r.exit_close,
                "atr_entry": r.atr_entry,
                "instrument": instrument,
                "target_delta": np.nan,
                "target_dte": target_dte,
                "selected_dte": ent["dte"],
                "selected_delta": ent["long_delta"],
                "strike": ent["long_strike"],  # long leg
                "short_strike": ent["short_strike"],
                "expir_date": ent["expirDate"],
                "entry_price": entry_debit,
                "exit_price": exit_credit,
                "pnl": pnl,
                "return_on_premium": (exit_credit - entry_debit) / entry_debit if entry_debit > 0 else np.nan,
            })
    return pd.DataFrame(rows)


def combo_metrics(trades_pnl: pd.DataFrame) -> dict:
    """Compute N, mean_pnl, total_pnl, sharpe, sortino, max_drawdown."""
    if trades_pnl.empty:
        return {
            "n_trades": 0,
            "total_pnl": 0.0,
            "mean_pnl": np.nan,
            "median_pnl": np.nan,
            "win_rate": np.nan,
            "sharpe": np.nan,
            "sharpe_x_sqrtN": np.nan,
            "sortino": np.nan,
            "max_drawdown": np.nan,
            "avg_hold_days": np.nan,
            "mean_delta_entry": np.nan,
            "mean_dte_entry": np.nan,
            "mean_return_on_premium": np.nan,
        }
    pnl = trades_pnl["pnl"].to_numpy()
    rop = trades_pnl["return_on_premium"].to_numpy()
    n = len(pnl)
    # Daily-by-exit-date P&L series for time-series Sharpe
    daily = trades_pnl.groupby("exit_date")["pnl"].sum().sort_index()
    if len(daily) > 1 and daily.std(ddof=0) > 0:
        sharpe_daily = (daily.mean() / daily.std(ddof=0)) * np.sqrt(252.0)
    else:
        sharpe_daily = np.nan
    # Trade-level annualised Sharpe (return-on-premium scaled by hold_days)
    if n > 1:
        rop_clean = rop[~np.isnan(rop)]
        hold = trades_pnl["hold_days"].clip(lower=1).to_numpy()
        if len(rop_clean) > 1 and rop_clean.std(ddof=0) > 0:
            mean_hold = float(np.mean(hold)) if len(hold) else 1.0
            sharpe_trade = (rop_clean.mean() / rop_clean.std(ddof=0)) * np.sqrt(252.0 / max(mean_hold, 1.0))
        else:
            sharpe_trade = np.nan
        neg = rop_clean[rop_clean < 0]
        if len(neg) > 0 and np.sqrt(np.mean(neg ** 2)) > 0:
            sortino = (rop_clean.mean() / np.sqrt(np.mean(neg ** 2))) * np.sqrt(252.0 / max(np.mean(hold), 1.0))
        else:
            sortino = np.nan
    else:
        sharpe_trade = np.nan
        sortino = np.nan
    # Max drawdown of cumulative P&L (per trade ordering)
    sorted_by_exit = trades_pnl.sort_values("exit_date")
    cum = sorted_by_exit["pnl"].cumsum().to_numpy()
    if len(cum) > 0:
        running_max = np.maximum.accumulate(cum)
        dd = cum - running_max
        max_dd = float(dd.min())
    else:
        max_dd = np.nan
    return {
        "n_trades": int(n),
        "total_pnl": float(pnl.sum()),
        "mean_pnl": float(np.mean(pnl)),
        "median_pnl": float(np.median(pnl)),
        "win_rate": float((pnl > 0).mean()),
        "sharpe": float(sharpe_trade) if pd.notna(sharpe_trade) else np.nan,
        "sharpe_x_sqrtN": (float(sharpe_trade) * np.sqrt(n / BASELINE_N)) if pd.notna(sharpe_trade) else np.nan,
        "sortino": float(sortino) if pd.notna(sortino) else np.nan,
        "sharpe_daily": float(sharpe_daily) if pd.notna(sharpe_daily) else np.nan,
        "max_drawdown": max_dd,
        "avg_hold_days": float(trades_pnl["hold_days"].mean()),
        "mean_delta_entry": float(trades_pnl["selected_delta"].mean()),
        "mean_dte_entry": float(trades_pnl["selected_dte"].mean()),
        "mean_return_on_premium": float(np.nanmean(rop)),
    }


# ---------------------------------------------------------------------------
# 8) Main driver
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    log.info("Pilot 2.8-Revised options sweep START")

    # 1) Frame + entries
    df = load_working_frame()
    entries_base = build_entry_table(df)

    # 2) Build dict of per-(sqz_min_dots, histogram_states) entry sets
    log.info("Filtering entries by entry-axes...")
    entries_by_axes: dict[tuple[int, tuple[int, ...]], pd.DataFrame] = {}
    for sqz_min_dots in AXES_SQZ_MIN_DOTS:
        for hist in AXES_HISTOGRAM_STATES:
            sub = entries_base[
                (entries_base["sqz_consec_bars"] >= sqz_min_dots)
                & (entries_base["hist_color"].isin(hist))
            ].copy()
            entries_by_axes[(sqz_min_dots, hist)] = sub
            log.info("  sqz>=%d hist=%s : %d entries", sqz_min_dots, hist, len(sub))

    # 3) Pre-compute exits for every (entry-axes) x (exit-axes) combo
    log.info("Computing exits across exit-axis grid...")
    trades_by_axes: dict[tuple, pd.DataFrame] = {}
    for (smd, hist), ents in entries_by_axes.items():
        for vd, pat, scd in product(AXES_VERTICAL_DAYS, AXES_PROFIT_ATR_MULT, AXES_STOP_CLOSE_DAYS):
            tr = compute_exit_dates(df, ents, vd, pat, scd)
            tr = apply_embargo(tr)
            trades_by_axes[(smd, hist, vd, pat, scd)] = tr
    log.info("Built %d entry-x-exit trade tables", len(trades_by_axes))

    # 4) Determine all (ticker, date) pairs needed: union of all entry+exit dates
    needed: set[tuple[str, pd.Timestamp]] = set()
    for tr in trades_by_axes.values():
        if tr.empty:
            continue
        for r in tr.itertuples(index=False):
            needed.add((r.ticker, pd.Timestamp(r.entry_date)))
            needed.add((r.ticker, pd.Timestamp(r.exit_date)))
    log.info("Unique (ticker, date) chains needed: %d", len(needed))

    # 5) Pre-fetch ORATS chains
    chains = prefetch_chains(needed, df)

    # 6) Iterate combos. We have:
    #    9 entry-axis combos x 18 exit-axis combos = 162 "trade tables"
    #    Each trade table is then evaluated under:
    #      - 9 (delta x dte) for long_call
    #      - 3 (dte)         for debit_spread
    # Total combos = 162 * (9 + 3) = 1944
    log.info("Evaluating 1944 combos (162 trade tables x 12 instrument variants)...")
    combo_records: list[dict] = []
    combo_id = 0
    n_failed = 0
    last_log = time.time()
    for axes_key, trades_tab in trades_by_axes.items():
        smd, hist, vd, pat, scd = axes_key
        if trades_tab.empty:
            # Skip but still log empty combos in leaderboard
            for instr in AXES_INSTRUMENT:
                if instr == "long_call":
                    deltas = AXES_TARGET_DELTA
                else:
                    deltas = [None]
                for dlt in deltas:
                    for dte in AXES_TARGET_DTE:
                        combo_id += 1
                        m = {
                            "combo_id": combo_id, "instrument": instr,
                            "target_delta": dlt if dlt is not None else np.nan,
                            "target_dte": dte, "sqz_min_dots": smd,
                            "histogram_states": str(hist), "vertical_days": vd,
                            "profit_atr_mult": pat, "stop_close_days": scd,
                            "n_trades": 0, "total_pnl": 0.0,
                            "mean_pnl": np.nan, "median_pnl": np.nan,
                            "win_rate": np.nan, "sharpe": np.nan,
                            "sharpe_x_sqrtN": np.nan, "sortino": np.nan,
                            "sharpe_daily": np.nan, "max_drawdown": np.nan,
                            "avg_hold_days": np.nan, "mean_delta_entry": np.nan,
                            "mean_dte_entry": np.nan, "mean_return_on_premium": np.nan,
                            "failure_reason": "no_entries",
                        }
                        combo_records.append(m)
            continue
        for instr in AXES_INSTRUMENT:
            if instr == "long_call":
                deltas = AXES_TARGET_DELTA
            else:
                deltas = [None]
            for dlt in deltas:
                for dte in AXES_TARGET_DTE:
                    combo_id += 1
                    try:
                        tr_pnl = compute_pnl_trades(
                            trades_tab, chains, instr, dlt, dte, df
                        )
                        m = combo_metrics(tr_pnl)
                        m.update({
                            "combo_id": combo_id,
                            "instrument": instr,
                            "target_delta": dlt if dlt is not None else np.nan,
                            "target_dte": dte,
                            "sqz_min_dots": smd,
                            "histogram_states": str(hist),
                            "vertical_days": vd,
                            "profit_atr_mult": pat,
                            "stop_close_days": scd,
                            "failure_reason": "" if m["n_trades"] > 0 else "no_quotes",
                        })
                        # Save per-combo trade log
                        if not tr_pnl.empty:
                            tr_pnl.assign(combo_id=combo_id).to_parquet(
                                RUNS_DIR / f"combo_{combo_id:04d}.parquet", index=False
                            )
                    except Exception as e:
                        log.warning("combo %d failed: %s", combo_id, e)
                        n_failed += 1
                        m = {
                            "combo_id": combo_id, "instrument": instr,
                            "target_delta": dlt if dlt is not None else np.nan,
                            "target_dte": dte, "sqz_min_dots": smd,
                            "histogram_states": str(hist), "vertical_days": vd,
                            "profit_atr_mult": pat, "stop_close_days": scd,
                            "n_trades": 0, "total_pnl": 0.0,
                            "mean_pnl": np.nan, "median_pnl": np.nan,
                            "win_rate": np.nan, "sharpe": np.nan,
                            "sharpe_x_sqrtN": np.nan, "sortino": np.nan,
                            "sharpe_daily": np.nan, "max_drawdown": np.nan,
                            "avg_hold_days": np.nan, "mean_delta_entry": np.nan,
                            "mean_dte_entry": np.nan, "mean_return_on_premium": np.nan,
                            "failure_reason": f"exception:{type(e).__name__}",
                        }
                    combo_records.append(m)
                    if time.time() - last_log > 30:
                        log.info("  combos completed: %d / 1944", combo_id)
                        last_log = time.time()

    leaderboard = pd.DataFrame(combo_records)
    leaderboard.to_csv(LEADERBOARD_CSV, index=False)
    log.info("Leaderboard saved: %s (%d combos)", LEADERBOARD_CSV, len(leaderboard))

    # 7) Top 20 by Sharpe x sqrt(N) trade list
    top20 = leaderboard.sort_values("sharpe_x_sqrtN", ascending=False).head(20)
    top_trade_frames = []
    for cid in top20["combo_id"]:
        p = RUNS_DIR / f"combo_{int(cid):04d}.parquet"
        if p.exists():
            tt = pd.read_parquet(p)
            top_trade_frames.append(tt)
    if top_trade_frames:
        pd.concat(top_trade_frames, ignore_index=True).to_csv(TOP20_TRADES_CSV, index=False)
        log.info("Top20 trades saved: %s", TOP20_TRADES_CSV)

    # 8) User spec rank
    user_spec = leaderboard[
        (leaderboard["instrument"] == "long_call")
        & (leaderboard["target_delta"] == 0.70)
        & (leaderboard["target_dte"] == 30)
        & (leaderboard["sqz_min_dots"] == 5)
        & (leaderboard["histogram_states"] == str((0, 2)))
        & (leaderboard["vertical_days"] == 20)
        & (leaderboard["profit_atr_mult"] == 3.0)
        & (leaderboard["stop_close_days"] == 2)
    ]

    # Save partial state always
    summary = {
        "wall_seconds": time.time() - t0,
        "combos_total": len(leaderboard),
        "combos_failed": int(n_failed),
        "user_spec_combo_id": int(user_spec["combo_id"].iloc[0]) if len(user_spec) else None,
        "best_sharpe": float(leaderboard["sharpe"].max(skipna=True)),
        "best_sharpe_x_sqrtN": float(leaderboard["sharpe_x_sqrtN"].max(skipna=True)),
        "best_total_pnl": float(leaderboard["total_pnl"].max(skipna=True)),
        "log_path": str(LOG_PATH),
    }
    Path(OUT_ROOT / "pilot_2_8_revised_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log.info("Summary: %s", summary)
    log.info("Pilot 2.8-Revised DONE in %.1f sec", time.time() - t0)


if __name__ == "__main__":
    main()
