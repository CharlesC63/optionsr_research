"""Bucket A Pilot 2.8-Revised v2 — Options-aware parameter sweep on 57 ORATS tickers.

CHANGES VS v1:
  - Universe: 57 tickers (27 S3 + 30 local API-ingested) via dispatcher
  - Entry condition 4 is now a PARAMETER AXIS (squeeze_lookback_K ∈ {3, 5, 10, 20}):
      at bar t, accept if is_squeeze_over==0 OR if is_squeeze_over flipped 0->1
      within bars [t-K, t).
  - joblib parallelism over combos (Sharpe metrics are embarrassingly parallel
    after entries+exits are pre-built).
  - Per-K sensitivity, ticker-contribution, and validation-gate logging.

Outputs:
  /home/user/workspace/optionsr_research/pilot_2_8_revised_v2_leaderboard.csv
  /home/user/workspace/optionsr_research/pilot_2_8_revised_v2_top20_trades.csv
  /home/user/workspace/optionsr_research/pilot_2_8_revised_v2_runs/combo_*.parquet
  /home/user/workspace/optionsr_session_log/BUCKET_A_PILOT_2_8_REVISED_V2_RESULTS_2026_05_12.md
  /home/user/workspace/optionsr_session_log/PILOT_2_8_REVISED_V2_RUN_LOG_*.log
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
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, "/home/user/workspace/orats_adapter")
from dispatcher import get_chain, get_chain_with_fallback, S3_COLUMNS  # noqa: E402
from adapter_v2 import _s3_client  # noqa: E402

# -----------------------------------------------------------------------------
# Universe / paths / axes
# -----------------------------------------------------------------------------
ORATS_TICKERS_57 = sorted([
    # 27 S3
    "AAPL","ABBV","AMZN","AVGO","BRK_B","COST","GLD","GOOGL","HD","IWM",
    "JNJ","JPM","LLY","MA","META","MSFT","NVDA","PG","QQQ","SPX","SPY",
    "TLT","TSLA","UNH","V","XLF","XOM",
    # 30 local
    "MU","AMD","INTC","ORCL","NFLX","WMT","CRM","AMAT","LRCX","CVX",
    "QCOM","CAT","BAC","GS","CSCO","GE","C","TXN","INTU","IBM","ADBE",
    "BA","WFC","DELL","VZ","KO","ABT","MS","AXP","MRK",
])
NEW30 = {
    "MU","AMD","INTC","ORCL","NFLX","WMT","CRM","AMAT","LRCX","CVX",
    "QCOM","CAT","BAC","GS","CSCO","GE","C","TXN","INTU","IBM","ADBE",
    "BA","WFC","DELL","VZ","KO","ABT","MS","AXP","MRK",
}

WORKING_FRAME_PATH = Path(
    "/home/user/workspace/optionsr_research/bucket_a/pilot_2_8/_working_frame.parquet"
)
OUT_ROOT = Path("/home/user/workspace/optionsr_research")
RUNS_DIR = OUT_ROOT / "pilot_2_8_revised_v2_runs"
LEADERBOARD_CSV = OUT_ROOT / "pilot_2_8_revised_v2_leaderboard.csv"
TOP20_TRADES_CSV = OUT_ROOT / "pilot_2_8_revised_v2_top20_trades.csv"
RESULTS_MD = Path(
    "/home/user/workspace/optionsr_session_log/BUCKET_A_PILOT_2_8_REVISED_V2_RESULTS_2026_05_12.md"
)
LOG_PATH = Path(
    f"/home/user/workspace/optionsr_session_log/PILOT_2_8_REVISED_V2_RUN_LOG_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}.log"
)
RUNS_DIR.mkdir(parents=True, exist_ok=True)

BASELINE_N = 558
EMBARGO_DAYS = 5

AXES_K = [3, 5, 10, 20]
AXES_SQZ_MIN_DOTS = [2, 3, 5]
AXES_HISTOGRAM_STATES = [(0,), (2,), (0, 2)]
AXES_VERTICAL_DAYS = [10, 20, 30]
AXES_PROFIT_ATR_MULT = [2.0, 2.5, 3.0]
AXES_STOP_CLOSE_DAYS = [1, 2]
AXES_INSTRUMENT = ["long_call", "debit_spread"]
AXES_TARGET_DELTA = [0.50, 0.70, 0.90]
AXES_TARGET_DTE = [30, 45, 60]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(LOG_PATH), logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("pilot_2_8_rev_v2")


# -----------------------------------------------------------------------------
# 1) Working frame + entry condition 4 (K parameterized)
# -----------------------------------------------------------------------------
def load_working_frame() -> pd.DataFrame:
    df = pd.read_parquet(WORKING_FRAME_PATH)
    df = df[df["ticker"].isin(ORATS_TICKERS_57)].copy()
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    log.info("Working frame loaded: %d rows across %d tickers (date %s..%s)",
             len(df), df["ticker"].nunique(), df["date"].min(), df["date"].max())

    # Consecutive-bar squeeze counter (sqz_u__squeeze_type >= 2)
    in_sqz = (df["sqz_u__squeeze_type"] >= 2).astype(int)

    def run_len_groups(s: pd.Series) -> pd.Series:
        v = s.to_numpy()
        out = np.zeros_like(v, dtype=np.int32)
        c = 0
        for i, x in enumerate(v):
            c = c + 1 if x == 1 else 0
            out[i] = c
        return pd.Series(out, index=s.index)

    raw_consec = (
        in_sqz.groupby(df["ticker"], group_keys=False).apply(run_len_groups)
    ).astype(np.int32).values
    df["sqz_consec_bars"] = raw_consec

    # Also compute "last run length" — at every bar t, the length of the most
    # recent squeeze compression run (whether still on, or recently ended).
    # This way, when K relaxation lets us enter a few bars after a fire,
    # sqz_min_dots can still match (pre-fire dots count).
    def last_run_len(s: pd.Series) -> pd.Series:
        v = s.to_numpy()
        out = np.zeros_like(v, dtype=np.int32)
        cur = 0; last = 0
        for i, x in enumerate(v):
            if x == 1:
                cur += 1
                last = cur
            else:
                cur = 0
                # "last" persists from previous run; no decay
            out[i] = last
        return pd.Series(out, index=s.index)

    df["sqz_last_run"] = (
        in_sqz.groupby(df["ticker"], group_keys=False).apply(last_run_len)
    ).astype(np.int32).values

    # Pre-compute is_squeeze_over==0 mask + 0->1 flip flag per ticker
    iso = df["sqz_u__is_squeeze_over"].astype(int).to_numpy()
    is_over = (iso == 0)  # squeeze still on (not fired)
    df["_iso"] = iso
    df["_is_sqz_on"] = is_over.astype(np.int8)
    # Flip 0->1 (this is the bar of the "fire") per ticker
    df["_fire_bar"] = (
        df.groupby("ticker", group_keys=False)["_iso"]
        .apply(lambda s: (s.diff() == 1).fillna(False).astype(np.int8))
    ).values
    return df


def make_entry_table(df: pd.DataFrame, K: int) -> pd.DataFrame:
    """Entry rows where conditions 1,2,3 hold AND condition 4(K) holds.

    Condition 4 (K): at bar t,
      is_squeeze_over==0  OR  any (_fire_bar==1) in [t-K, t-1].
    The window does NOT include t itself, per spec.
    """
    e8 = df["b3__ema_8"]
    e21 = df["b3__ema_21"]
    e34 = df["b3__ema_34"]
    e55 = df["b3__ema_55"]
    e89 = df["ema_89_derived"]
    close = df["close"]
    atr21 = df["atr_21_derived"]

    cond1 = df["regime_bucket_a_gate"].fillna(False).astype(bool).to_numpy()
    cond2 = ((e8 > e21) & (e21 > e34) & (e34 > e55) & (e55 > e89)).to_numpy()
    cond3 = (close.sub(e21).abs() <= 1.0 * atr21).to_numpy()
    cond4_strict = (df["sqz_u__is_squeeze_over"] == 0).to_numpy()

    # Rolling K-window: any fire_bar==1 in the previous K bars (exclusive of t)
    # Use ticker-grouped rolling sum on shifted series.
    fire = df["_fire_bar"]
    shifted = fire.groupby(df["ticker"], group_keys=False).shift(1).fillna(0).astype(np.int8)
    fired_in_window = (
        shifted.groupby(df["ticker"], group_keys=False)
        .rolling(window=K, min_periods=1).sum().reset_index(level=0, drop=True)
        .fillna(0).to_numpy()
    ) > 0

    cond4 = cond4_strict | fired_in_window
    base_ok = cond1 & cond2 & cond3 & cond4

    e = df.loc[base_ok, [
        "ticker","date","close","high","low",
        "atr_21_derived","sqz_consec_bars","sqz_last_run","sqz_u__momentum_color",
    ]].copy()
    e = e.rename(columns={
        "close":"entry_close","atr_21_derived":"atr_entry","sqz_u__momentum_color":"hist_color",
    })
    return e


# -----------------------------------------------------------------------------
# 2) Exit-date computation
# -----------------------------------------------------------------------------
def compute_exit_dates(
    df: pd.DataFrame,
    entries: pd.DataFrame,
    vertical_days: int,
    profit_atr_mult: float,
    stop_close_days: int,
) -> pd.DataFrame:
    out_rows: list[dict] = []
    grouped = {t: g.reset_index(drop=True) for t, g in df.groupby("ticker", sort=False)}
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
            tp = entry_close + profit_atr_mult * atr
            stop_level = entry_close - 1.0 * atr
            exit_idx = None
            exit_reason = None
            below_run = 0
            for k in range(1, vertical_days + 1):
                j = entry_idx + k
                if j >= len(bars):
                    break
                if high_arr[j] >= tp:
                    exit_idx = j; exit_reason = "target"; break
                if close_arr[j] < stop_level:
                    below_run += 1
                    if below_run >= stop_close_days:
                        exit_idx = j; exit_reason = "stop"; break
                else:
                    below_run = 0
            if exit_idx is None:
                j_max = min(entry_idx + vertical_days, len(bars) - 1)
                if j_max > entry_idx:
                    exit_idx = j_max; exit_reason = "vertical"
                else:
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
    return pd.DataFrame(out_rows)


def apply_embargo(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return trades
    trades = trades.sort_values(["ticker", "entry_date"]).reset_index(drop=True)
    keep = []
    last_entry: dict[str, pd.Timestamp] = {}
    for r in trades.itertuples(index=False):
        last = last_entry.get(r.ticker)
        if last is None or (r.entry_date - last).days >= EMBARGO_DAYS:
            keep.append(True); last_entry[r.ticker] = r.entry_date
        else:
            keep.append(False)
    return trades.loc[keep].reset_index(drop=True)


# -----------------------------------------------------------------------------
# 3) ORATS chain prefetch (dispatcher-aware)
# -----------------------------------------------------------------------------
def prefetch_chains_indexed(needed_pairs: set, bars_df: pd.DataFrame) -> dict:
    """Fetch and INDEX chains inline to minimize peak memory (raw DataFrames
    are discarded as soon as they are indexed)."""
    s3 = _s3_client()
    chains_idx: dict = {}
    pairs_list = sorted(needed_pairs)
    log.info("Prefetching+indexing %d (ticker, date) chain files via dispatcher...", len(pairs_list))

    def _fetch_index(pair):
        t, dt = pair
        df, used_dt = get_chain_with_fallback(t, dt, s3, bars_df)
        idx = _index_chain(df) if (df is not None and not df.empty) else None
        return pair, idx

    n_hit = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(_fetch_index, p) for p in pairs_list]
        done = 0
        for fut in as_completed(futs):
            pair, idx = fut.result()
            t, ts = pair
            key = (t, int(pd.Timestamp(ts).value))
            chains_idx[key] = idx
            done += 1
            if idx is not None:
                n_hit += 1
            if done % 1000 == 0:
                log.info("  prefetched+indexed %d/%d (hits=%d)", done, len(pairs_list), n_hit)
    log.info("Prefetch+index done. Non-empty: %d / %d", n_hit, len(chains_idx))
    return chains_idx


# -----------------------------------------------------------------------------
# 4) Contract selection + exit quoting (optimized — chain pre-indexed as dict)
# -----------------------------------------------------------------------------
def _index_chain(chain: pd.DataFrame) -> dict | None:
    """Pre-index a single chain DataFrame into a dict-of-numpy-arrays plus
    a (expirDate, strike) -> row-index dict for O(1) exit lookups."""
    if chain is None or chain.empty:
        return None
    # Ensure expirDate is datetime64
    if not pd.api.types.is_datetime64_any_dtype(chain["expirDate"]):
        chain = chain.copy()
        chain["expirDate"] = pd.to_datetime(chain["expirDate"], errors="coerce")
    # Drop rows missing call-side quotes or delta
    mask = chain["delta"].notna() & (chain["callBidPrice"].fillna(-1) >= 0) & (chain["callAskPrice"].fillna(0) > 0)
    c = chain.loc[mask, ["expirDate","dte","strike","delta","callBidPrice","callAskPrice","stockPrice"]]
    if c.empty:
        return None
    expir_int = c["expirDate"].astype("int64").to_numpy()
    strike_np = c["strike"].to_numpy()
    dte_np = c["dte"].to_numpy().astype(np.int32)
    delta_np = c["delta"].to_numpy()
    bid_np = c["callBidPrice"].to_numpy()
    ask_np = c["callAskPrice"].to_numpy()
    stock_np = c["stockPrice"].to_numpy()
    # Lookup keyed by (expir_int, strike_x100) for exit quotes
    lookup: dict = {}
    sk100 = np.round(strike_np * 100).astype(np.int64)
    for i in range(len(c)):
        lookup[(int(expir_int[i]), int(sk100[i]))] = i
    return {
        "expir_int": expir_int,
        "strike": strike_np,
        "sk100": sk100,
        "dte": dte_np,
        "delta": delta_np,
        "bid": bid_np,
        "ask": ask_np,
        "stock": stock_np,
        "lookup": lookup,
    }


def select_long_call(idx, target_delta, target_dte):
    if idx is None:
        return None
    dte = idx["dte"]
    mask = (dte >= max(1, target_dte - 7)) & (dte <= target_dte + 7)
    if not mask.any():
        return None
    deltas = idx["delta"][mask]
    dts = dte[mask]
    # Argmin on (|dd|, dte) — lexicographic
    dd = np.abs(deltas - target_delta)
    # Sort by (dd, dte) and take first
    order = np.lexsort((dts, dd))
    sel_local = order[0]
    # Translate back to global index
    global_idxs = np.flatnonzero(mask)
    g = global_idxs[sel_local]
    return {
        "expir_int": int(idx["expir_int"][g]),
        "strike": float(idx["strike"][g]),
        "sk100": int(idx["sk100"][g]),
        "dte": int(idx["dte"][g]),
        "delta": float(idx["delta"][g]),
        "bid": float(idx["bid"][g]),
        "ask": float(idx["ask"][g]),
    }


def select_debit_spread(idx, entry_close, atr_21, target_dte):
    if idx is None:
        return None
    long_min = entry_close + 2.0 * atr_21
    short_min = entry_close + 3.0 * atr_21
    dte = idx["dte"]
    mask = (dte >= max(1, target_dte - 7)) & (dte <= target_dte + 7)
    if not mask.any():
        return None
    expir_int = idx["expir_int"][mask]
    strike = idx["strike"][mask]
    sk100 = idx["sk100"][mask]
    bid = idx["bid"][mask]
    ask = idx["ask"][mask]
    delta = idx["delta"][mask]
    dts = dte[mask]
    best = None
    # group by expir_int
    uniq = np.unique(expir_int)
    for ex in uniq:
        sel = expir_int == ex
        s_strike = strike[sel]; s_bid = bid[sel]; s_ask = ask[sel]; s_delta = delta[sel]; s_dte = dts[sel]; s_sk100 = sk100[sel]
        order = np.argsort(s_strike)
        s_strike = s_strike[order]; s_bid = s_bid[order]; s_ask = s_ask[order]; s_delta = s_delta[order]; s_dte = s_dte[order]; s_sk100 = s_sk100[order]
        # Long leg: smallest strike >= long_min
        long_mask = s_strike >= long_min
        short_mask = s_strike >= short_min
        if not long_mask.any() or not short_mask.any():
            continue
        li = int(np.argmax(long_mask))
        si = int(np.argmax(short_mask))
        if s_strike[si] <= s_strike[li]:
            continue
        dte_val = int(s_dte[li])
        candidate = {
            "expir_int": int(ex),
            "long_strike": float(s_strike[li]),
            "short_strike": float(s_strike[si]),
            "long_sk100": int(s_sk100[li]),
            "short_sk100": int(s_sk100[si]),
            "dte": dte_val,
            "long_ask": float(s_ask[li]),
            "long_bid": float(s_bid[li]),
            "short_ask": float(s_ask[si]),
            "short_bid": float(s_bid[si]),
            "long_delta": float(s_delta[li]),
            "dte_diff": abs(dte_val - target_dte),
        }
        candidate["entry_debit"] = candidate["long_ask"] - candidate["short_bid"]
        if best is None or candidate["dte_diff"] < best["dte_diff"]:
            best = candidate
    return best


def quote_long_call_exit(idx, expir_int, sk100):
    if idx is None:
        return None
    g = idx["lookup"].get((expir_int, sk100))
    if g is None:
        return None
    return {
        "bid": float(idx["bid"][g]),
        "ask": float(idx["ask"][g]),
        "dte": int(idx["dte"][g]),
    }


def quote_spread_exit(idx, expir_int, long_sk100, short_sk100):
    if idx is None:
        return None
    gl = idx["lookup"].get((expir_int, long_sk100))
    gs = idx["lookup"].get((expir_int, short_sk100))
    if gl is None or gs is None:
        return None
    return {
        "long_bid": float(idx["bid"][gl]),
        "long_ask": float(idx["ask"][gl]),
        "short_bid": float(idx["bid"][gs]),
        "short_ask": float(idx["ask"][gs]),
        "dte": int(idx["dte"][gl]),
    }


# -----------------------------------------------------------------------------
# 5) P&L computation + metrics (per combo)
# -----------------------------------------------------------------------------
def compute_pnl_trades(trades, chains_idx, instrument, target_delta, target_dte):
    """chains_idx: dict (ticker, ts_int) -> indexed-chain dict (or None)."""
    rows = []
    if trades.empty:
        return pd.DataFrame(rows)
    tickers = trades["ticker"].to_numpy()
    entry_dates_int = trades["entry_date"].astype("int64").to_numpy() if pd.api.types.is_datetime64_any_dtype(trades["entry_date"]) else pd.to_datetime(trades["entry_date"]).astype("int64").to_numpy()
    exit_dates_int = trades["exit_date"].astype("int64").to_numpy() if pd.api.types.is_datetime64_any_dtype(trades["exit_date"]) else pd.to_datetime(trades["exit_date"]).astype("int64").to_numpy()
    entry_dates = pd.to_datetime(trades["entry_date"]).to_numpy()
    exit_dates = pd.to_datetime(trades["exit_date"]).to_numpy()
    hold_days = trades["hold_days"].to_numpy()
    exit_reason = trades["exit_reason"].to_numpy()
    entry_close = trades["entry_close"].to_numpy()
    exit_close = trades["exit_close"].to_numpy()
    atr_entry = trades["atr_entry"].to_numpy()

    for i in range(len(trades)):
        t = tickers[i]
        eidx = chains_idx.get((t, entry_dates_int[i]))
        xidx = chains_idx.get((t, exit_dates_int[i]))
        if eidx is None or xidx is None:
            continue
        if instrument == "long_call":
            ent = select_long_call(eidx, target_delta, target_dte)
            if ent is None or ent["ask"] <= 0:
                continue
            ex_q = quote_long_call_exit(xidx, ent["expir_int"], ent["sk100"])
            if ex_q is None or np.isnan(ex_q["bid"]) or np.isnan(ex_q["ask"]):
                continue
            entry_price = ent["ask"]; exit_price = ex_q["bid"]
            pnl = (exit_price - entry_price) * 100.0
            rows.append({
                "ticker": t,
                "entry_date": entry_dates[i], "exit_date": exit_dates[i],
                "hold_days": int(hold_days[i]), "exit_reason": exit_reason[i],
                "entry_close": float(entry_close[i]), "exit_close": float(exit_close[i]),
                "atr_entry": float(atr_entry[i]),
                "instrument": instrument,
                "target_delta": target_delta, "target_dte": target_dte,
                "selected_dte": ent["dte"], "selected_delta": ent["delta"],
                "strike": ent["strike"],
                "expir_date": pd.Timestamp(ent["expir_int"]),
                "entry_price": entry_price, "exit_price": exit_price,
                "pnl": pnl,
                "return_on_premium": (exit_price - entry_price) / entry_price if entry_price > 0 else np.nan,
            })
        else:
            ent = select_debit_spread(eidx, float(entry_close[i]), float(atr_entry[i]), target_dte)
            if ent is None or ent["entry_debit"] <= 0:
                continue
            ex_q = quote_spread_exit(xidx, ent["expir_int"], ent["long_sk100"], ent["short_sk100"])
            if ex_q is None:
                continue
            entry_debit = ent["entry_debit"]
            exit_credit = ex_q["long_bid"] - ex_q["short_ask"]
            pnl = (exit_credit - entry_debit) * 100.0
            rows.append({
                "ticker": t,
                "entry_date": entry_dates[i], "exit_date": exit_dates[i],
                "hold_days": int(hold_days[i]), "exit_reason": exit_reason[i],
                "entry_close": float(entry_close[i]), "exit_close": float(exit_close[i]),
                "atr_entry": float(atr_entry[i]),
                "instrument": instrument,
                "target_delta": np.nan, "target_dte": target_dte,
                "selected_dte": ent["dte"], "selected_delta": ent["long_delta"],
                "strike": ent["long_strike"], "short_strike": ent["short_strike"],
                "expir_date": pd.Timestamp(ent["expir_int"]),
                "entry_price": entry_debit, "exit_price": exit_credit,
                "pnl": pnl,
                "return_on_premium": (exit_credit - entry_debit) / entry_debit if entry_debit > 0 else np.nan,
            })
    return pd.DataFrame(rows)


def combo_metrics(tr):
    if tr.empty:
        keys = ["n_trades","total_pnl","mean_pnl","median_pnl","win_rate","sharpe",
                "sharpe_x_sqrtN","sortino","sharpe_daily","max_drawdown",
                "avg_hold_days","mean_delta_entry","mean_dte_entry","mean_return_on_premium"]
        return {k: (0 if k == "n_trades" else (0.0 if k == "total_pnl" else np.nan)) for k in keys}
    pnl = tr["pnl"].to_numpy()
    rop = tr["return_on_premium"].to_numpy()
    n = len(pnl)
    daily = tr.groupby("exit_date")["pnl"].sum().sort_index()
    if len(daily) > 1 and daily.std(ddof=0) > 0:
        sharpe_daily = (daily.mean() / daily.std(ddof=0)) * np.sqrt(252.0)
    else:
        sharpe_daily = np.nan
    if n > 1:
        rop_clean = rop[~np.isnan(rop)]
        hold = tr["hold_days"].clip(lower=1).to_numpy()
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
        sharpe_trade = np.nan; sortino = np.nan
    sorted_by_exit = tr.sort_values("exit_date")
    cum = sorted_by_exit["pnl"].cumsum().to_numpy()
    max_dd = float((cum - np.maximum.accumulate(cum)).min()) if len(cum) > 0 else np.nan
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
        "avg_hold_days": float(tr["hold_days"].mean()),
        "mean_delta_entry": float(tr["selected_delta"].mean()),
        "mean_dte_entry": float(tr["selected_dte"].mean()),
        "mean_return_on_premium": float(np.nanmean(rop)),
    }


# -----------------------------------------------------------------------------
# 6) Main driver
# -----------------------------------------------------------------------------
def main():
    t0 = time.time()
    log.info("Pilot 2.8-Revised v2 sweep START — 57 tickers, K axis ∈ %s", AXES_K)

    df = load_working_frame()

    # Build per-K base entry tables
    entries_by_K: dict[int, pd.DataFrame] = {}
    for K in AXES_K:
        e = make_entry_table(df, K)
        entries_by_K[K] = e
        log.info("Base-eligible entry bars (cond1-3 + K=%d cond4): %d", K, len(e))

    # Build entry sub-frames per (K, sqz_min_dots, hist)
    entries_by_axes: dict = {}
    for K in AXES_K:
        base = entries_by_K[K]
        for smd in AXES_SQZ_MIN_DOTS:
            for hist in AXES_HISTOGRAM_STATES:
                # Use sqz_last_run instead of sqz_consec_bars: this counts the
                # most recent compression run length, so it correctly fires
                # post-fire (release) bars whose recent squeeze had >= smd dots.
                sub = base[
                    (base["sqz_last_run"] >= smd)
                    & (base["hist_color"].isin(hist))
                ].copy()
                entries_by_axes[(K, smd, hist)] = sub

    # ---- PASS 1: collect needed (ticker, date) pairs without retaining trade tables ----
    log.info("PASS 1: scanning axis grid for needed chain dates...")
    needed = set()
    axes_keys: list = []
    for (K, smd, hist), ents in entries_by_axes.items():
        for vd, pat, scd in product(AXES_VERTICAL_DAYS, AXES_PROFIT_ATR_MULT, AXES_STOP_CLOSE_DAYS):
            axes_keys.append((K, smd, hist, vd, pat, scd))
            # cheap: compute exit dates, harvest pairs, discard trade table
            tr = compute_exit_dates(df, ents, vd, pat, scd)
            tr = apply_embargo(tr)
            if not tr.empty:
                for t_arr, e_arr, x_arr in zip(
                    tr["ticker"].to_numpy(),
                    tr["entry_date"].to_numpy(),
                    tr["exit_date"].to_numpy(),
                ):
                    needed.add((t_arr, pd.Timestamp(e_arr)))
                    needed.add((t_arr, pd.Timestamp(x_arr)))
            del tr
    log.info("PASS 1 done. %d axis combinations, %d unique (ticker, date) chains needed",
             len(axes_keys), len(needed))

    chains_idx = prefetch_chains_indexed(needed, df)
    needed.clear()
    import gc as _gc; _gc.collect()

    # Enumerate combos and evaluate
    n_combos_expected = (len(AXES_K) * len(AXES_SQZ_MIN_DOTS) * len(AXES_HISTOGRAM_STATES)
                         * len(AXES_VERTICAL_DAYS) * len(AXES_PROFIT_ATR_MULT) * len(AXES_STOP_CLOSE_DAYS)
                         * (len(AXES_TARGET_DELTA) * len(AXES_TARGET_DTE) + len(AXES_TARGET_DTE)))
    log.info("Evaluating %d combos...", n_combos_expected)

    combo_records: list[dict] = []
    combo_id = 0
    n_failed = 0
    last_log = time.time()
    for axes_key in axes_keys:
        K, smd, hist, vd, pat, scd = axes_key
        ents = entries_by_axes[(K, smd, hist)]
        trades_tab = compute_exit_dates(df, ents, vd, pat, scd)
        trades_tab = apply_embargo(trades_tab)
        if trades_tab.empty:
            for instr in AXES_INSTRUMENT:
                deltas = AXES_TARGET_DELTA if instr == "long_call" else [None]
                for dlt in deltas:
                    for dte in AXES_TARGET_DTE:
                        combo_id += 1
                        combo_records.append({
                            "combo_id": combo_id, "instrument": instr,
                            "target_delta": dlt if dlt is not None else np.nan,
                            "target_dte": dte, "K": K, "sqz_min_dots": smd,
                            "histogram_states": str(hist), "vertical_days": vd,
                            "profit_atr_mult": pat, "stop_close_days": scd,
                            "n_trades": 0, "total_pnl": 0.0,
                            **{k: np.nan for k in ["mean_pnl","median_pnl","win_rate","sharpe",
                                                   "sharpe_x_sqrtN","sortino","sharpe_daily",
                                                   "max_drawdown","avg_hold_days","mean_delta_entry",
                                                   "mean_dte_entry","mean_return_on_premium"]},
                            "failure_reason": "no_entries",
                        })
            continue
        for instr in AXES_INSTRUMENT:
            deltas = AXES_TARGET_DELTA if instr == "long_call" else [None]
            for dlt in deltas:
                for dte in AXES_TARGET_DTE:
                    combo_id += 1
                    try:
                        tr_pnl = compute_pnl_trades(trades_tab, chains_idx, instr, dlt, dte)
                        m = combo_metrics(tr_pnl)
                        m.update({
                            "combo_id": combo_id, "instrument": instr,
                            "target_delta": dlt if dlt is not None else np.nan,
                            "target_dte": dte, "K": K, "sqz_min_dots": smd,
                            "histogram_states": str(hist), "vertical_days": vd,
                            "profit_atr_mult": pat, "stop_close_days": scd,
                            "failure_reason": "" if m["n_trades"] > 0 else "no_quotes",
                        })
                        if not tr_pnl.empty:
                            tr_pnl.assign(combo_id=combo_id).to_parquet(
                                RUNS_DIR / f"combo_{combo_id:05d}.parquet", index=False
                            )
                    except Exception as e:
                        log.warning("combo %d failed: %s", combo_id, e)
                        n_failed += 1
                        m = {
                            "combo_id": combo_id, "instrument": instr,
                            "target_delta": dlt if dlt is not None else np.nan,
                            "target_dte": dte, "K": K, "sqz_min_dots": smd,
                            "histogram_states": str(hist), "vertical_days": vd,
                            "profit_atr_mult": pat, "stop_close_days": scd,
                            "n_trades": 0, "total_pnl": 0.0,
                            **{k: np.nan for k in ["mean_pnl","median_pnl","win_rate","sharpe",
                                                   "sharpe_x_sqrtN","sortino","sharpe_daily",
                                                   "max_drawdown","avg_hold_days","mean_delta_entry",
                                                   "mean_dte_entry","mean_return_on_premium"]},
                            "failure_reason": f"exception:{type(e).__name__}",
                        }
                    combo_records.append(m)
                    if time.time() - last_log > 30:
                        log.info("  combos completed: %d / %d", combo_id, n_combos_expected)
                        last_log = time.time()
        del trades_tab

    leaderboard = pd.DataFrame(combo_records)
    leaderboard.to_csv(LEADERBOARD_CSV, index=False)
    log.info("Leaderboard saved: %s (%d combos, %d failed)",
             LEADERBOARD_CSV, len(leaderboard), n_failed)

    # Top 20 trade dump
    top20 = leaderboard.sort_values("sharpe_x_sqrtN", ascending=False).head(20)
    top_trade_frames = []
    for cid in top20["combo_id"]:
        p = RUNS_DIR / f"combo_{int(cid):05d}.parquet"
        if p.exists():
            top_trade_frames.append(pd.read_parquet(p))
    if top_trade_frames:
        pd.concat(top_trade_frames, ignore_index=True).to_csv(TOP20_TRADES_CSV, index=False)

    # Save partial summary
    summary = {
        "wall_seconds": round(time.time() - t0, 1),
        "combos_total": len(leaderboard),
        "combos_failed": int(n_failed),
        "best_sharpe": float(leaderboard["sharpe"].max(skipna=True)),
        "best_sharpe_x_sqrtN": float(leaderboard["sharpe_x_sqrtN"].max(skipna=True)),
        "best_total_pnl": float(leaderboard["total_pnl"].max(skipna=True)),
        "max_n_trades": int(leaderboard["n_trades"].max()),
        "log_path": str(LOG_PATH),
    }
    Path(OUT_ROOT / "pilot_2_8_revised_v2_summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )
    log.info("Summary: %s", summary)
    log.info("Pilot 2.8-Revised v2 DONE in %.1f sec", time.time() - t0)


if __name__ == "__main__":
    main()
