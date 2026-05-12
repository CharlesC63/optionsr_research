"""
Pilot 3 v2-C — Phase 1
Build path-aware classification target for each candidate's trade list.

For each trade, walking forward from entry_date+1 in canonical OHLC:
  - profit_level = entry_close + profit_atr_mult * atr_entry
  - stop_level   = entry_close - 1.0 * atr_entry  (fixed)
  - vertical_days = 30
  - stop_close_days = 2 (consecutive closes < stop_level)
  - profit checked first on bar.high (intraday touch)

Output columns:
  entry_dt, ticker, entry_close, atr_entry, profit_atr_mult,
  y_class_path, days_to_event, exit_reason, pnl, sign_pnl

Saves: combo_<id>_path_target.parquet
"""

from __future__ import annotations
import os
import sys
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path("/home/user/workspace/optionsr_research/pilot_3_v2c_path_targets")
OUT_DIR.mkdir(parents=True, exist_ok=True)

PANEL_DIRS = [
    "/home/user/workspace/sleeve_A_30pit_v2/panel_volume_joined",
    "/home/user/workspace/sleeve_A_30pit_v2/panel_volume_joined_expanded",
]

CANDIDATES = [
    {"combo_id": 7117, "sqz_min_dots": 3, "profit_atr_mult": 3.0},
    {"combo_id": 6469, "sqz_min_dots": 2, "profit_atr_mult": 3.0},
    {"combo_id": 7069, "sqz_min_dots": 3, "profit_atr_mult": 2.0},
]
VERTICAL_DAYS = 30
STOP_CLOSE_DAYS = 2

TS = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
LOG_PATH = Path(f"/home/user/workspace/optionsr_session_log/PILOT_3_V2C_PATH_TARGET_BUILD_{TS}.log")
logger = logging.getLogger("path_target")
logger.setLevel(logging.INFO)
fh = logging.FileHandler(LOG_PATH, mode="w")
fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
ch = logging.StreamHandler(sys.stdout)
ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
logger.addHandler(fh)
logger.addHandler(ch)
def log(m): logger.info(m)

# --------- panel loader (cached) ---------
_panel_cache = {}
def load_panel(tk: str) -> pd.DataFrame | None:
    if tk in _panel_cache:
        return _panel_cache[tk]
    for d in PANEL_DIRS:
        p = os.path.join(d, f"{tk}.parquet")
        if os.path.exists(p):
            df = pd.read_parquet(p)
            df["date"] = pd.to_datetime(df["date"]).dt.normalize()
            df = df.sort_values("date").reset_index(drop=True)
            _panel_cache[tk] = df
            return df
    _panel_cache[tk] = None
    return None


def compute_path_target(panel: pd.DataFrame, entry_date: pd.Timestamp, entry_close: float,
                        atr_entry: float, profit_atr_mult: float,
                        vertical_days: int = VERTICAL_DAYS,
                        stop_close_days: int = STOP_CLOSE_DAYS):
    """Walk forward up to vertical_days bars after entry_date.
       Returns (y_class_path, days_to_event, exit_reason).
       exit_reason in {profit, stop, vertical, insufficient_data}
    """
    profit_level = entry_close + profit_atr_mult * atr_entry
    stop_level = entry_close - 1.0 * atr_entry

    # Find idx of entry_date
    entry_date = pd.Timestamp(entry_date).normalize()
    # binary search; panel sorted by date
    idx_arr = panel["date"].values
    pos = np.searchsorted(idx_arr, np.datetime64(entry_date))
    if pos >= len(panel) or pd.Timestamp(idx_arr[pos]) != entry_date:
        # If entry_date not exactly in panel (unexpected); abort
        return (np.nan, np.nan, "entry_not_in_panel")

    consecutive_below_stop = 0
    last_offset = 0
    for offset in range(1, vertical_days + 1):
        i = pos + offset
        if i >= len(panel):
            # data ran out; return as vertical-without-profit, mark insufficient
            return (0, last_offset, "insufficient_data")
        bar = panel.iloc[i]
        last_offset = offset
        bar_high = bar["high"]
        bar_close = bar["close"]
        # 1) profit check
        if pd.notna(bar_high) and bar_high >= profit_level:
            return (1, offset, "profit")
        # 2) stop check (consecutive close < stop)
        if pd.notna(bar_close) and bar_close < stop_level:
            consecutive_below_stop += 1
            if consecutive_below_stop >= stop_close_days:
                return (0, offset, "stop")
        else:
            consecutive_below_stop = 0
    # vertical barrier
    return (0, vertical_days, "vertical")


def build_for_candidate(combo_id: int, profit_atr_mult: float):
    log(f"--- combo {combo_id} (profit_atr_mult={profit_atr_mult}) ---")
    trades_path = f"/home/user/workspace/optionsr_research/pilot_2_8_revised_v2_runs/combo_{combo_id:05d}.parquet"
    trades = pd.read_parquet(trades_path)
    trades["entry_date"] = pd.to_datetime(trades["entry_date"]).dt.normalize()
    log(f"  trades: {trades.shape}, tickers: {trades['ticker'].nunique()}")

    rows = []
    miss_panel = 0
    miss_atr = 0
    for _, r in trades.iterrows():
        tk = r["ticker"]
        panel = load_panel(tk)
        if panel is None:
            miss_panel += 1
            rows.append({"entry_dt": r["entry_date"], "ticker": tk,
                          "entry_close": r["entry_close"], "atr_entry": r["atr_entry"],
                          "profit_atr_mult": profit_atr_mult,
                          "y_class_path": np.nan, "days_to_event": np.nan,
                          "exit_reason": "no_panel", "pnl": r["pnl"]})
            continue
        atr = r["atr_entry"]
        if pd.isna(atr) or atr <= 0:
            miss_atr += 1
            rows.append({"entry_dt": r["entry_date"], "ticker": tk,
                          "entry_close": r["entry_close"], "atr_entry": atr,
                          "profit_atr_mult": profit_atr_mult,
                          "y_class_path": np.nan, "days_to_event": np.nan,
                          "exit_reason": "bad_atr", "pnl": r["pnl"]})
            continue
        y, d, why = compute_path_target(panel, r["entry_date"], r["entry_close"],
                                         atr, profit_atr_mult)
        rows.append({"entry_dt": r["entry_date"], "ticker": tk,
                      "entry_close": r["entry_close"], "atr_entry": atr,
                      "profit_atr_mult": profit_atr_mult,
                      "y_class_path": y, "days_to_event": d,
                      "exit_reason": why, "pnl": r["pnl"]})
    df = pd.DataFrame(rows)
    df["sign_pnl"] = (df["pnl"] > 0).astype(int)
    out_path = OUT_DIR / f"combo_{combo_id:05d}_path_target.parquet"
    df.to_parquet(out_path, index=False)
    log(f"  saved: {out_path}")
    log(f"  miss_panel={miss_panel}, miss_atr={miss_atr}")

    # Diagnostics
    valid = df.dropna(subset=["y_class_path"])
    log(f"  valid rows: {len(valid)} / {len(df)}")
    log(f"  exit_reason counts: {dict(df['exit_reason'].value_counts())}")
    if len(valid):
        log(f"  y_class_path positive rate: {valid['y_class_path'].mean():.3f}")
        log(f"  sign_pnl positive rate:     {valid['sign_pnl'].mean():.3f}")
        log(f"  days_to_event mean: {valid['days_to_event'].mean():.2f}")
        # Cross-tab
        ct = pd.crosstab(valid["y_class_path"].astype(int), valid["sign_pnl"].astype(int),
                          rownames=["y_class_path"], colnames=["sign_pnl"], margins=True)
        log(f"  cross-tab y_class_path vs sign_pnl:\n{ct}")
        # Correlation
        from scipy.stats import pearsonr
        rho, _ = pearsonr(valid["y_class_path"].astype(float), valid["sign_pnl"].astype(float))
        log(f"  Pearson corr (path vs sign): {rho:.4f}")
    return df


def main():
    log("=" * 60)
    log("Pilot 3 v2-C Phase 1: build path-aware targets")
    log(f"VERTICAL_DAYS={VERTICAL_DAYS}, STOP_CLOSE_DAYS={STOP_CLOSE_DAYS}")
    log("=" * 60)
    summary = {}
    for c in CANDIDATES:
        df = build_for_candidate(c["combo_id"], c["profit_atr_mult"])
        valid = df.dropna(subset=["y_class_path"])
        summary[c["combo_id"]] = {
            "n_trades": len(df),
            "n_valid": len(valid),
            "y_class_path_pos_rate": float(valid["y_class_path"].mean()) if len(valid) else None,
            "sign_pnl_pos_rate": float(valid["sign_pnl"].mean()) if len(valid) else None,
            "exit_reason_counts": dict(df["exit_reason"].value_counts()),
        }
    with open(OUT_DIR / "build_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log(f"Wrote summary: {OUT_DIR/'build_summary.json'}")
    log("DONE Phase 1")


if __name__ == "__main__":
    main()
