"""Add 5 volume features to a NEW feature matrix file.

Source for OHLCV (open, high, low, close, volume):
  - /home/user/workspace/sleeve_A_30pit_v2/panel_volume_joined/<TICKER>.parquet
  - /home/user/workspace/sleeve_A_30pit_v2/panel_volume_joined_expanded/<TICKER>.parquet
Both have columns: ticker, date, open, high, low, close, volume, transactions, volume_real_flag

Features:
  1. vol__zscore_20    = (volume - rollMean20) / rollStd20
  2. vol__ratio_sma50  = volume / rollMean50
  3. vol__dollar_volume = close * volume
  4. vol__obv          = cumsum(sign(close.diff()) * volume) per ticker
  5. vol__vwap_distance = (close - VWAP20) / atr_21
       where VWAP20 = rolling 20-day sum(typical_price * volume) / sum(volume),
       typical_price = (high+low+close)/3

All features are per-ticker (groupby ticker), use t-1 <= values only (no lookahead),
NaN-padded at start of each ticker's history.

The atr_21 column required for feature 5 is taken from the working frame
(atr_21_derived). Where the panel date is outside the canonical matrix dates,
atr_21 is NaN and vol__vwap_distance will also be NaN.

Output:
  /home/user/workspace/optionsr_research/feature_matrix_v3_regime_expanded_leakfree_plus_volume.parquet
"""
from __future__ import annotations

import sys
import logging
from pathlib import Path
import numpy as np
import pandas as pd

ORIG_MATRIX = "/home/user/workspace/optionsr_research/feature_matrix_v3_regime_expanded_leakfree.parquet"
OUT_MATRIX = "/home/user/workspace/optionsr_research/feature_matrix_v3_regime_expanded_leakfree_plus_volume.parquet"
PANEL1 = Path("/home/user/workspace/sleeve_A_30pit_v2/panel_volume_joined")
PANEL2 = Path("/home/user/workspace/sleeve_A_30pit_v2/panel_volume_joined_expanded")
WORKING_FRAME = "/home/user/workspace/optionsr_research/bucket_a/pilot_2_8/_working_frame.parquet"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stdout)
log = logging.getLogger("vol_features")


def load_panel(ticker: str) -> pd.DataFrame | None:
    p1 = PANEL1 / f"{ticker}.parquet"
    p2 = PANEL2 / f"{ticker}.parquet"
    src = None
    if p1.exists():
        src = p1
    elif p2.exists():
        src = p2
    if src is None:
        return None
    df = pd.read_parquet(src)
    return df


def compute_features(p: pd.DataFrame) -> pd.DataFrame:
    """Per-ticker, sorted by date, compute 5 volume features.

    Uses ONLY values up to and including date t (no lookahead — rolling windows
    end at t). For OBV we use sign(close.diff()) which is sign(close_t - close_{t-1}),
    available at end of day t.
    """
    p = p.sort_values("date").reset_index(drop=True)
    vol = p["volume"].astype(float)
    close = p["close"].astype(float)
    high = p["high"].astype(float)
    low = p["low"].astype(float)
    typical = (high + low + close) / 3.0

    # 1) z-score 20
    mu20 = vol.rolling(20, min_periods=20).mean()
    sd20 = vol.rolling(20, min_periods=20).std(ddof=0)
    zscore_20 = (vol - mu20) / sd20.replace(0.0, np.nan)

    # 2) ratio sma50
    mu50 = vol.rolling(50, min_periods=50).mean()
    ratio_sma50 = vol / mu50.replace(0.0, np.nan)

    # 3) dollar volume
    dollar_vol = close * vol

    # 4) OBV
    diff = close.diff()
    sgn = np.sign(diff).fillna(0.0)
    obv_increment = sgn * vol
    obv = obv_increment.cumsum()
    # First bar: OBV starts at 0 (no prior diff)
    obv = obv.fillna(0.0)

    # 5) VWAP-distance: needs atr_21 (joined from working frame)
    tpv = typical * vol
    sum_tpv_20 = tpv.rolling(20, min_periods=20).sum()
    sum_v_20 = vol.rolling(20, min_periods=20).sum()
    vwap_20 = sum_tpv_20 / sum_v_20.replace(0.0, np.nan)

    out = pd.DataFrame({
        "ticker": p["ticker"].values,
        "date": p["date"].values,
        "vol__zscore_20": zscore_20.values,
        "vol__ratio_sma50": ratio_sma50.values,
        "vol__dollar_volume": dollar_vol.values,
        "vol__obv": obv.values,
        "_vwap_20": vwap_20.values,
        "_close": close.values,
    })
    return out


def main():
    log.info("Loading original matrix")
    mtx = pd.read_parquet(ORIG_MATRIX)
    log.info("Matrix: %d rows, %d cols, %d tickers", len(mtx), mtx.shape[1], mtx["ticker"].nunique())

    log.info("Loading working frame for atr_21")
    wf = pd.read_parquet(WORKING_FRAME, columns=["ticker", "date", "atr_21_derived"])
    log.info("Working frame: %d rows", len(wf))

    tickers = sorted(mtx["ticker"].unique())
    log.info("Building volume features for %d tickers", len(tickers))

    feature_dfs = []
    missing = []
    for i, t in enumerate(tickers):
        p = load_panel(t)
        if p is None:
            missing.append(t)
            continue
        p = p[["ticker", "date", "open", "high", "low", "close", "volume"]].copy()
        p["date"] = pd.to_datetime(p["date"])
        # Drop bars with NaN volume or non-positive volume (we still want to compute,
        # but log)
        feats = compute_features(p)
        feature_dfs.append(feats)
        if (i + 1) % 25 == 0:
            log.info("  %d/%d processed", i + 1, len(tickers))

    if missing:
        log.warning("Missing panel for: %s", missing)

    feats_all = pd.concat(feature_dfs, ignore_index=True)
    feats_all["date"] = pd.to_datetime(feats_all["date"])
    log.info("Volume feature rows total: %d", len(feats_all))

    # Join atr_21 from working frame
    wf["date"] = pd.to_datetime(wf["date"])
    feats_all = feats_all.merge(wf, on=["ticker", "date"], how="left")
    feats_all["vol__vwap_distance"] = (
        (feats_all["_close"] - feats_all["_vwap_20"]) / feats_all["atr_21_derived"]
    )
    feats_all = feats_all.drop(columns=["_vwap_20", "_close", "atr_21_derived"])

    # Final feature columns
    vol_cols = [
        "vol__zscore_20", "vol__ratio_sma50", "vol__dollar_volume",
        "vol__obv", "vol__vwap_distance",
    ]
    log.info("Volume feature NaN rates (full panel):")
    for c in vol_cols:
        n_nan = int(feats_all[c].isna().sum())
        log.info("  %s : %d NaN / %d = %.2f%%",
                 c, n_nan, len(feats_all), 100.0 * n_nan / len(feats_all))

    # Now merge into canonical matrix
    mtx["date"] = pd.to_datetime(mtx["date"])
    out = mtx.merge(feats_all[["ticker", "date"] + vol_cols],
                    on=["ticker", "date"], how="left")
    log.info("Merged matrix: %d rows, %d cols", len(out), out.shape[1])

    # Check NaN rate of volume features in canonical matrix range
    log.info("Volume feature NaN rates within canonical matrix dates:")
    for c in vol_cols:
        n_nan = int(out[c].isna().sum())
        log.info("  %s : %d NaN / %d = %.2f%%", c, n_nan, len(out), 100.0 * n_nan / len(out))

    out.to_parquet(OUT_MATRIX, index=False)
    log.info("Saved extended matrix to %s", OUT_MATRIX)

if __name__ == "__main__":
    main()
