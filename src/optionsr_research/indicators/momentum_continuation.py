"""Momentum Continuation (TOS-faithful restoration).

Per `MOMENTUM_CONTINUATION_RESTORATION_SPEC.md` (LOCKED).

Defects fixed:
- MC1: Trigger semantics — fire for ANY bar within `signal_window` of last band touch,
  not just the touch bar itself.
- MC2: Band-touch uses `high >= upper_band` / `low <= lower_band` (intraday pierces).
- MC3: Volume SMA period = 50 (not 20), threshold = 1.0x (not 1.3x).
- MC4: MACD inequality is non-strict (`>= 0` / `<= 0`).
- MC5: Expose `bars_since_high_break` / `bars_since_low_break` counters.

Exposes 14 sub-parts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._helpers import bollinger_bands, ema, sma, bars_since_band_touch


SIGNAL_WINDOW = 5
BB_LENGTH = 20
BB_NUM_DEV = 2.0
VOL_AVG_LENGTH = 50
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIG = 9
COUNTER_CAP = 1000


def compute(
    df: pd.DataFrame,
    signal_window: int = SIGNAL_WINDOW,
    bb_length: int = BB_LENGTH,
    bb_num_dev: float = BB_NUM_DEV,
    vol_avg_length: int = VOL_AVG_LENGTH,
    macd_fast: int = MACD_FAST,
    macd_slow: int = MACD_SLOW,
    macd_signal_period: int = MACD_SIG,
) -> pd.DataFrame:
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    has_volume = "volume" in df.columns
    volume = df["volume"].astype(float) if has_volume else pd.Series(np.nan, index=df.index)

    # --- Bollinger Bands
    bb_lower, bb_mid, bb_upper = bollinger_bands(close, bb_length, bb_num_dev)
    bb_width = (bb_upper - bb_lower).replace(0.0, np.nan)
    bb_pct = ((close - bb_lower) / bb_width).astype("float32")

    # --- TOS PH / PL counters (MC1, MC2 — use high/low)
    high_break = (high >= bb_upper).fillna(False)
    low_break = (low <= bb_lower).fillna(False)
    bars_since_high_break = bars_since_band_touch(high_break).clip(upper=COUNTER_CAP)
    bars_since_low_break = bars_since_band_touch(low_break).clip(upper=COUNTER_CAP)

    in_high_window = (bars_since_high_break > 0) & (bars_since_high_break <= signal_window)
    in_low_window = (bars_since_low_break > 0) & (bars_since_low_break <= signal_window)

    # --- Volume filter (MC3 — period 50, threshold 1.0x)
    vol_avg_50 = sma(volume, vol_avg_length)
    vol_ratio_50 = (volume / vol_avg_50.replace(0.0, np.nan)).astype("float32")
    if has_volume:
        vol_ok = (volume > vol_avg_50).fillna(False)
    else:
        # No volume data → treat as pass-through (TOS `if useVolume then ... else yes`)
        vol_ok = pd.Series(True, index=close.index)

    # --- MACD (MC4 — non-strict inequality)
    macd_line = ema(close, macd_fast) - ema(close, macd_slow)
    macd_signal = ema(macd_line, macd_signal_period)
    macd_hist = macd_line - macd_signal

    # --- Buy / Sell (TOS exact)
    buy = (in_high_window & vol_ok & (macd_hist >= 0)).fillna(False)
    sell = (in_low_window & vol_ok & (macd_hist <= 0)).fillna(False)

    # --- Consolidated signal — double-fire collapses to neutral
    signal = pd.Series(
        np.select(
            [buy & ~sell, sell & ~buy],
            [1, -1],
            default=0,
        ),
        index=close.index, dtype="int8",
    )

    return pd.DataFrame({
        # A. Core signal
        "buy": buy.astype("int8"),
        "sell": sell.astype("int8"),
        "signal": signal,
        # B. Continuation counters
        "bars_since_high_break": bars_since_high_break.astype("int32"),
        "bars_since_low_break": bars_since_low_break.astype("int32"),
        # C. MACD intermediates
        "macd_line": macd_line.astype("float32"),
        "macd_signal": macd_signal.astype("float32"),
        "macd_hist": macd_hist.astype("float32"),
        # D. Bollinger components
        "bb_upper": bb_upper.astype("float32"),
        "bb_lower": bb_lower.astype("float32"),
        "bb_pct": bb_pct,
        # E. Volume filter
        "vol_avg_50": vol_avg_50.astype("float32"),
        "vol_ratio_50": vol_ratio_50,
        "vol_ok": vol_ok.astype("int8"),
    }, index=df.index)


PRIMARY_FEATURES = [
    "buy", "sell", "signal",
    "bars_since_high_break", "bars_since_low_break",
    "macd_line", "macd_signal", "macd_hist",
    "bb_upper", "bb_lower", "bb_pct",
    "vol_avg_50", "vol_ratio_50", "vol_ok",
]
