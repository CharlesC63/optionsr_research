"""Reversal Signals — TOS-faithful FULL REWRITE.

Per `REVERSAL_SIGNALS_RESTORATION_SPEC.md` (LOCKED).

The previous port detected an unrelated candlestick "key reversal day" pattern.
TOS Reversal Signals is a HOLB/LOHB latch-and-reclaim detector:

- At each 21-bar low, latch the HIGH of that bar as HOLB (High Of Lowest Bar)
- Buy fires on the first bar that closes above the latched HOLB (counter 0→1)
- Gate by `PL <= 5` (within signal_window bars of a lower-BB pierce)
- Mirror for sells (LOHB at 21-bar highs)

Defects fixed:
- RS1: Replace candle pattern with HOLB/LOHB reclaim state machine.
- RS2/RS3: Expose HOLB/LOHB latch + closed_above_holb counters.
- RS4: Add PH/PL band-touch counters (shared with Momentum Continuation).
- RS5: Add the PL/PH window gate on final buy/sell.

Exposes 18 sub-parts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._helpers import bars_since_band_touch, bollinger_bands


EXTREME_LOOKBACK = 21
SIGNAL_WINDOW = 5
BB_LENGTH = 20
BB_NUM_DEV = 2.0


def compute(
    df: pd.DataFrame,
    extreme_lookback: int = EXTREME_LOOKBACK,
    signal_window: int = SIGNAL_WINDOW,
    bb_length: int = BB_LENGTH,
    bb_num_dev: float = BB_NUM_DEV,
) -> pd.DataFrame:
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)

    # --- 21-bar extremes (TOS Lowest/Highest of 21)
    extreme_low_n = low.rolling(extreme_lookback, min_periods=extreme_lookback).min()
    extreme_high_n = high.rolling(extreme_lookback, min_periods=extreme_lookback).max()
    low_bar = (low == extreme_low_n).fillna(False)
    high_bar = (high == extreme_high_n).fillna(False)

    # --- HOLB / LOHB latches (carry-forward the high of the most recent lowBar)
    holb = high.where(low_bar).ffill().astype("float64")
    lohb = low.where(high_bar).ffill().astype("float64")

    # --- closed_above_holb counter
    # Increment when close > holb, reset to 0 on lowBar.
    # Strict inequality per TOS `else if close > HOLB`.
    above_holb = (close > holb) & ~low_bar & holb.notna()
    # Group by cumulative count of lowBar events. Within each group reset.
    grp_holb = low_bar.cumsum()
    closed_above_holb = above_holb.groupby(grp_holb).cumsum().astype("int32")
    closed_above_holb = closed_above_holb.where(~low_bar, 0)

    # closed_below_lohb mirror
    below_lohb = (close < lohb) & ~high_bar & lohb.notna()
    grp_lohb = high_bar.cumsum()
    closed_below_lohb = below_lohb.groupby(grp_lohb).cumsum().astype("int32")
    closed_below_lohb = closed_below_lohb.where(~high_bar, 0)

    # --- Raw 0→1 transitions (buy_raw / sell_raw)
    buy_raw = (
        (closed_above_holb == 1) & (closed_above_holb.shift(1) == 0)
    ).fillna(False)
    sell_raw = (
        (closed_below_lohb == 1) & (closed_below_lohb.shift(1) == 0)
    ).fillna(False)

    # --- Bollinger Bands + PH/PL counters
    bb_lower, _, bb_upper = bollinger_bands(close, bb_length, bb_num_dev)
    bb_width = (bb_upper - bb_lower).replace(0.0, np.nan)
    bb_pct = ((close - bb_lower) / bb_width).astype("float32")

    high_break = (high >= bb_upper).fillna(False)
    low_break = (low <= bb_lower).fillna(False)
    bars_since_high_break = bars_since_band_touch(high_break)
    bars_since_low_break = bars_since_band_touch(low_break)

    in_pl_window = (bars_since_low_break > 0) & (bars_since_low_break <= signal_window)
    in_ph_window = (bars_since_high_break > 0) & (bars_since_high_break <= signal_window)

    # --- Final gated signal (RS5)
    buy = (buy_raw & in_pl_window).fillna(False)
    sell = (sell_raw & in_ph_window).fillna(False)

    signal = pd.Series(
        np.select(
            [buy & ~sell, sell & ~buy],
            [1, -1],
            default=0,
        ),
        index=close.index, dtype="int8",
    )

    # --- Distance features
    close_minus_holb_pct = ((close - holb) / holb.replace(0.0, np.nan)).astype("float32")
    close_minus_lohb_pct = ((close - lohb) / lohb.replace(0.0, np.nan)).astype("float32")

    return pd.DataFrame({
        # A. Core
        "buy": buy.astype("int8"),
        "sell": sell.astype("int8"),
        "signal": signal,
        # B. HOLB/LOHB state
        "low_bar": low_bar.astype("int8"),
        "high_bar": high_bar.astype("int8"),
        "holb": holb.astype("float32"),
        "lohb": lohb.astype("float32"),
        "closed_above_holb": closed_above_holb,
        "closed_below_lohb": closed_below_lohb,
        # C. Raw triggers
        "buy_raw": buy_raw.astype("int8"),
        "sell_raw": sell_raw.astype("int8"),
        # D. Bollinger
        "bb_upper": bb_upper.astype("float32"),
        "bb_lower": bb_lower.astype("float32"),
        "bb_pct": bb_pct,
        # E. PH/PL
        "bars_since_high_break": bars_since_high_break.astype("int32"),
        "bars_since_low_break": bars_since_low_break.astype("int32"),
        # F. Distance features
        "close_minus_holb_pct": close_minus_holb_pct,
        "close_minus_lohb_pct": close_minus_lohb_pct,
    }, index=df.index)


PRIMARY_FEATURES = [
    "buy", "sell", "signal",
    "low_bar", "high_bar", "holb", "lohb",
    "closed_above_holb", "closed_below_lohb",
    "buy_raw", "sell_raw",
    "bb_upper", "bb_lower", "bb_pct",
    "bars_since_high_break", "bars_since_low_break",
    "close_minus_holb_pct", "close_minus_lohb_pct",
]
