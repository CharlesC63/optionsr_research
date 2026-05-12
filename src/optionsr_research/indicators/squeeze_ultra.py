"""Squeeze Ultra (TOS-faithful restoration).

Per `SQUEEZE_ULTRA_RESTORATION_SPEC.md` (LOCKED 2026-05-11):
- Strict TOS fidelity, long-only.
- Length auto-switches 13 (intraday) / 21 (daily+).
- BB midline = EMA(close, length), KC range = EMA(TR, length).
- TTM momentum histogram via Inertia (LinReg endpoint).

Exposes 19 primary sub-parts + 2 auxiliary label states = 21 columns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._helpers import ema, sma, true_range, linreg_endpoint


# Intraday timeframes use length=13; daily and above use length=21.
INTRADAY_TFS = frozenset(
    {"1m", "2m", "3m", "4m", "5m", "10m", "15m", "20m", "30m", "39m", "60m", "78m", "195m",
     "1h", "4h"}
)


def _resolve_length(bar_freq: str) -> int:
    return 13 if bar_freq in INTRADAY_TFS else 21


def compute(df: pd.DataFrame, bar_freq: str = "day") -> pd.DataFrame:
    """Compute Squeeze Ultra features.

    Args:
      df: OHLC DataFrame with columns 'open','high','low','close' (volume optional).
      bar_freq: aggregation period of the input bars.
                Intraday strings (5m, 15m, 78m, 195m, 1h, 4h, etc.) -> length=13.
                Daily+ ("day","1D","week","month") -> length=21.

    Returns:
      DataFrame indexed identically to df, with the 21 Squeeze Ultra columns.
    """
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)

    length = _resolve_length(bar_freq)

    # --- Bollinger envelope (inlined): EMA midline, population stddev, ±2σ
    bb_mid = ema(close, length)
    bb_std = close.rolling(window=length, min_periods=length).std(ddof=0)
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std

    # --- Keltner envelope (inlined): SMA midline, EMA(TR) range, factors 1.0/1.5/2.0
    kc_mid = sma(close, length)
    tr = true_range(high, low, close)
    tr_smoothed = ema(tr, length)
    kc_upper_high = kc_mid + 1.0 * tr_smoothed
    kc_upper_mid = kc_mid + 1.5 * tr_smoothed
    kc_upper_low = kc_mid + 2.0 * tr_smoothed
    kc_lower_mid = kc_mid - 1.5 * tr_smoothed

    # --- Squeeze tier
    delta_high = bb_upper - kc_upper_high
    delta_mid = bb_upper - kc_upper_mid
    delta_low = bb_upper - kc_upper_low
    squeeze_type_arr = np.select(
        [delta_high <= 0, delta_mid <= 0, delta_low <= 0],
        [3, 2, 1],
        default=0,
    )
    squeeze_type = pd.Series(squeeze_type_arr, index=close.index, dtype="int8")
    # Mask warmup bars where any band is NaN.
    warmup_mask = bb_upper.isna() | kc_upper_high.isna()
    squeeze_type = squeeze_type.where(~warmup_mask, 0).astype("int8")

    # --- A. Band normalizations
    sma_close = sma(close, length)
    bb_width_norm = ((bb_upper - bb_lower) / sma_close).astype("float32")
    kc_width_norm = ((kc_upper_mid - kc_lower_mid) / sma_close).astype("float32")
    bb_kc_ratio = ((bb_upper - bb_lower) / (kc_upper_mid - kc_lower_mid).replace(0.0, np.nan)).astype("float32")
    length_used = pd.Series(length, index=close.index, dtype="int8")

    # --- B. EMA stack (8/13/21), long-only
    ema8 = ema(close, 8)
    ema13 = ema(close, 13)
    ema21 = ema(close, 21)
    stack_long = ((ema8 > ema13) & (ema13 > ema21)).fillna(False).astype("int8")
    sloping_up = ((ema13 > ema13.shift(1)) & (ema21 > ema21.shift(1))).fillna(False).astype("int8")
    ema_stack_dist_8_21 = ((ema8 - ema21) / close.replace(0.0, np.nan)).astype("float32")

    # --- C. Ideal squeeze trigger (long-only per TOS)
    ideal_squeeze = ((stack_long == 1) & (sloping_up == 1) & (squeeze_type == 2)).astype("int8")
    signal = ideal_squeeze  # backward-compat alias

    # --- D. TTM histogram (Inertia of deviation)
    hh = high.rolling(length, min_periods=length).max()
    ll = low.rolling(length, min_periods=length).min()
    midpoint_donchian = (hh + ll) / 2.0
    midpoint_ema = ema(close, length)
    midpoint_avg = (midpoint_donchian + midpoint_ema) / 2.0
    delta = close - midpoint_avg
    momentum = linreg_endpoint(delta, length).astype("float32")

    momentum_increasing = (momentum > momentum.shift(1)).fillna(False).astype("int8")
    momentum_positive = (momentum >= 0).fillna(False).astype("int8")
    prev_m = momentum.shift(1)
    momentum_color_arr = np.where(
        (momentum > 0) & (momentum > prev_m), 3,
        np.where(
            momentum > 0, 2,
            np.where(
                (momentum < 0) & (momentum < prev_m), 1,
                0,
            ),
        ),
    )
    momentum_color = pd.Series(momentum_color_arr, index=close.index, dtype="int8")

    # --- E. State transitions
    prev_sq = squeeze_type.shift(1).fillna(0).astype("int8")
    entered_high_squeeze = ((squeeze_type == 3) & (prev_sq != 3)).astype("int8")
    entered_mid_squeeze = ((squeeze_type == 2) & (prev_sq != 2)).astype("int8")
    entered_low_squeeze = ((squeeze_type == 1) & (prev_sq != 1)).astype("int8")
    exited_high_squeeze = ((squeeze_type != 3) & (prev_sq == 3)).astype("int8")
    exited_mid_squeeze = ((squeeze_type != 2) & (prev_sq == 2)).astype("int8")
    exited_low_squeeze = ((squeeze_type == 0) & (prev_sq == 1)).astype("int8")

    # --- F. Label states
    is_squeezing = ((squeeze_type != 0) & (ideal_squeeze == 0)).astype("int8")
    is_squeeze_over = (squeeze_type == 0).astype("int8")

    return pd.DataFrame({
        "squeeze_type": squeeze_type,
        "bb_width_norm": bb_width_norm,
        "kc_width_norm": kc_width_norm,
        "bb_kc_ratio": bb_kc_ratio,
        "length_used": length_used,
        "stack_long": stack_long,
        "sloping_up": sloping_up,
        "ema_stack_dist_8_21": ema_stack_dist_8_21,
        "ideal_squeeze": ideal_squeeze,
        "signal": signal,
        "momentum": momentum,
        "momentum_increasing": momentum_increasing,
        "momentum_positive": momentum_positive,
        "momentum_color": momentum_color,
        "entered_high_squeeze": entered_high_squeeze,
        "entered_mid_squeeze": entered_mid_squeeze,
        "entered_low_squeeze": entered_low_squeeze,
        "exited_high_squeeze": exited_high_squeeze,
        "exited_mid_squeeze": exited_mid_squeeze,
        "exited_low_squeeze": exited_low_squeeze,
        "is_squeezing": is_squeezing,
        "is_squeeze_over": is_squeeze_over,
    }, index=df.index)


# Primary feature columns per spec (19 distinct), excluding 2 auxiliary label states.
PRIMARY_FEATURES = [
    "squeeze_type", "bb_width_norm", "kc_width_norm", "bb_kc_ratio", "length_used",
    "stack_long", "sloping_up", "ema_stack_dist_8_21",
    "ideal_squeeze",
    "momentum", "momentum_increasing", "momentum_positive", "momentum_color",
    "entered_high_squeeze", "entered_mid_squeeze", "entered_low_squeeze",
    "exited_high_squeeze", "exited_mid_squeeze", "exited_low_squeeze",
]
AUXILIARY_FEATURES = ["is_squeezing", "is_squeeze_over", "signal"]
