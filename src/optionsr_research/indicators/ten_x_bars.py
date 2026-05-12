"""10x Bars (TOS-faithful restoration + AFML enrichments).

Per `TEN_X_BARS_RESTORATION_SPEC.md` (LOCKED, Option 1 strict).

TOS source: DMI(14) + ADX>20 trend painter + volume strength dots.
The Wilder DMI/ADX in `_helpers.compute_dmi_adx` is canonical TOS (verified TX3).

Defects fixed:
- TX1: `vol_strength_gated` = vol_strength AND signal!=0 (TOS-canonical default).
- TX2: `signal_valid` = adx.notna() (distinguish warmup from explicit neutral).
- TX4: `long_entry_bar` / `short_entry_bar` (transitions, per TOS alerts).
- TX5: `current_trend_run_length` (bars since last signal flip).
- TX6: keep both gated + ungated `vol_strength` for ablation.

Exposes 12 columns (11 primary + 1 diagnostic `signal_valid`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._helpers import compute_dmi_adx, sma


DMI_LENGTH = 14
ADX_THRESHOLD = 20.0
VOL_AVG_LENGTH = 20
VOL_PCT_THRESHOLD = 50.0


def compute(
    df: pd.DataFrame,
    dmi_length: int = DMI_LENGTH,
    adx_threshold: float = ADX_THRESHOLD,
    vol_avg_length: int = VOL_AVG_LENGTH,
    vol_pct_threshold: float = VOL_PCT_THRESHOLD,
) -> pd.DataFrame:
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    has_volume = "volume" in df.columns
    volume = df["volume"].astype(float) if has_volume else pd.Series(np.nan, index=df.index)

    # --- Wilder DMI(14) + ADX
    plus_di, minus_di, adx = compute_dmi_adx(high, low, close, period=dmi_length)
    di_diff = plus_di - minus_di

    # --- Signal (TOS lines 10-12, 31)
    long_state = (plus_di > minus_di) & (adx > adx_threshold)
    short_state = (minus_di > plus_di) & (adx > adx_threshold)
    signal = pd.Series(
        np.select([long_state, short_state], [1, -1], default=0),
        index=close.index, dtype="int8",
    )
    # TX2: explicit warmup mask. TOS implicitly returns 0/false during warmup;
    # we keep that AND add a separate diagnostic flag.
    signal_valid = adx.notna().astype("int8")
    signal = signal.where(adx.notna(), 0).astype("int8")

    # --- Volume strength (TOS lines 17-20)
    if has_volume:
        a_vol = sma(volume, vol_avg_length)
        # TOS: pVol = 100 * (volume - aVol[1]) / aVol[1]
        a_vol_prev = a_vol.shift(1)
        p_vol = 100.0 * (volume - a_vol_prev) / a_vol_prev.replace(0.0, np.nan)
    else:
        p_vol = pd.Series(np.nan, index=close.index)
    p_dot = (p_vol >= vol_pct_threshold).fillna(False)

    vol_strength = p_dot.astype("int8")
    # TX1/TX6: TOS-canonical version (default showVolumeStrengthOnYellow=No)
    vol_strength_gated = (p_dot & (signal != 0)).astype("int8")

    # --- TX4: transition flags
    sig_prev = signal.shift(1)
    long_entry_bar = ((signal == 1) & (sig_prev != 1)).astype("int8")
    short_entry_bar = ((signal == -1) & (sig_prev != -1)).astype("int8")

    # --- TX5: run length since last flip
    # Block ID = cumulative count of flips. Within each block, run length = cumcount.
    flip = (signal != sig_prev).fillna(True)
    block_id = flip.cumsum()
    current_trend_run_length = signal.groupby(block_id).cumcount().astype("int32")

    return pd.DataFrame({
        "signal": signal.astype("float32"),
        "signal_valid": signal_valid.astype("float32"),
        "adx": adx.astype("float32"),
        "plus_di": plus_di.astype("float32"),
        "minus_di": minus_di.astype("float32"),
        "di_diff": di_diff.astype("float32"),
        "p_vol": p_vol.astype("float32"),
        "vol_strength": vol_strength.astype("float32"),
        "vol_strength_gated": vol_strength_gated.astype("float32"),
        "long_entry_bar": long_entry_bar.astype("float32"),
        "short_entry_bar": short_entry_bar.astype("float32"),
        "current_trend_run_length": current_trend_run_length.astype("float32"),
    }, index=df.index)


PRIMARY_FEATURES = [
    "signal", "adx", "plus_di", "minus_di", "di_diff",
    "p_vol", "vol_strength", "vol_strength_gated",
    "long_entry_bar", "short_entry_bar", "current_trend_run_length",
]
DIAGNOSTIC_FEATURES = ["signal_valid"]
