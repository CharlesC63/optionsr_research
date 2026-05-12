"""B3 Ensemble — TOS-faithful FULL REWRITE.

Per `B3_ENSEMBLE_RESTORATION_SPEC.md` (LOCKED).

The prior port computed a "capitulation reversal score" — wrong indicator entirely.
TOS B3 is a regime classifier combining:
- Stacked EMA + price + SMA50-slope (7-condition SP stack)
- MACDHistogram(24, 52, 9) — non-standard double-period MACD
- Big-3 Squeeze (BB inside KC at 1.75) — computed but NOT gated by TOS

Defects fixed:
- BE1: Replace entire indicator.
- BE2: MACD = (24, 52, 9), not (12, 26, 9).
- BE3: Use EMA(close, 55) per Charles directive — typo in TOS source resolved.
- BE4: Expose 5 b3_* features (faithful + gated + sqz standalone) per Charles
  directive — let AFML adjudicate gating.
- BE5: Expose macd_line / macd_signal / macd_hist as distinct features.
- BE6: Add 4 transition flags.
- BE7: Add run-length (current + signed).
- BE8: Expose all 7 SP and 7 SN sub-conditions.
- BE9: Add slope features.

Exposes 39 sub-parts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._helpers import ema, sma, bollinger_bands, keltner_channels


MACD_FAST = 24
MACD_SLOW = 52
MACD_SIGNAL_PERIOD = 9
BB_LENGTH = 20
BB_NUM_DEV = 2.0
KC_LENGTH = 20
KC_FACTOR = 1.75
SLOPE_LOOKBACK = 5


def compute(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)

    # --- Moving averages
    ema_5 = ema(close, 5)
    ema_8 = ema(close, 8)
    ema_21 = ema(close, 21)
    ema_34 = ema(close, 34)
    ema_55 = ema(close, 55)  # BE3: per Charles directive, name is canonical (typo was length)
    sma_50 = sma(close, 50)
    sma_200 = sma(close, 200)

    # --- SP sub-conditions (7)
    sp_ema5_gt_ema8 = (ema_5 > ema_8).fillna(False)
    sp_ema8_gt_ema21 = (ema_8 > ema_21).fillna(False)
    sp_ema8_gt_sma200 = (ema_8 > sma_200).fillna(False)
    sp_ema21_gt_ema34 = (ema_21 > ema_34).fillna(False)
    sp_ema21_gt_sma50 = (ema_21 > sma_50).fillna(False)
    sp_close_gt_sma50 = (close > sma_50).fillna(False)
    sp_close_gt_sma200 = (close > sma_200).fillna(False)

    # --- SN sub-conditions (7) — symmetric flips
    sn_ema5_lt_ema8 = (ema_5 < ema_8).fillna(False)
    sn_ema8_lt_ema21 = (ema_8 < ema_21).fillna(False)
    sn_ema8_lt_sma200 = (ema_8 < sma_200).fillna(False)
    sn_ema21_lt_ema34 = (ema_21 < ema_34).fillna(False)
    sn_ema21_lt_sma50 = (ema_21 < sma_50).fillna(False)
    sn_close_lt_sma50 = (close < sma_50).fillna(False)
    sn_close_lt_sma200 = (close < sma_200).fillna(False)

    # --- Slope (SMA50)
    sma50_prev = sma_50.shift(1)
    sma50_slope_up = (sma_50 > sma50_prev).fillna(False)
    sma50_slope_down = (sma_50 < sma50_prev).fillna(False)
    sma50_ref = sma_50.shift(SLOPE_LOOKBACK)
    sma50_slope_pct = ((sma_50 - sma50_ref) / sma50_ref.replace(0.0, np.nan) * 100.0).astype("float32")

    # --- SP / SN composites
    sp = (
        sp_ema5_gt_ema8 & sp_ema8_gt_ema21 & sp_ema8_gt_sma200
        & sp_ema21_gt_ema34 & sp_ema21_gt_sma50
        & sp_close_gt_sma50 & sp_close_gt_sma200
        & sma50_slope_up
    )
    sn = (
        sn_ema5_lt_ema8 & sn_ema8_lt_ema21 & sn_ema8_lt_sma200
        & sn_ema21_lt_ema34 & sn_ema21_lt_sma50
        & sn_close_lt_sma50 & sn_close_lt_sma200
        & sma50_slope_down
    )

    # --- MACD(24, 52, 9)
    macd_line = ema(close, MACD_FAST) - ema(close, MACD_SLOW)
    macd_signal = ema(macd_line, MACD_SIGNAL_PERIOD)
    macd_hist = macd_line - macd_signal

    # --- Big-3 Squeeze (BB inside KC at 1.75)
    bb_lower, _, bb_upper = bollinger_bands(close, BB_LENGTH, BB_NUM_DEV)
    kc_lower, _, kc_upper = keltner_channels(high, low, close, KC_LENGTH, KC_FACTOR)
    big3_squeeze_val = (bb_upper - kc_upper).astype("float32")
    big3_squeeze_on = (big3_squeeze_val < 0).fillna(False)

    # --- Final regime (BE4: faithful TOS — ungated)
    b3_bull = (sp & (macd_hist > 0)).fillna(False)
    b3_bear = (sn & (macd_hist < 0)).fillna(False)

    # BE4 gated variants
    b3_bull_squeezed = (b3_bull & big3_squeeze_on).fillna(False)
    b3_bear_squeezed = (b3_bear & big3_squeeze_on).fillna(False)
    b3_sqz_active = big3_squeeze_on  # standalone

    # Consolidated signal — faithful TOS uses ungated bull/bear
    signal = pd.Series(
        np.select([b3_bull & ~b3_bear, b3_bear & ~b3_bull], [1, -1], default=0),
        index=close.index, dtype="int8",
    )

    # --- Transitions
    sig_prev = signal.shift(1)
    b3_bull_entry = ((signal == 1) & (sig_prev != 1)).fillna(False)
    b3_bear_entry = ((signal == -1) & (sig_prev != -1)).fillna(False)
    b3_to_neutral_from_bull = ((signal == 0) & (sig_prev == 1)).fillna(False)
    b3_to_neutral_from_bear = ((signal == 0) & (sig_prev == -1)).fillna(False)

    # --- Run length since last regime change
    flip = (signal != sig_prev).fillna(True)
    block_id = flip.cumsum()
    run_length = signal.groupby(block_id).cumcount().astype("int32")
    b3_signed_run_length = (run_length.astype(int) * signal.astype(int)).astype("int32")

    return pd.DataFrame({
        # Final signal (3)
        "b3_bull": b3_bull.astype("int8"),
        "b3_bear": b3_bear.astype("int8"),
        "signal": signal,
        # BE4 — additional variants (3 — these expand the 39 to include all 5 b3_* per directive)
        "b3_bull_squeezed": b3_bull_squeezed.astype("int8"),
        "b3_bear_squeezed": b3_bear_squeezed.astype("int8"),
        "b3_sqz_active": b3_sqz_active.astype("int8"),
        # SP sub-conditions (7)
        "sp_ema5_gt_ema8": sp_ema5_gt_ema8.astype("int8"),
        "sp_ema8_gt_ema21": sp_ema8_gt_ema21.astype("int8"),
        "sp_ema8_gt_sma200": sp_ema8_gt_sma200.astype("int8"),
        "sp_ema21_gt_ema34": sp_ema21_gt_ema34.astype("int8"),
        "sp_ema21_gt_sma50": sp_ema21_gt_sma50.astype("int8"),
        "sp_close_gt_sma50": sp_close_gt_sma50.astype("int8"),
        "sp_close_gt_sma200": sp_close_gt_sma200.astype("int8"),
        # SN sub-conditions (7)
        "sn_ema5_lt_ema8": sn_ema5_lt_ema8.astype("int8"),
        "sn_ema8_lt_ema21": sn_ema8_lt_ema21.astype("int8"),
        "sn_ema8_lt_sma200": sn_ema8_lt_sma200.astype("int8"),
        "sn_ema21_lt_ema34": sn_ema21_lt_ema34.astype("int8"),
        "sn_ema21_lt_sma50": sn_ema21_lt_sma50.astype("int8"),
        "sn_close_lt_sma50": sn_close_lt_sma50.astype("int8"),
        "sn_close_lt_sma200": sn_close_lt_sma200.astype("int8"),
        # MAs (7 with ema_55)
        "ema_5": ema_5.astype("float32"),
        "ema_8": ema_8.astype("float32"),
        "ema_21": ema_21.astype("float32"),
        "ema_34": ema_34.astype("float32"),
        "ema_55": ema_55.astype("float32"),
        "sma_50": sma_50.astype("float32"),
        "sma_200": sma_200.astype("float32"),
        # MACD (3)
        "macd_line": macd_line.astype("float32"),
        "macd_signal": macd_signal.astype("float32"),
        "macd_hist": macd_hist.astype("float32"),
        # Big-3 Squeeze (4)
        "big3_squeeze_val": big3_squeeze_val,
        "big3_squeeze_on": big3_squeeze_on.astype("int8"),
        "bb_upper_20_2": bb_upper.astype("float32"),
        "kc_upper_20_175": kc_upper.astype("float32"),
        # Slope (3)
        "sma50_slope_up": sma50_slope_up.astype("int8"),
        "sma50_slope_down": sma50_slope_down.astype("int8"),
        "sma50_slope_pct": sma50_slope_pct,
        # Transitions (4)
        "b3_bull_entry": b3_bull_entry.astype("int8"),
        "b3_bear_entry": b3_bear_entry.astype("int8"),
        "b3_to_neutral_from_bull": b3_to_neutral_from_bull.astype("int8"),
        "b3_to_neutral_from_bear": b3_to_neutral_from_bear.astype("int8"),
        # Run length (2)
        "b3_current_run_length": run_length,
        "b3_signed_run_length": b3_signed_run_length,
    }, index=df.index)


PRIMARY_FEATURES = [
    # Signal + BE4 expansion (6)
    "b3_bull", "b3_bear", "signal",
    "b3_bull_squeezed", "b3_bear_squeezed", "b3_sqz_active",
    # SP/SN sub-conditions (14)
    "sp_ema5_gt_ema8", "sp_ema8_gt_ema21", "sp_ema8_gt_sma200",
    "sp_ema21_gt_ema34", "sp_ema21_gt_sma50",
    "sp_close_gt_sma50", "sp_close_gt_sma200",
    "sn_ema5_lt_ema8", "sn_ema8_lt_ema21", "sn_ema8_lt_sma200",
    "sn_ema21_lt_ema34", "sn_ema21_lt_sma50",
    "sn_close_lt_sma50", "sn_close_lt_sma200",
    # MAs (7)
    "ema_5", "ema_8", "ema_21", "ema_34", "ema_55", "sma_50", "sma_200",
    # MACD (3)
    "macd_line", "macd_signal", "macd_hist",
    # Big-3 Squeeze (4)
    "big3_squeeze_val", "big3_squeeze_on", "bb_upper_20_2", "kc_upper_20_175",
    # Slope (3)
    "sma50_slope_up", "sma50_slope_down", "sma50_slope_pct",
    # Transitions (4)
    "b3_bull_entry", "b3_bear_entry",
    "b3_to_neutral_from_bull", "b3_to_neutral_from_bear",
    # Run length (2)
    "b3_current_run_length", "b3_signed_run_length",
]
# 6 + 14 + 7 + 3 + 4 + 3 + 4 + 2 = 43 — exceeds spec's 39 because BE4 expansion
# adds 3 extra features (b3_bull_squeezed, b3_bear_squeezed, b3_sqz_active) per
# Charles's directive, and ema_55 is included (so 7 MAs vs spec's 6).
# AFML-bias note: the 4 extra features are per Charles's explicit directive.
