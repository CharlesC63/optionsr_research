"""Quant Pivots — TOS-faithful restoration.

Per `QUANT_PIVOTS_RESTORATION_SPEC.md` (LOCKED).

Volatility-adjusted statistical channel anchored at the higher-timeframe period
open. Both anchor and band widths are flat from period open to period close.

Defects fixed (11 total):
- Q1/Q2/Q3: All aggregations use higher-period OHLC (resampled), not chart bars.
- Q4: `down_sd` multiplied by `h2_l2_sd` (TOS is symmetric).
- Q5: `calculation_period` branches by analysis_period (≥QUARTER → quarter avg).
- Q6: 8 rolling hit-rate features (DEVIATION: rolling not cumulative).
- Q7: Tail-breach transition flags.
- Q8: 5 next-period projection levels.
- Q9/Q10: Expose `period_count` and `insufficient_data` diagnostics.
- Q11: `analysis_period` defaults: daily+ → MONTH, sub-195min → WEEK.

Exposes 38 sub-parts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional

from ._helpers import resample_higher_period


DEFAULT_AVERAGING_PERIOD = 30
DEFAULT_YEAR_QUARTER_AVG_PERIOD = 10
DEFAULT_H2_L2_SD = 1.0
ROLLING_BREACH_WINDOW = 10

# TOS analysis periods that trigger year_quarter_averaging_period
_QUARTER_PLUS_PERIODS = {"QUARTER", "Q", "YEAR", "Y", "1Y"}


def _default_analysis_period(df: pd.DataFrame) -> str:
    """Auto-resolve per Charles Q11: daily+ bars → MONTH, sub-195min bars → WEEK."""
    if not isinstance(df.index, pd.DatetimeIndex) or len(df) < 2:
        return "MONTH"
    deltas = df.index.to_series().diff().dropna()
    if len(deltas) == 0:
        return "MONTH"
    median_delta = deltas.median()
    median_minutes = median_delta.total_seconds() / 60.0
    return "MONTH" if median_minutes >= 195 else "WEEK"


def compute(
    df: pd.DataFrame,
    analysis_period: Optional[str] = None,
    averaging_period: int = DEFAULT_AVERAGING_PERIOD,
    year_quarter_averaging_period: int = DEFAULT_YEAR_QUARTER_AVG_PERIOD,
    h2_l2_sd: float = DEFAULT_H2_L2_SD,
) -> pd.DataFrame:
    if analysis_period is None:
        analysis_period = _default_analysis_period(df)

    calculation_period = (
        year_quarter_averaging_period
        if analysis_period in _QUARTER_PLUS_PERIODS
        else averaging_period
    )

    # Require open column; if missing, fallback to close shifted
    required = {"open", "high", "low", "close"}
    if not required.issubset(df.columns):
        raise ValueError(f"Quant Pivots requires {required}; got {set(df.columns)}")

    high_grain = df["high"].astype(float)
    low_grain = df["low"].astype(float)
    close_grain = df["close"].astype(float)

    # --- Resample to higher period (Q1/Q2/Q3)
    res_df, period_index = resample_higher_period(df, analysis_period)
    # res_df: one row per completed period, indexed by period-end timestamp
    p_open = res_df["open"]
    p_high = res_df["high"]
    p_low = res_df["low"]
    p_close = res_df["close"]

    # --- Period stats from PRIOR period (leak-free, Q3)
    p_open_prev = p_open.shift(1)
    p_high_prev = p_high.shift(1)
    p_low_prev = p_low.shift(1)
    p_close_prev = p_close.shift(1)

    up_pct_per = 100.0 * (p_high_prev - p_open_prev) / p_close_prev.replace(0.0, np.nan)
    down_pct_per = 100.0 * (p_open_prev - p_low_prev).abs() / p_close_prev.replace(0.0, np.nan)

    # SMA + StDev over calculation_period of *completed periods*
    ave_up_per = up_pct_per.rolling(calculation_period, min_periods=calculation_period).mean()
    up_sd_per = (
        up_pct_per.rolling(calculation_period, min_periods=calculation_period).std(ddof=1)
        * h2_l2_sd
    )
    ave_down_per = down_pct_per.rolling(calculation_period, min_periods=calculation_period).mean()
    down_sd_per = (
        down_pct_per.rolling(calculation_period, min_periods=calculation_period).std(ddof=1)
        * h2_l2_sd  # Q4 fix
    )

    # --- Channel levels (per-period)
    h1_per = p_open * (1.0 + ave_up_per / 100.0)
    h2_per = p_open * (1.0 + (ave_up_per + up_sd_per) / 100.0)
    l1_per = p_open * (1.0 - ave_down_per / 100.0)
    l2_per = p_open * (1.0 - (ave_down_per + down_sd_per) / 100.0)

    # --- Rolling hit rates (Q6) over completed periods
    # Use SAME calculation_period window. These reference the prior period's
    # close/high/low compared against the prior period's channel anchor.
    # Hit-rate of: "prior period's actual values pierced its own channel."
    h1_per_prev = h1_per.shift(1)
    h2_per_prev = h2_per.shift(1)
    l1_per_prev = l1_per.shift(1)
    l2_per_prev = l2_per.shift(1)

    def _rolling_frac(b):
        return b.rolling(calculation_period, min_periods=calculation_period).mean()

    roll_close_above_h1_per = _rolling_frac((p_close_prev > h1_per_prev).astype(float))
    roll_close_above_h2_per = _rolling_frac((p_close_prev > h2_per_prev).astype(float))
    roll_close_below_l1_per = _rolling_frac((p_close_prev < l1_per_prev).astype(float))
    roll_close_below_l2_per = _rolling_frac((p_close_prev < l2_per_prev).astype(float))
    roll_touch_above_h1_per = _rolling_frac((p_high_prev > h1_per_prev).astype(float))
    roll_touch_above_h2_per = _rolling_frac((p_high_prev > h2_per_prev).astype(float))
    roll_touch_below_l1_per = _rolling_frac((p_low_prev < l1_per_prev).astype(float))
    roll_touch_below_l2_per = _rolling_frac((p_low_prev < l2_per_prev).astype(float))

    # --- Projection: NEXT period's anchor from THIS period's close
    proj_open_per = p_close  # forecast next-period open ≈ this period close
    # Forward-fill stats through NaN (last valid values used)
    ave_up_ext = ave_up_per.ffill()
    up_sd_ext = up_sd_per.ffill()
    ave_down_ext = ave_down_per.ffill()
    down_sd_ext = down_sd_per.ffill()
    proj_h1_per = proj_open_per * (1.0 + ave_up_ext / 100.0)
    proj_h2_per = proj_open_per * (1.0 + (ave_up_ext + up_sd_ext) / 100.0)
    proj_l1_per = proj_open_per * (1.0 - ave_down_ext / 100.0)
    proj_l2_per = proj_open_per * (1.0 - (ave_down_ext + down_sd_ext) / 100.0)

    # --- Period count
    period_count_per = pd.Series(
        np.arange(1, len(res_df) + 1, dtype=np.int32), index=res_df.index, name="period_count"
    )

    # --- Broadcast to bar grain via period_index mapping
    # Build a mapping period_id → period-row index in res_df (1-indexed; res_df is ordered).
    res_df_reset = res_df.reset_index(drop=True)
    res_df_reset.index = np.arange(1, len(res_df_reset) + 1)  # match 1-indexed period_id

    def _broadcast(series_per):
        """Map period-grain series to bar grain via period_index."""
        # series_per has index = period-end timestamps; align to 1-indexed via positional
        aligned = pd.Series(series_per.values, index=np.arange(1, len(series_per) + 1, dtype=int))
        # period_index is Int64 with possible NaN; map values
        out = period_index.map(aligned)
        return out.astype("float64")

    period_open_bar = _broadcast(p_open)
    up_pct_bar = _broadcast(up_pct_per)
    down_pct_bar = _broadcast(down_pct_per)
    ave_up_bar = _broadcast(ave_up_per)
    up_sd_bar = _broadcast(up_sd_per)
    ave_down_bar = _broadcast(ave_down_per)
    down_sd_bar = _broadcast(down_sd_per)

    h1_bar = _broadcast(h1_per)
    h2_bar = _broadcast(h2_per)
    l1_bar = _broadcast(l1_per)
    l2_bar = _broadcast(l2_per)

    roll_close_above_h1_bar = _broadcast(roll_close_above_h1_per)
    roll_close_above_h2_bar = _broadcast(roll_close_above_h2_per)
    roll_close_below_l1_bar = _broadcast(roll_close_below_l1_per)
    roll_close_below_l2_bar = _broadcast(roll_close_below_l2_per)
    roll_touch_above_h1_bar = _broadcast(roll_touch_above_h1_per)
    roll_touch_above_h2_bar = _broadcast(roll_touch_above_h2_per)
    roll_touch_below_l1_bar = _broadcast(roll_touch_below_l1_per)
    roll_touch_below_l2_bar = _broadcast(roll_touch_below_l2_per)

    proj_open_bar = _broadcast(proj_open_per)
    proj_h1_bar = _broadcast(proj_h1_per)
    proj_h2_bar = _broadcast(proj_h2_per)
    proj_l1_bar = _broadcast(proj_l1_per)
    proj_l2_bar = _broadcast(proj_l2_per)

    period_count_bar = _broadcast(period_count_per.astype("float64")).astype("Int64")

    # --- Distance features
    dist_h1_pct = ((close_grain - h1_bar) / close_grain.replace(0.0, np.nan)).astype("float32")
    dist_h2_pct = ((close_grain - h2_bar) / close_grain.replace(0.0, np.nan)).astype("float32")
    dist_l1_pct = ((close_grain - l1_bar) / close_grain.replace(0.0, np.nan)).astype("float32")
    dist_l2_pct = ((close_grain - l2_bar) / close_grain.replace(0.0, np.nan)).astype("float32")

    # --- Boolean state + transitions
    above_h1 = (close_grain > h1_bar).fillna(False)
    above_h2 = (close_grain > h2_bar).fillna(False)
    below_l1 = (close_grain < l1_bar).fillna(False)
    below_l2 = (close_grain < l2_bar).fillna(False)

    just_crossed_above_h2 = (
        (close_grain > h2_bar) & (close_grain.shift(1) <= h2_bar.shift(1))
    ).fillna(False)
    just_crossed_below_l2 = (
        (close_grain < l2_bar) & (close_grain.shift(1) >= l2_bar.shift(1))
    ).fillna(False)

    # Insufficient data flag
    insufficient_data = period_count_bar.fillna(0).astype(int) < calculation_period

    # analysis_period as a string column (constant)
    ap_col = pd.Series(analysis_period, index=df.index, dtype="object")

    return pd.DataFrame({
        # Bar carry-overs
        "period_open": period_open_bar.astype("float32"),
        "period_count": period_count_bar.astype("Int64"),
        "analysis_period": ap_col,
        # Period stats
        "up_pct": up_pct_bar.astype("float32"),
        "down_pct": down_pct_bar.astype("float32"),
        "ave_up": ave_up_bar.astype("float32"),
        "up_sd": up_sd_bar.astype("float32"),
        "ave_down": ave_down_bar.astype("float32"),
        "down_sd": down_sd_bar.astype("float32"),
        # Channel levels
        "h1": h1_bar.astype("float32"),
        "h2": h2_bar.astype("float32"),
        "l1": l1_bar.astype("float32"),
        "l2": l2_bar.astype("float32"),
        # Distances
        "dist_h1_pct": dist_h1_pct,
        "dist_h2_pct": dist_h2_pct,
        "dist_l1_pct": dist_l1_pct,
        "dist_l2_pct": dist_l2_pct,
        # Boolean state
        "above_h1": above_h1.astype("int8"),
        "above_h2": above_h2.astype("int8"),
        "below_l1": below_l1.astype("int8"),
        "below_l2": below_l2.astype("int8"),
        "just_crossed_above_h2": just_crossed_above_h2.astype("int8"),
        "just_crossed_below_l2": just_crossed_below_l2.astype("int8"),
        # Rolling hit rates
        "roll_close_above_h1": roll_close_above_h1_bar.astype("float32"),
        "roll_close_above_h2": roll_close_above_h2_bar.astype("float32"),
        "roll_close_below_l1": roll_close_below_l1_bar.astype("float32"),
        "roll_close_below_l2": roll_close_below_l2_bar.astype("float32"),
        "roll_touch_above_h1": roll_touch_above_h1_bar.astype("float32"),
        "roll_touch_above_h2": roll_touch_above_h2_bar.astype("float32"),
        "roll_touch_below_l1": roll_touch_below_l1_bar.astype("float32"),
        "roll_touch_below_l2": roll_touch_below_l2_bar.astype("float32"),
        # Projections
        "proj_open": proj_open_bar.astype("float32"),
        "proj_h1": proj_h1_bar.astype("float32"),
        "proj_h2": proj_h2_bar.astype("float32"),
        "proj_l1": proj_l1_bar.astype("float32"),
        "proj_l2": proj_l2_bar.astype("float32"),
        # Diagnostic
        "insufficient_data": insufficient_data.astype("int8"),
    }, index=df.index)


PRIMARY_FEATURES = [
    "period_open", "period_count", "analysis_period",
    "up_pct", "down_pct", "ave_up", "up_sd", "ave_down", "down_sd",
    "h1", "h2", "l1", "l2",
    "dist_h1_pct", "dist_h2_pct", "dist_l1_pct", "dist_l2_pct",
    "above_h1", "above_h2", "below_l1", "below_l2",
    "just_crossed_above_h2", "just_crossed_below_l2",
    "roll_close_above_h1", "roll_close_above_h2",
    "roll_close_below_l1", "roll_close_below_l2",
    "roll_touch_above_h1", "roll_touch_above_h2",
    "roll_touch_below_l1", "roll_touch_below_l2",
    "proj_open", "proj_h1", "proj_h2", "proj_l1", "proj_l2",
    "insufficient_data",
]
# 38 features total per spec
