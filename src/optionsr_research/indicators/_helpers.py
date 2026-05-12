"""Shared math helpers — pure pandas/numpy, vectorized.

TOS-faithful primitives used across all 11 restored indicators.
Two NET-NEW primitives added for Phase 1 restoration:
  - resample_higher_period: used by Quant Pivots, Trend Rotation, Squeeze Rotation Multi-TF
  - bars_since_band_touch: used by Momentum Continuation and Reversal Signals
"""
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Moving averages
# ---------------------------------------------------------------------------

def ema(s: pd.Series, span: int) -> pd.Series:
    """TOS ExpAverage: alpha = 2/(N+1), seeded by recursive ewm."""
    return s.ewm(span=span, adjust=False, min_periods=span).mean()


def sma(s: pd.Series, length: int) -> pd.Series:
    """TOS Average / SimpleMovingAvg."""
    return s.rolling(window=length, min_periods=length).mean()


def tema(s: pd.Series, length: int) -> pd.Series:
    """TOS TEMA = 3*ema1 - 3*ema2 + ema3 with same length for all stages."""
    e1 = ema(s, length)
    e2 = ema(e1, length)
    e3 = ema(e2, length)
    return 3.0 * e1 - 3.0 * e2 + e3


# ---------------------------------------------------------------------------
# Volatility primitives
# ---------------------------------------------------------------------------

def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """TOS TrueRange(high, close, low) = max(H-L, |H-Cprev|, |L-Cprev|)."""
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def wilder_smooth(s: pd.Series, period: int) -> pd.Series:
    """Wilder's smoothing: alpha = 1/N (used by ADX/ATR Wilders)."""
    return s.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """ATR(high, close, low, length) with Wilder smoothing (TOS default)."""
    tr = true_range(high, low, close)
    return wilder_smooth(tr, period)


# ---------------------------------------------------------------------------
# DMI / ADX
# ---------------------------------------------------------------------------

def directional_movement(
    high: pd.Series, low: pd.Series
) -> tuple[pd.Series, pd.Series]:
    """Wilder DMI raw +DM/-DM (no smoothing applied)."""
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    return (
        pd.Series(plus_dm, index=high.index, name="plus_dm"),
        pd.Series(minus_dm, index=high.index, name="minus_dm"),
    )


def compute_dmi_adx(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Returns (plus_di, minus_di, adx) using Wilder smoothing per TOS DMI."""
    tr = true_range(high, low, close)
    plus_dm, minus_dm = directional_movement(high, low)
    atr_s = wilder_smooth(tr, period)
    plus_dm_s = wilder_smooth(plus_dm, period)
    minus_dm_s = wilder_smooth(minus_dm, period)
    plus_di = 100.0 * (plus_dm_s / atr_s.replace(0.0, np.nan))
    minus_di = 100.0 * (minus_dm_s / atr_s.replace(0.0, np.nan))
    di_sum = plus_di + minus_di
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum.replace(0.0, np.nan)
    adx = wilder_smooth(dx, period)
    return plus_di, minus_di, adx


# ---------------------------------------------------------------------------
# Stochastic (TOS canonical StochasticFull)
# ---------------------------------------------------------------------------

def stochastic_full(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    k_period: int,
    d_period: int,
    slowing: int,
    average_type: Literal["ema", "sma"] = "ema",
) -> tuple[pd.Series, pd.Series]:
    """TOS StochasticFull returning (FullK, FullD).

    FullK = MovingAverage(averageType, FastK, slowing_period)
    FullD = MovingAverage(averageType, FullK, d_period)

    TOS docs default averageType=SIMPLE, but most users (RAF/Hi-Lo) pass EXPONENTIAL.
    """
    lowest_low = low.rolling(window=k_period, min_periods=k_period).min()
    highest_high = high.rolling(window=k_period, min_periods=k_period).max()
    span = highest_high - lowest_low
    fast_k = 100.0 * (close - lowest_low) / span.replace(0.0, np.nan)
    smoother = ema if average_type == "ema" else sma
    full_k = smoother(fast_k, slowing)
    full_d = smoother(full_k, d_period)
    return full_k, full_d


# ---------------------------------------------------------------------------
# Bollinger & Keltner
# ---------------------------------------------------------------------------

def bollinger_bands(
    price: pd.Series,
    length: int,
    num_dev_up: float = 2.0,
    num_dev_dn: float = -2.0,
    average_type: Literal["sma", "ema"] = "sma",
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """TOS BollingerBands: returns (mid, upper, lower).

    StDev uses population denominator (N), matching TOS `stdev()` per 00_stdev.ts.
    Default averageType = SMA per 00_bollingerbands.ts.
    """
    sdev = price.rolling(window=length, min_periods=length).std(ddof=0)
    mid = (ema if average_type == "ema" else sma)(price, length)
    upper = mid + num_dev_up * sdev
    lower = mid + num_dev_dn * sdev
    return mid, upper, lower


def keltner_channels(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    length: int,
    factor: float = 1.5,
    average_type: Literal["sma", "ema"] = "sma",
    tr_average_type: Literal["sma", "ema"] = "sma",
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """TOS KeltnerChannels: returns (avg, upper, lower).

    Per 00_keltnerchannels.ts: both averageType and trueRangeAverageType default SIMPLE.
    Squeeze Ultra overrides to EMA(TR) inline.
    """
    tr = true_range(high, low, close)
    tr_smoother = ema if tr_average_type == "ema" else sma
    shift = factor * tr_smoother(tr, length)
    smoother = ema if average_type == "ema" else sma
    avg = smoother(close, length)
    upper = avg + shift
    lower = avg - shift
    return avg, upper, lower


# ---------------------------------------------------------------------------
# Linear regression endpoint (TOS Inertia)
# ---------------------------------------------------------------------------

def linreg_endpoint(s: pd.Series, length: int) -> pd.Series:
    """TOS Inertia(x, n) = linear regression endpoint = intercept + slope*(n-1).

    Rolling least-squares fit over the last `length` observations,
    evaluated at the most recent index.
    """
    n = length
    idx = np.arange(n, dtype=np.float64)
    idx_mean = idx.mean()
    idx_centered = idx - idx_mean
    denom = (idx_centered * idx_centered).sum()

    def _fit(x: np.ndarray) -> float:
        # x has length n. slope = sum((i - imean)*(x - xmean)) / sum((i - imean)^2)
        x_mean = x.mean()
        slope = (idx_centered * (x - x_mean)).sum() / denom
        intercept = x_mean - slope * idx_mean
        return intercept + slope * (n - 1)

    return s.rolling(window=n, min_periods=n).apply(_fit, raw=True)


# ---------------------------------------------------------------------------
# NET NEW: bars_since_band_touch
# ---------------------------------------------------------------------------

def bars_since_band_touch(touched: pd.Series) -> pd.Series:
    """TOS pattern: `def PH = if cond then 1 else PH[1] + 1`.

    Counter resets to 1 on `touched==True`, increments by 1 each subsequent bar.
    Bars before the first touch yield 0 (warmup).

    Used by Momentum Continuation (MC1) and Reversal Signals (RS4).
    """
    touched = touched.fillna(False).astype(bool)
    # Group ID increments on each touched bar. Group 0 = before any touch.
    group = touched.cumsum()
    # Within each group, position 0 is the touched bar itself.
    pos = touched.groupby(group).cumcount()
    # TOS counts touched bar as "1", so add 1; pre-first-touch (group==0) stays 0.
    out = (pos + 1).where(group > 0, 0).astype(np.int32)
    return out


# ---------------------------------------------------------------------------
# NET NEW: resample_higher_period
# ---------------------------------------------------------------------------

# Mapping TOS AggregationPeriod -> pandas resample alias.
# WEEK uses W-FRI (weeks closing on Friday — standard equities convention).
# MONTH uses ME (month-end).
# QUARTER uses QE-DEC, YEAR uses YE.
_PERIOD_ALIAS = {
    "MIN": "1min", "1m": "1min", "1MIN": "1min",
    "TWO_MIN": "2min", "2m": "2min",
    "THREE_MIN": "3min", "3m": "3min",
    "FOUR_MIN": "4min", "4m": "4min",
    "FIVE_MIN": "5min", "5m": "5min",
    "TEN_MIN": "10min", "10m": "10min",
    "FIFTEEN_MIN": "15min", "15m": "15min",
    "TWENTY_MIN": "20min", "20m": "20min",
    "THIRTY_MIN": "30min", "30m": "30min",
    "HOUR": "1h", "1h": "1h", "60m": "1h",
    "FOUR_HOURS": "4h", "4h": "4h", "240m": "4h",
    "DAY": "1D", "1D": "1D", "1d": "1D", "D": "1D",
    "TWO_DAYS": "2D",
    "THREE_DAYS": "3D",
    "FOUR_DAYS": "4D",
    "WEEK": "W-FRI", "W": "W-FRI", "1W": "W-FRI",
    "MONTH": "ME", "M": "ME", "1M": "ME",
    "OPT_EXP": "ME",  # No native opex calendar — proxy with month-end. Documented in spec Q11.
    "QUARTER": "QE-DEC", "Q": "QE-DEC",
    "YEAR": "YE", "Y": "YE", "1Y": "YE",
}


def resample_higher_period(
    df: pd.DataFrame,
    period: str,
    broadcast_lag: int = 1,
) -> tuple[pd.DataFrame, pd.Series]:
    """Resample OHLC bars to a higher period; broadcast period_id back to bar grain.

    Parameters
    ----------
    df : DataFrame with a DatetimeIndex and at least 'open','high','low','close' columns.
    period : TOS-style period alias (e.g. 'WEEK','MONTH','TWO_DAYS', etc.)
    broadcast_lag : int, default 1
        Number of higher-TF periods by which the bar-to-period mapping is
        SHIFTED BACK relative to the period containing the bar. A value of 1
        (the default) is the leak-free "most recent COMPLETED period" semantic:
        every intra-period daily bar `t` inside higher-TF period `k` maps to
        period_id `k - 1`. The first `broadcast_lag` periods of bars therefore
        receive `<NA>` and will produce NaN broadcast values, which is the
        correct warmup behaviour for a strict no-look-ahead feature.

        Setting broadcast_lag=0 restores the original (LEAKY) behaviour where
        bars in period k map to period_id k -- exposed only for diagnostic /
        backward-compatibility purposes; production code must use 1.

    Returns
    -------
    resampled_df : DataFrame
        One row per completed period with columns [open, high, low, close,
        volume?] aggregated as open=first, high=max, low=min, close=last,
        volume=sum if present. The frame is NOT shifted; it still represents
        the actual aggregates of period 1..K in order. Period-grain math
        (rolling, ewm, .shift(1) at the period grain) inside callers therefore
        continues to operate on the true per-period values. The lag is applied
        purely through `period_index`.
    period_index : Series of pandas Int64
        Mapping each input bar timestamp -> period_id (1-indexed). With
        broadcast_lag=1 (default), bars in higher-TF period k map to id (k-1);
        bars in period 1 (no completed predecessor) carry <NA>. Callers should
        use this Series to broadcast period-grain values back to bar grain
        via `period_index.map(aligned_series)`.

    Notes
    -----
    History: Prior to the 2026-05-12 fix, this helper returned a period_index
    with broadcast_lag=0 semantics -- every intra-period bar in period k
    received period k's terminal close (and any aggregate over the full period),
    which is a forward look-ahead from t's perspective for every bar except the
    period's terminal bar. This produced structural leakage in every `tr_*`,
    `sr_*`, and `qp__proj_*` feature derived from a coarser-than-daily TF
    (Bucket A Pilot 2.5 audit, BUCKET_A_PILOT_2_5_RESULTS_2026_05_12.md). The
    fix is a lag-by-one-completed-period on the bar-to-period mapping;
    callers (`trend_rotation`, `squeeze_rotation_multi_tf`, `quant_pivots`)
    are unchanged at the call site -- they continue to perform their own
    `shift(1)` at the period grain to derive `_prev` semantics, which is now
    correctly the period-before-most-recent rather than the in-progress
    current period.
    """
    if period not in _PERIOD_ALIAS:
        raise ValueError(
            f"Unknown period '{period}'. Known periods: {sorted(_PERIOD_ALIAS)}"
        )
    if broadcast_lag < 0:
        raise ValueError(f"broadcast_lag must be >= 0 (got {broadcast_lag}).")
    alias = _PERIOD_ALIAS[period]

    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("resample_higher_period requires a DatetimeIndex.")

    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "volume" in df.columns:
        agg["volume"] = "sum"
    resampled = df.resample(alias, label="right", closed="right").agg(agg).dropna(how="all")

    # period_index: bucket each input bar into its period using same alias.
    grouper = pd.Grouper(freq=alias, label="right", closed="right")
    # Use the resample index as a categorical bucket: bar -> period-end ts.
    bucket = df.index.to_series().groupby(grouper).transform(lambda x: x.index.max())
    # Convert bucket timestamps to 1-indexed sequential ids.
    unique_buckets = pd.Series(bucket.unique()).dropna().sort_values().reset_index(drop=True)
    bucket_to_id = {b: i + 1 for i, b in enumerate(unique_buckets)}
    raw_period_id = bucket.map(bucket_to_id).astype("Int64")

    # Leak-free broadcast: bars in period k map to period (k - broadcast_lag).
    # When the resulting id is <= 0, the bar has no completed predecessor and
    # the mapping is <NA> (warmup region).
    if broadcast_lag == 0:
        period_index = raw_period_id.rename("period_id")
    else:
        shifted = raw_period_id - broadcast_lag
        # Anything <= 0 becomes <NA> so downstream Series.map returns NaN.
        shifted = shifted.where(shifted >= 1, other=pd.NA).astype("Int64")
        period_index = shifted.rename("period_id")
    period_index.index = df.index

    return resampled, period_index
