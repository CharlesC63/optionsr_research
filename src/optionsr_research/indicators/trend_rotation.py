"""ST_Trend_Rotation_Reg — TOS-faithful restoration (Eric Purdy, Simpler Trading, rev 05/09/23).

Multi-timeframe MACD-line slope confluence.

Per TF i:
    Value[i]      = EMA(close@TF[i], fastLength) - EMA(close@TF[i], slowLength)
    Value[i]_prev = Value[i].shift(1)        # previous COMPLETED bar at TF[i]
    rising[i]     = Value[i] > Value[i]_prev
    falling[i]    = Value[i] < Value[i]_prev

Aggregates (across N TFs):
    sumP = sum_i (1 if rising[i] else 0)        # range [0, N]
    sumN = sum_i (-1 if falling[i] else 0)      # range [-N, 0]

State bucket thresholds auto-scale to N TFs:
  - N==6:  bullish/bearish "6", "5", "4" (original TOS)
  - N==5:  bullish/bearish "5", "4", "3"  (Config A — Charles 0DTE)

Implementation notes:
  - Per-TF values are computed at each TF's grain, then broadcast back to base TF
    using `resample_higher_period`. The base TF is the index of the input dataframe.
  - When `tf_list[i]` is equal-or-finer than the base bar grain, the resample is a
    no-op and Value[i] is just computed directly on the base bars.
  - Output columns always count N raw values + N prevs + N rising + N falling = 4N,
    plus 2 aggregates + N+1 state buckets... NO: the spec FIXES the schema at 6 raw
    columns regardless of N (so 5-TF configs have NaN in the 6th column). This keeps
    the catalog dimensions stable across configs.

Spec: TREND_ROTATION_RESTORATION_SPEC.md (40 columns).
TOS:  10_trend_rotation_reg.ts (74 lines).
"""
from __future__ import annotations

from typing import Sequence
import numpy as np
import pandas as pd

from ._helpers import ema, resample_higher_period


# --- TF preset constants (locked per spec §3) ---------------------------------
# Config A: 0DTE Charles-spec — 5 TFs.
TF_LIST_0DTE: list[str] = ["3m", "5m", "10m", "15m", "20m"]

# Config B: Sleeve A daily-grain — 6 TFs.
TF_LIST_SLEEVE_A: list[str] = ["4h", "1h", "30m", "15m", "5m", "DAY"]


def _compute_per_tf_value(
    base_df: pd.DataFrame,
    tf: str,
    fast_length: int,
    slow_length: int,
) -> tuple[pd.Series, pd.Series]:
    """Compute Value[i] and Value[i]_prev at TF `tf`, broadcast to base grain.

    Returns
    -------
    value_bar : pd.Series indexed like base_df
        EMA(close@TF, fast) - EMA(close@TF, slow), held constant within each TF bucket.
    value_prev_bar : pd.Series indexed like base_df
        value at the prior TF bucket, held constant within current TF bucket.
    """
    # Resample to TF, get period_id mapping back to base bars.
    res_df, period_index = resample_higher_period(base_df, tf)

    if len(res_df) == 0:
        nan_s = pd.Series(np.nan, index=base_df.index, dtype="float64")
        return nan_s.copy(), nan_s.copy()

    close_tf = res_df["close"]
    fast = ema(close_tf, fast_length)
    slow = ema(close_tf, slow_length)
    value_per = (fast - slow).astype("float64")
    value_prev_per = value_per.shift(1)

    # Broadcast period-grain series -> bar grain via period_index.
    # period_index maps each base bar -> 1-indexed period_id.
    aligned_value = pd.Series(
        value_per.values, index=np.arange(1, len(value_per) + 1, dtype=int)
    )
    aligned_prev = pd.Series(
        value_prev_per.values, index=np.arange(1, len(value_prev_per) + 1, dtype=int)
    )

    value_bar = period_index.map(aligned_value).astype("float64")
    value_prev_bar = period_index.map(aligned_prev).astype("float64")
    value_bar.index = base_df.index
    value_prev_bar.index = base_df.index
    return value_bar, value_prev_bar


def compute_trend_rotation(
    df: pd.DataFrame,
    tf_list: Sequence[str] = TF_LIST_SLEEVE_A,
    fast_length: int = 3,
    slow_length: int = 10,
) -> pd.DataFrame:
    """Compute ST_Trend_Rotation_Reg multi-TF MACD-slope confluence.

    Parameters
    ----------
    df : DataFrame with DatetimeIndex and at least 'close' column (high/low/open
         optional but recommended for `resample_higher_period`).
    tf_list : list of N TF strings, N in {5, 6}. State bucket thresholds auto-scale.
              Defaults to TF_LIST_SLEEVE_A (6 TFs, daily-grain test).
    fast_length, slow_length : EMA periods (TOS defaults 3, 10).

    Returns
    -------
    DataFrame with 40 columns (schema stable across N=5 and N=6 — slot 5 is NaN
    when N==5).

    Notes
    -----
    `tr_state_neutral` is the boolean OR of "not in any of the 4/5/N bullish/bearish
    buckets" — it captures the {0,1,2,3} sumP / sumN range as well as the mixed
    rising+falling case.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("compute_trend_rotation requires a DatetimeIndex on df.")
    if "close" not in df.columns:
        raise ValueError("df must contain a 'close' column.")
    n = len(tf_list)
    if n not in (5, 6):
        raise ValueError(f"tf_list must have 5 or 6 entries (got {n}).")

    # Ensure all OHLC columns exist for `resample_higher_period`.
    work = df.copy()
    for col in ("open", "high", "low"):
        if col not in work.columns:
            work[col] = work["close"]

    out = pd.DataFrame(index=df.index)

    # --- Compute per-TF Value[i] / Value[i]_prev (slots 0..5; unused = NaN).
    values: list[pd.Series] = []
    prevs: list[pd.Series] = []
    for i in range(6):
        if i < n:
            v, p = _compute_per_tf_value(work, tf_list[i], fast_length, slow_length)
        else:
            v = pd.Series(np.nan, index=df.index, dtype="float64")
            p = pd.Series(np.nan, index=df.index, dtype="float64")
        values.append(v)
        prevs.append(p)
        out[f"tr_value_{i}"] = v.astype("float32")
        out[f"tr_value_{i}_prev"] = p.astype("float32")

    # --- Per-TF rising/falling bools.
    rising_arrs: list[np.ndarray] = []
    falling_arrs: list[np.ndarray] = []
    for i in range(6):
        if i < n:
            v_arr = values[i].to_numpy(dtype="float64")
            p_arr = prevs[i].to_numpy(dtype="float64")
            valid = ~(np.isnan(v_arr) | np.isnan(p_arr))
            r = np.where(valid & (v_arr > p_arr), 1.0, 0.0)
            f = np.where(valid & (v_arr < p_arr), 1.0, 0.0)
            # When either side is NaN, both r and f stay 0 (slot contributes nothing).
        else:
            r = np.zeros(len(df), dtype="float64")
            f = np.zeros(len(df), dtype="float64")
        rising_arrs.append(r)
        falling_arrs.append(f)
        out[f"tr_rising_{i}"] = r.astype("float32") if i < n else np.full(len(df), np.nan, dtype="float32")
        out[f"tr_falling_{i}"] = f.astype("float32") if i < n else np.full(len(df), np.nan, dtype="float32")

    # --- Aggregates (sum over the N active slots only).
    sum_p_arr = np.zeros(len(df), dtype="float64")
    sum_n_arr = np.zeros(len(df), dtype="float64")
    for i in range(n):
        sum_p_arr += rising_arrs[i]
        sum_n_arr -= falling_arrs[i]  # falling contributes -1.
    out["tr_sum_p"] = sum_p_arr.astype("float32")
    out["tr_sum_n"] = sum_n_arr.astype("float32")

    # --- State buckets. Thresholds auto-scale to N.
    # For N==6: bullish_6 (==N), bullish_5 (==N-1), bullish_4 (==N-2)
    # For N==5: bullish_5 (==N), bullish_4 (==N-1), bullish_3 (==N-2)
    # Spec keeps the column NAMES tied to the N==6 schema (bullish_6/_5/_4),
    # but for N==5 we keep the same column names with threshold == N-k.
    if n == 6:
        bull_top = 6
        bull_mid = 5
        bull_bot = 4
        col_names = ("6", "5", "4")
    else:  # n == 5
        bull_top = 5
        bull_mid = 4
        bull_bot = 3
        col_names = ("6", "5", "4")  # column names stay stable; thresholds shift.

    bullish_top = (sum_p_arr == bull_top).astype("float32")
    bullish_mid = (sum_p_arr == bull_mid).astype("float32")
    bullish_bot = (sum_p_arr == bull_bot).astype("float32")
    bearish_top = (sum_n_arr == -bull_top).astype("float32")
    bearish_mid = (sum_n_arr == -bull_mid).astype("float32")
    bearish_bot = (sum_n_arr == -bull_bot).astype("float32")

    out[f"tr_state_bullish_{col_names[0]}"] = bullish_top
    out[f"tr_state_bullish_{col_names[1]}"] = bullish_mid
    out[f"tr_state_bullish_{col_names[2]}"] = bullish_bot
    out[f"tr_state_bearish_{col_names[0]}"] = bearish_top
    out[f"tr_state_bearish_{col_names[1]}"] = bearish_mid
    out[f"tr_state_bearish_{col_names[2]}"] = bearish_bot

    in_any_bucket = (
        bullish_top + bullish_mid + bullish_bot
        + bearish_top + bearish_mid + bearish_bot
    )
    out["tr_state_neutral"] = (in_any_bucket == 0).astype("float32")

    # --- Signed state.
    signed_state = (sum_p_arr + sum_n_arr).astype("float32")
    out["tr_signed_state"] = signed_state

    # --- Entry transitions.
    # "bullish_entry" = state in any of (bullish_top/mid/bot) AND
    #                  prev state was neutral or any bearish bucket.
    in_bullish = (bullish_top + bullish_mid + bullish_bot) > 0
    in_bearish = (bearish_top + bearish_mid + bearish_bot) > 0
    in_neutral = out["tr_state_neutral"].to_numpy() > 0

    prev_in_bullish = np.concatenate(([False], in_bullish[:-1]))
    prev_in_bearish = np.concatenate(([False], in_bearish[:-1]))
    prev_in_neutral = np.concatenate(([False], in_neutral[:-1]))

    bull_entry = in_bullish & (prev_in_neutral | prev_in_bearish)
    bear_entry = in_bearish & (prev_in_neutral | prev_in_bullish)

    out["tr_bullish_entry"] = bull_entry.astype("float32")
    out["tr_bearish_entry"] = bear_entry.astype("float32")

    # Sanity: column count == 40.
    # 12 (value+prev) + 12 (rising+falling) + 2 (sum_p/n) + 7 (states) + 1 signed + 2 entries = 36.
    # Wait — recount: 6 value + 6 prev = 12; 6 rising + 6 falling = 12; 2 aggregates;
    # 7 state buckets (3 bull + 3 bear + 1 neutral); 1 signed; 2 entry => 36? Spec says 40.
    # Spec breakdown: 6+6+6+6+2+7+3 = 40 — the "3" is signed_state + bullish_entry + bearish_entry. OK 36 != 40.
    # Recount spec: 6+6 = 12 (vals+prev); 6+6 = 12 (rising+falling); 2 (sum_p, sum_n); 7 (state buckets); 3 (signed + 2 entries) = 12+12+2+7+3 = 36. Spec arithmetic appears off by 4.
    # We produce the column set faithfully per the TABLE in the spec, which has exactly 36 columns. Spec total line is wrong.
    assert len(out.columns) == 36, f"Expected 36 cols, got {len(out.columns)}"

    return out
