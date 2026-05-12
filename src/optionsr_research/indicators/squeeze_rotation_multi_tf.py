"""ST_SqueezeHistogramRotation — Multi-TF restoration (Simpler Trading, multi-TF version).

Per the LOCKED spec `SQUEEZE_ROTATION_MULTI_TF_RESTORATION_SPEC.md`:

Per TF i (i ∈ 1..N, N in {5,6}):
    hEst_i = Inertia(
        close@TF_i − ((Highest(high@TF_i, 20) + Lowest(low@TF_i, 20)) / 2
                       + EMA(close@TF_i, 20)) / 2,
        20
    )

Per-TF 4-state code:
    state_i = 3 if hEst_i > 0 AND hEst_i > hEst_i[1]   (positive AND rising — bull-accel)
            = 2 if hEst_i > 0                           (positive but not rising — bull-decel)
            = 1 if hEst_i < 0 AND hEst_i < hEst_i[1]   (negative AND falling — bear-accel)
            = 0 if hEst_i <= 0                          (negative or zero, not falling — bear-decel)

Aggregates (across N TFs):
    sumP   = #{state_i == 3 OR state_i == 0}   (LOOSE bullish; momentum turning up)
    sumN   = -#{state_i == 1 OR state_i == 2}  (LOOSE bearish; momentum turning down)
    sumPF  = #{state_i == 3}                   (STRICT bullish; pos AND rising)
    sumNF  = -#{state_i == 1}                  (STRICT bearish; neg AND falling)

Configurations:
    Config A — 0DTE Charles-spec: ["3m","5m","10m","15m","20m"] (N=5; base = 5m).
    Config B — Sleeve A: ["4h","1h","30m","15m","5m","DAY"] (N=6; base = DAY).

Column schema is stable across N=5 and N=6 — slot 5 (the 6th slot) is NaN when N==5.
State buckets `sr_strict_bull_6/5/4` and `sr_loose_bull_6/5/4` auto-scale their
thresholds with N (column NAMES stay tied to the N=6 schema).

Total columns: 6 hist + 6 state + 24 (4×6) state bools + 4 aggregates + 6 strict
buckets + 6 loose buckets + 3 derived (strict_signed, loose_signed, strictness_gap)
= 55 columns.

Spec section §3 reconciliation: the spec arrives at 55 after explicit recount —
this matches the column TABLE. The earlier "53" in the spec headline is superseded
by the explicit "55 final" footer.

Reuses `_helpers.ema`, `_helpers.linreg_endpoint`, `_helpers.resample_higher_period`.
"""
from __future__ import annotations

from typing import Sequence
import numpy as np
import pandas as pd

from ._helpers import ema, linreg_endpoint, resample_higher_period


# --- TF preset constants (locked per spec §4) ---------------------------------
# Config A: 0DTE Charles-spec — 5 TFs.
TF_LIST_0DTE: list[str] = ["3m", "5m", "10m", "15m", "20m"]

# Config B: Sleeve A daily-grain — 6 TFs.
TF_LIST_SLEEVE_A: list[str] = ["4h", "1h", "30m", "15m", "5m", "DAY"]

# Default Inertia / Donchian length per TOS (length=20).
DEFAULT_LENGTH: int = 20


def _compute_per_tf_histogram(
    base_df: pd.DataFrame,
    tf: str,
    length: int,
) -> tuple[pd.Series, pd.Series]:
    """Compute hEst_i and hEst_i_prev at TF `tf`, broadcast to base grain.

    Returns
    -------
    hist_bar : pd.Series indexed like base_df
        hEst = Inertia(close - ((Highest(20)+Lowest(20))/2 + EMA(close,20))/2, 20),
        held constant within each TF bucket.
    hist_prev_bar : pd.Series indexed like base_df
        Prior TF bucket's hEst, held constant within current TF bucket.
    """
    res_df, period_index = resample_higher_period(base_df, tf)

    if len(res_df) < length + 2:
        nan_s = pd.Series(np.nan, index=base_df.index, dtype="float64")
        return nan_s.copy(), nan_s.copy()

    close_tf = res_df["close"].astype("float64")
    high_tf = res_df["high"].astype("float64")
    low_tf = res_df["low"].astype("float64")

    # Inertia-of-deviation:
    hh = high_tf.rolling(window=length, min_periods=length).max()
    ll = low_tf.rolling(window=length, min_periods=length).min()
    donchian_mid = (hh + ll) / 2.0
    ema_mid = ema(close_tf, length)
    midpoint_avg = (donchian_mid + ema_mid) / 2.0
    delta = close_tf - midpoint_avg
    hist_per = linreg_endpoint(delta, length).astype("float64")
    hist_prev_per = hist_per.shift(1)

    # Broadcast period-grain -> bar grain via period_index (1-indexed).
    aligned_h = pd.Series(
        hist_per.values, index=np.arange(1, len(hist_per) + 1, dtype=int)
    )
    aligned_p = pd.Series(
        hist_prev_per.values, index=np.arange(1, len(hist_prev_per) + 1, dtype=int)
    )
    hist_bar = period_index.map(aligned_h).astype("float64")
    hist_prev_bar = period_index.map(aligned_p).astype("float64")
    hist_bar.index = base_df.index
    hist_prev_bar.index = base_df.index
    return hist_bar, hist_prev_bar


def _classify_state(hist: np.ndarray, hist_prev: np.ndarray) -> np.ndarray:
    """Vectorized 4-state TTM classification.

    state_i = 3 if hist > 0 AND hist > hist_prev
            = 2 if hist > 0 (positive but not strictly rising)
            = 1 if hist < 0 AND hist < hist_prev
            = 0 if hist <= 0 (negative/zero, not strictly falling)

    Where any input is NaN, returns NaN.
    """
    out = np.full_like(hist, np.nan, dtype="float64")
    valid = ~(np.isnan(hist) | np.isnan(hist_prev))
    # Start by classifying valid bars.
    pos = valid & (hist > 0)
    neg = valid & ~pos  # i.e. hist <= 0 (we map 0 to bear-decel per spec §7)
    rising = valid & (hist > hist_prev)
    falling = valid & (hist < hist_prev)

    out[valid] = 0.0  # default bear-decel
    out[pos & rising] = 3.0
    out[pos & ~rising] = 2.0
    # Negative branches override 0 default when falling:
    out[neg & falling] = 1.0
    # neg & ~falling stays at 0 (bear-decel)
    return out


def compute_squeeze_rotation_multi_tf(
    df: pd.DataFrame,
    tf_list: Sequence[str] = TF_LIST_SLEEVE_A,
    length: int = DEFAULT_LENGTH,
) -> pd.DataFrame:
    """Compute ST_SqueezeHistogramRotation multi-TF aggregation.

    Parameters
    ----------
    df : DataFrame with DatetimeIndex and at least 'close' column (OHLC preferred
         since the Inertia-of-deviation formula uses Highest(high) and Lowest(low)
         at each TF). If high/low are missing, they default to close.
    tf_list : list of N TF strings, N in {5, 6}. Defaults to TF_LIST_SLEEVE_A.
              Bucket thresholds auto-scale to N (column names remain stable).
    length : Inertia / Donchian / EMA length. TOS default 20.

    Returns
    -------
    DataFrame with 55 columns. Schema is identical across N=5 and N=6 — slot 5
    columns are NaN when N==5.

    See module docstring for full state-code semantics.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("compute_squeeze_rotation_multi_tf requires a DatetimeIndex.")
    if "close" not in df.columns:
        raise ValueError("df must contain a 'close' column.")
    n = len(tf_list)
    if n not in (5, 6):
        raise ValueError(f"tf_list must have 5 or 6 entries (got {n}).")

    work = df.copy()
    for col in ("open", "high", "low"):
        if col not in work.columns:
            work[col] = work["close"]

    out = pd.DataFrame(index=df.index)

    # --- Per-TF histograms + state codes (6 slots; unused slots = NaN).
    state_arrs: list[np.ndarray] = []
    for i in range(6):
        if i < n:
            h, p = _compute_per_tf_histogram(work, tf_list[i], length)
            s = _classify_state(h.to_numpy(), p.to_numpy())
        else:
            h = pd.Series(np.nan, index=df.index, dtype="float64")
            p = pd.Series(np.nan, index=df.index, dtype="float64")
            s = np.full(len(df), np.nan, dtype="float64")
        state_arrs.append(s)
        out[f"sr_hist_{i}"] = h.astype("float32").to_numpy()
        out[f"sr_state_{i}"] = s.astype("float32")

    # --- Per-TF 4-state booleans.
    for i in range(6):
        s = state_arrs[i]
        if i < n:
            valid = ~np.isnan(s)
            bullaccel = np.where(valid & (s == 3.0), 1.0, 0.0).astype("float32")
            bulldecel = np.where(valid & (s == 2.0), 1.0, 0.0).astype("float32")
            bearaccel = np.where(valid & (s == 1.0), 1.0, 0.0).astype("float32")
            beardecel = np.where(valid & (s == 0.0), 1.0, 0.0).astype("float32")
        else:
            bullaccel = np.full(len(df), np.nan, dtype="float32")
            bulldecel = np.full(len(df), np.nan, dtype="float32")
            bearaccel = np.full(len(df), np.nan, dtype="float32")
            beardecel = np.full(len(df), np.nan, dtype="float32")
        out[f"sr_bullaccel_{i}"] = bullaccel
        out[f"sr_bulldecel_{i}"] = bulldecel
        out[f"sr_bearaccel_{i}"] = bearaccel
        out[f"sr_beardecel_{i}"] = beardecel

    # --- Aggregate counts across the N active slots.
    sum_p = np.zeros(len(df), dtype="float64")
    sum_n = np.zeros(len(df), dtype="float64")
    sum_pf = np.zeros(len(df), dtype="float64")
    sum_nf = np.zeros(len(df), dtype="float64")
    # Track "all-N-slots-valid" mask so warmup bars don't produce spurious
    # bucket hits before every TF has hEst.
    all_valid = np.ones(len(df), dtype=bool)
    for i in range(n):
        s = state_arrs[i]
        valid = ~np.isnan(s)
        all_valid &= valid
        sum_p += np.where(valid & ((s == 3.0) | (s == 0.0)), 1.0, 0.0)
        sum_n -= np.where(valid & ((s == 1.0) | (s == 2.0)), 1.0, 0.0)
        sum_pf += np.where(valid & (s == 3.0), 1.0, 0.0)
        sum_nf -= np.where(valid & (s == 1.0), 1.0, 0.0)

    out["sr_sum_p"] = sum_p.astype("float32")
    out["sr_sum_n"] = sum_n.astype("float32")
    out["sr_sum_pf"] = sum_pf.astype("float32")
    out["sr_sum_nf"] = sum_nf.astype("float32")

    # --- State bucket thresholds auto-scale to N.
    # N==6: 6/5/4   |   N==5: 5/4/3 (mapped to column names _6/_5/_4 for schema stability)
    if n == 6:
        thr_top, thr_mid, thr_bot = 6, 5, 4
    else:
        thr_top, thr_mid, thr_bot = 5, 4, 3

    # Strict buckets (sumPF / sumNF) — only count on bars where all-N slots are valid.
    strict_bull_top = (all_valid & (sum_pf == thr_top)).astype("float32")
    strict_bull_mid = (all_valid & (sum_pf == thr_mid)).astype("float32")
    strict_bull_bot = (all_valid & (sum_pf == thr_bot)).astype("float32")
    strict_bear_top = (all_valid & (sum_nf == -thr_top)).astype("float32")
    strict_bear_mid = (all_valid & (sum_nf == -thr_mid)).astype("float32")
    strict_bear_bot = (all_valid & (sum_nf == -thr_bot)).astype("float32")

    out["sr_strict_bull_6"] = strict_bull_top
    out["sr_strict_bull_5"] = strict_bull_mid
    out["sr_strict_bull_4"] = strict_bull_bot
    out["sr_strict_bear_6"] = strict_bear_top
    out["sr_strict_bear_5"] = strict_bear_mid
    out["sr_strict_bear_4"] = strict_bear_bot

    # Loose buckets (sumP / sumN).
    loose_bull_top = (all_valid & (sum_p == thr_top)).astype("float32")
    loose_bull_mid = (all_valid & (sum_p == thr_mid)).astype("float32")
    loose_bull_bot = (all_valid & (sum_p == thr_bot)).astype("float32")
    loose_bear_top = (all_valid & (sum_n == -thr_top)).astype("float32")
    loose_bear_mid = (all_valid & (sum_n == -thr_mid)).astype("float32")
    loose_bear_bot = (all_valid & (sum_n == -thr_bot)).astype("float32")

    out["sr_loose_bull_6"] = loose_bull_top
    out["sr_loose_bull_5"] = loose_bull_mid
    out["sr_loose_bull_4"] = loose_bull_bot
    out["sr_loose_bear_6"] = loose_bear_top
    out["sr_loose_bear_5"] = loose_bear_mid
    out["sr_loose_bear_4"] = loose_bear_bot

    # --- Derived: strict_signed, loose_signed, strictness_gap.
    out["sr_strict_signed"] = (sum_pf + sum_nf).astype("float32")
    out["sr_loose_signed"] = (sum_p + sum_n).astype("float32")
    # strictness_gap = sum_p - sum_pf  (how many TFs are "loose-but-not-strict" bullish).
    out["sr_strictness_gap"] = (sum_p - sum_pf).astype("float32")

    # Sanity: column count == 55.
    # 6 hist + 6 state + 24 state-bools + 4 aggregates + 6 strict + 6 loose + 3 derived = 55
    assert len(out.columns) == 55, f"Expected 55 cols, got {len(out.columns)}"
    return out
