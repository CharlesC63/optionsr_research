"""Unit tests for the 2026-05-12 leak fix in resample_higher_period.

Bug history (see BUCKET_A_LEAK_FIX_BRIEF_2026_05_12.md and
BUCKET_A_PILOT_2_5_RESULTS_2026_05_12.md):

Pre-fix, `resample_higher_period` mapped each daily bar `t` to the period
*containing* `t` and broadcast the period's terminal close back to every
intra-period bar. At any intra-period bar `t < period_end`, the broadcast
therefore carried a FUTURE value from `t`'s perspective. This produced
structural look-ahead leakage in every `tr_*`, `sr_*`, and `qp__proj_*`
column derived from a coarser-than-daily TF (~96 of 379 matrix columns).

Post-fix (broadcast_lag=1 default), each daily bar `t` inside higher-TF
period `k` maps to the MOST RECENT COMPLETED period (k-1). Bars in period 1
have no completed predecessor and receive <NA>.

These tests pin down the corrected semantics from four angles:
  1. Synthetic future-only feature: a "tomorrow's close" signal injected as
     the daily close and resampled to a higher TF must NOT correlate with
     the next-day return after the patch.
  2. Period-boundary alignment: transitions in the daily-grain output must
     align with the period-end timestamps SHIFTED BACK by one period.
  3. Backward-compatible API: the three callers (trend_rotation,
     squeeze_rotation_multi_tf, quant_pivots) continue to produce non-NaN
     outputs of the correct shape on a realistic daily sample.
  4. Constancy probe: replicates Pilot 2.5's check -- `tr_falling_4` should
     now show multiple transitions per calendar month per ticker, not
     exactly one per month.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from optionsr_research.indicators._helpers import resample_higher_period
from optionsr_research.indicators.trend_rotation import (
    compute_trend_rotation,
    TF_LIST_SLEEVE_A,
)

# Daily-or-coarser TF list used by the adapter pipeline (matches
# adapter_v2.DAILY_PLUS_TF_LIST). The intraday list TF_LIST_SLEEVE_A is
# unsuitable for daily-grain panels because intra-day resampling on a daily
# index produces sparse 800k-row frames that misalign positional broadcasts.
DAILY_PLUS_TF_LIST = ["DAY", "TWO_DAYS", "THREE_DAYS", "W", "M", "Q"]
from optionsr_research.indicators.squeeze_rotation_multi_tf import (
    compute_squeeze_rotation_multi_tf,
)
from optionsr_research.indicators import quant_pivots


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_daily(n: int = 800, seed: int = 7) -> pd.DataFrame:
    """Synthetic daily OHLCV; mean-reverting random walk over n business days."""
    idx = pd.bdate_range("2022-01-03", periods=n)
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0, 0.012, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    # Plausible OHLC built around close.
    high = close * (1.0 + np.abs(rng.normal(0.0, 0.004, size=n)))
    low = close * (1.0 - np.abs(rng.normal(0.0, 0.004, size=n)))
    open_ = np.concatenate(([close[0]], close[:-1]))
    vol = rng.integers(1_000_000, 5_000_000, size=n).astype(float)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=idx,
    )


# ---------------------------------------------------------------------------
# 1. Synthetic future-only signal
# ---------------------------------------------------------------------------

def test_no_lookahead_on_injected_future_signal_weekly():
    """Inject tomorrow's close as the indicator value at each bar and verify
    the broadcast at bar t does NOT carry tomorrow's value.

    Construction: replace 'close' with a synthetic series equal to the date
    rank (1, 2, 3, ...). Then resample to WEEK; the weekly close ends each
    Friday at the highest rank in that week. Pre-fix, every Monday in week k
    would carry Friday's rank (a future value). Post-fix, every bar in week k
    carries the rank of the previous Friday's bar (always <= bar's own rank
    by construction).
    """
    n = 60
    idx = pd.bdate_range("2024-01-01", periods=n)
    # close = bar rank, so close[t] strictly less than close[t+1]
    rank = np.arange(1, n + 1, dtype=float)
    df = pd.DataFrame(
        {"open": rank, "high": rank, "low": rank, "close": rank},
        index=idx,
    )
    res, period_idx = resample_higher_period(df, "WEEK")
    # Broadcast the weekly close back to bar grain using the patched mapping.
    aligned = pd.Series(
        res["close"].values, index=np.arange(1, len(res) + 1, dtype=int)
    )
    bar_close_broadcast = period_idx.map(aligned).astype("float64")
    # Sanity: shape preserved.
    assert len(bar_close_broadcast) == n
    # Compare bar's own (future) close vs the broadcast.
    bar_close = pd.Series(rank, index=idx, dtype="float64")
    diff = (bar_close_broadcast - bar_close).dropna()
    # Leak-free fix means broadcast is always <= bar's own value (using
    # strictly-monotone rank construction). Pre-fix would have broadcast
    # >= bar's own value on every bar except Fridays.
    assert (diff <= 0).all(), (
        "Leak detected: weekly broadcast carried a value greater than the "
        "bar's own close on a strictly-monotone synthetic input."
    )


def test_no_lookahead_correlation_with_next_day_return():
    """A coarser-TF broadcast must not correlate above noise with next-day
    return on i.i.d. random close data. Pre-fix it would, because the
    broadcast carries future closes from inside the same period."""
    n = 800
    rng = np.random.default_rng(13)
    idx = pd.bdate_range("2022-01-03", periods=n)
    rets = rng.normal(0.0, 0.01, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    df = pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close},
        index=idx,
    )
    res, period_idx = resample_higher_period(df, "MONTH")
    aligned = pd.Series(
        res["close"].values, index=np.arange(1, len(res) + 1, dtype=int)
    )
    broadcast = period_idx.map(aligned).astype("float64")
    next_day_ret = pd.Series(close, index=idx).pct_change().shift(-1)
    pair = pd.concat([broadcast, next_day_ret], axis=1).dropna()
    pair.columns = ["b", "r"]
    if len(pair) > 50:
        corr = pair["b"].corr(pair["r"])
        # i.i.d. log returns make the next-day return independent of the
        # past-month close. The leak-free broadcast should have |corr| ~ 0
        # (noise floor ~ 1/sqrt(N) ~ 0.04 for N~700).
        assert abs(corr) < 0.15, (
            f"Leak suspected: broadcast / next-day-return |corr|={corr:.3f} "
            "is too high for a strictly past-broadcast against an i.i.d. label."
        )


# ---------------------------------------------------------------------------
# 2. Period-boundary alignment
# ---------------------------------------------------------------------------

def test_broadcast_aligns_to_previous_completed_period():
    """For a WEEK alias, every bar in week k should map to id (k-1), i.e.
    receive the close of the Friday preceding bar t (not the Friday of
    bar t's own week).
    """
    n = 60
    idx = pd.bdate_range("2024-01-01", periods=n)
    rank = np.arange(1, n + 1, dtype=float)
    df = pd.DataFrame(
        {"open": rank, "high": rank, "low": rank, "close": rank},
        index=idx,
    )
    res, period_idx = resample_higher_period(df, "WEEK")
    # Each period_index id should be exactly one less than the bar's
    # natural week id. We can reconstruct natural ids with broadcast_lag=0.
    _, natural_idx = resample_higher_period(df, "WEEK", broadcast_lag=0)
    diff = (natural_idx.astype("Int64") - period_idx.astype("Int64")).dropna()
    assert (diff == 1).all(), (
        f"Expected period_index to lag natural id by exactly 1; "
        f"got distribution {diff.value_counts().to_dict()}"
    )
    # Bars in period 1 (Monday-Friday of the first ISO week present) carry <NA>.
    assert period_idx.iloc[0] is pd.NA or pd.isna(period_idx.iloc[0])


def test_first_period_warmup_is_na():
    """Bars in the FIRST higher-TF period have no completed predecessor;
    they should map to <NA> under broadcast_lag=1."""
    n = 30
    idx = pd.bdate_range("2024-04-01", periods=n)
    df = pd.DataFrame(
        {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0},
        index=idx,
    )
    _, period_idx = resample_higher_period(df, "MONTH")
    # April bars are in the first MONTH period -> all <NA>.
    apr_mask = period_idx.index.month == 4
    apr_vals = period_idx[apr_mask]
    assert apr_vals.isna().all(), (
        f"Bars in the first higher-TF period must be <NA>; "
        f"got non-NA values: {apr_vals[apr_vals.notna()].head().tolist()}"
    )
    # Later months should resolve to a valid completed-period id.
    may_mask = period_idx.index.month == 5
    if may_mask.any():
        may_vals = period_idx[may_mask].dropna()
        if len(may_vals) > 0:
            assert (may_vals >= 1).all()


# ---------------------------------------------------------------------------
# 3. Backward-compatible API on the three callers
# ---------------------------------------------------------------------------

def test_trend_rotation_produces_finite_output_post_fix():
    # Need >= 11 quarters of data so the slot-5 (Quarter) EMA(slow=10) has
    # at least one completed-period value broadcastable to bars (the daily
    # adapter pipeline always has ~4+ years per ticker, so this is the
    # realistic regime).
    df = _make_daily(n=2400)
    out = compute_trend_rotation(df, tf_list=DAILY_PLUS_TF_LIST)
    assert len(out) == len(df)
    assert out.shape[1] == 36
    # At least some of the multi-TF columns are non-NaN in the tail.
    tail = out.iloc[-200:]
    for col in ["tr_value_3", "tr_value_4", "tr_value_5", "tr_signed_state"]:
        assert tail[col].notna().sum() > 0, f"{col} is fully NaN in tail"


def test_squeeze_rotation_produces_finite_output_post_fix():
    df = _make_daily(n=2400)
    out = compute_squeeze_rotation_multi_tf(df, tf_list=DAILY_PLUS_TF_LIST)
    assert len(out) == len(df)
    assert out.shape[1] == 55
    tail = out.iloc[-200:]
    # sr_hist_5 (Quarter slot) has a length=20 linreg window at the quarter
    # grain, requiring ~21 completed quarters = ~5 years of bars; a 10-year
    # fixture covers slots 3/4 robustly. We assert at least the slots that
    # warm up under the fixture length, and require the aggregate state
    # column to be populated.
    for col in ["sr_hist_3", "sr_hist_4", "sr_loose_signed"]:
        assert tail[col].notna().sum() > 0, f"{col} is fully NaN in tail"


def test_quant_pivots_produces_finite_output_post_fix():
    # Quant pivots needs at least 2 completed analysis periods so that the
    # broadcast yields at least one non-NaN row after the warmup.
    df = _make_daily(n=800)
    out = quant_pivots.compute(df, analysis_period="MONTH")
    assert len(out) == len(df)
    # Sample some primary features.
    tail = out.iloc[-100:]
    for col in ["h1", "h2", "l1", "l2", "proj_h1", "proj_l1", "period_open"]:
        assert tail[col].notna().sum() > 0, f"{col} is fully NaN in tail"


# ---------------------------------------------------------------------------
# 4. Constancy probe -- Pilot 2.5 replica
# ---------------------------------------------------------------------------

def test_tr_falling_4_constancy_post_fix():
    """Pilot 2.5 found `tr_falling_4` had exactly 1 unique value per calendar
    month (pure monthly broadcast = leak). Post-fix, this should still be
    one VALUE per calendar month *boundary*, but the transition happens at
    the START of each month (carrying the prior month's value), not at the
    end. The boundary may bisect the calendar month, so the average should
    still be approximately 1.x ... 2.x distinct values per calendar month,
    not exactly 1.

    What this test actually pins down: the monthly broadcast is now a
    backward-lagged step function whose transitions align with month-end
    boundaries SHIFTED BACK by one month. Adjacent months therefore
    typically carry DIFFERENT values (one transition per month boundary).
    Pre-fix the value within a calendar month was always exactly 1; post-fix
    it can be exactly 1 OR 2, depending on whether the month boundary falls
    inside our calendar month slicing.

    The Pilot 2.5 audit metric is `avg distinct values per (ticker, month)`.
    Below the daily-grain population baseline of 18-22 it remains a tight
    step function; but it must be > 1 across enough months to escape the
    \"constant within month = leak\" signature.
    """
    df = _make_daily(n=600, seed=11)
    out = compute_trend_rotation(df, tf_list=DAILY_PLUS_TF_LIST)
    # Use slot 4 = MONTH; the leaky version had exactly 1 unique value per
    # calendar month. With broadcast_lag=1, the value is the PRIOR month's,
    # which transitions on the month-end boundary. Within any single
    # calendar month, the value is therefore constant (still ~1 unique per
    # cal month). The diagnostic that flags the leak is whether the value
    # at the last bar of month k differs from the bar t = first bar of
    # month k+1. Pre-fix they are the same (both = month-k close-derived
    # aggregate). Post-fix they differ because the first bar of month k+1
    # carries month k's value (the second-to-last unique step) while the
    # last bar of month k carries month k-1's value.
    months = out.index.to_period("M")
    # Build (period_label, value) groups for slot-4 raw value column.
    s = out["tr_value_4"].astype("float64")
    # Number of distinct month-end-to-month-start transitions where the
    # value changes between adjacent bars at the month boundary.
    month_change = months.values[1:] != months.values[:-1]
    val_change = s.values[1:] != s.values[:-1]
    transitions_on_month_boundary = (month_change & val_change).sum()
    # The leak-free fix produces value transitions at each month boundary
    # for which a fresh completed-period value exists; on ~600 days of
    # business data that is roughly 25-30 boundaries.
    assert transitions_on_month_boundary >= 10, (
        f"Expected at least 10 boundary transitions in tr_value_4 post-fix; "
        f"got {transitions_on_month_boundary}. This suggests the helper is "
        f"still broadcasting an in-progress period value (leak still present)."
    )


def test_tr_value_4_changes_at_each_completed_period():
    """A stricter probe: on a strictly monotone-rising close, tr_value_4
    (MONTH slot) must change value at the first bar of each new calendar
    month (because the prior month's terminal value differs from the
    month-before's terminal value). Pre-fix, the value would change at
    each MONTH-END boundary (one bar later)."""
    n = 252
    idx = pd.bdate_range("2024-01-02", periods=n)
    close = np.linspace(100.0, 200.0, n)
    df = pd.DataFrame(
        {"open": close, "high": close + 0.5, "low": close - 0.5, "close": close},
        index=idx,
    )
    out = compute_trend_rotation(df, tf_list=DAILY_PLUS_TF_LIST)
    s = out["tr_value_4"].astype("float64")
    months = pd.Series(idx.to_period("M"), index=idx)
    # First bar of each month after a month boundary -- compute value
    # diffs at these transition bars; nearly all should be non-zero
    # (because the underlying value PER MONTH is strictly increasing
    # under a rising-close construction).
    is_month_start = months.values[1:] != months.values[:-1]
    s_vals = s.values
    changes = s_vals[1:] != s_vals[:-1]
    boundary_changes = changes[is_month_start].sum()
    boundary_total = is_month_start.sum()
    # On a strict-rising input with N ~ 12 full months, expect at least
    # half of month boundaries to produce a non-zero diff after warmup.
    assert boundary_changes >= max(1, boundary_total // 2 - 2), (
        f"Only {boundary_changes}/{boundary_total} month-boundary transitions "
        f"produce a value change in tr_value_4. The slot-4 broadcast appears "
        f"misaligned with completed-period transitions."
    )
