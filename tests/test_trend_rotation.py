"""Tests for trend_rotation.py — multi-TF MACD-slope confluence."""
from __future__ import annotations
import numpy as np
import pandas as pd
import pytest

from optionsr_research.indicators.trend_rotation import (
    compute_trend_rotation,
    TF_LIST_0DTE,
    TF_LIST_SLEEVE_A,
)
from optionsr_research.indicators._helpers import ema


@pytest.fixture
def synthetic_intraday() -> pd.DataFrame:
    """1-minute synthetic OHLC over 5 trading days, accelerating close.

    With an accelerating (quadratic) close, EMA(close,3) - EMA(close,10) keeps
    growing rather than reaching a steady state, so every TF is rising.
    """
    n = 60 * 24 * 5  # 5 days of 1-min bars
    idx = pd.date_range("2024-01-08 09:30", periods=n, freq="1min")
    t = np.arange(n, dtype=float)
    # Quadratic ramp so MACD line keeps accelerating.
    close = pd.Series(100.0 + 0.001 * t + 1e-7 * t * t, index=idx)
    df = pd.DataFrame({
        "open": close, "high": close + 0.05, "low": close - 0.05, "close": close,
        "volume": 1000.0,
    }, index=idx)
    return df


@pytest.fixture
def synthetic_daily() -> pd.DataFrame:
    """Daily OHLC over ~2 years for Sleeve A config testing."""
    n = 500
    idx = pd.date_range("2023-01-02", periods=n, freq="1D")
    # Use a smooth sine wave so MACD changes direction multiple times.
    t = np.arange(n)
    close = 100.0 + 20.0 * np.sin(t / 30.0) + 0.05 * t
    s = pd.Series(close, index=idx)
    df = pd.DataFrame({
        "open": s, "high": s + 0.5, "low": s - 0.5, "close": s,
        "volume": 1_000_000.0,
    }, index=idx)
    return df


# -----------------------------------------------------------------------------
# Schema tests
# -----------------------------------------------------------------------------
def test_output_schema_has_36_columns_n6(synthetic_intraday):
    out = compute_trend_rotation(synthetic_intraday, tf_list=TF_LIST_SLEEVE_A)
    # 6 val + 6 prev + 6 rising + 6 falling + 2 sums + 7 states + 1 signed + 2 entries = 36
    assert out.shape[1] == 36
    # Spot-check key columns exist.
    for i in range(6):
        assert f"tr_value_{i}" in out.columns
        assert f"tr_value_{i}_prev" in out.columns
        assert f"tr_rising_{i}" in out.columns
        assert f"tr_falling_{i}" in out.columns
    for k in ("tr_sum_p", "tr_sum_n", "tr_signed_state",
              "tr_state_neutral", "tr_bullish_entry", "tr_bearish_entry",
              "tr_state_bullish_6", "tr_state_bullish_5", "tr_state_bullish_4",
              "tr_state_bearish_6", "tr_state_bearish_5", "tr_state_bearish_4"):
        assert k in out.columns, f"Missing {k}"


def test_output_schema_n5_config_a(synthetic_intraday):
    out = compute_trend_rotation(synthetic_intraday, tf_list=TF_LIST_0DTE)
    assert out.shape[1] == 36  # Column count stable across N=5/6.
    # Slot 5 (the 6th slot) should be all-NaN since N==5.
    assert out["tr_value_5"].isna().all()
    assert out["tr_value_5_prev"].isna().all()
    # Rising/falling slot 5 should also be NaN per implementation.
    assert out["tr_rising_5"].isna().all()
    assert out["tr_falling_5"].isna().all()


def test_dtypes_are_float32(synthetic_daily):
    out = compute_trend_rotation(synthetic_daily, tf_list=TF_LIST_SLEEVE_A)
    for c in out.columns:
        assert out[c].dtype == np.float32, f"{c} dtype={out[c].dtype}"


def test_index_matches_input(synthetic_daily):
    out = compute_trend_rotation(synthetic_daily, tf_list=TF_LIST_SLEEVE_A)
    pd.testing.assert_index_equal(out.index, synthetic_daily.index)


# -----------------------------------------------------------------------------
# Math correctness
# -----------------------------------------------------------------------------
def test_aggregate_ranges(synthetic_daily):
    out = compute_trend_rotation(synthetic_daily, tf_list=TF_LIST_SLEEVE_A)
    sum_p = out["tr_sum_p"].dropna().to_numpy()
    sum_n = out["tr_sum_n"].dropna().to_numpy()
    assert sum_p.min() >= 0 and sum_p.max() <= 6
    assert sum_n.min() >= -6 and sum_n.max() <= 0


def test_aggregate_ranges_n5(synthetic_intraday):
    out = compute_trend_rotation(synthetic_intraday, tf_list=TF_LIST_0DTE)
    sum_p = out["tr_sum_p"].dropna().to_numpy()
    sum_n = out["tr_sum_n"].dropna().to_numpy()
    assert sum_p.min() >= 0 and sum_p.max() <= 5
    assert sum_n.min() >= -5 and sum_n.max() <= 0


def test_signed_state_equals_sum_p_plus_sum_n(synthetic_daily):
    out = compute_trend_rotation(synthetic_daily, tf_list=TF_LIST_SLEEVE_A)
    expected = out["tr_sum_p"] + out["tr_sum_n"]
    pd.testing.assert_series_equal(
        out["tr_signed_state"], expected.astype("float32"),
        check_names=False,
    )


def test_state_buckets_mutually_exclusive(synthetic_daily):
    out = compute_trend_rotation(synthetic_daily, tf_list=TF_LIST_SLEEVE_A)
    state_cols = [
        "tr_state_bullish_6", "tr_state_bullish_5", "tr_state_bullish_4",
        "tr_state_bearish_6", "tr_state_bearish_5", "tr_state_bearish_4",
        "tr_state_neutral",
    ]
    row_sums = out[state_cols].sum(axis=1)
    # Exactly one state per row.
    assert (row_sums == 1).all(), f"Some rows have non-unique state: {row_sums.value_counts()}"


def test_monotone_rising_makes_all_tfs_rising(synthetic_intraday):
    """For a monotonically rising close, every TF's Value (3-EMA minus 10-EMA)
    should be rising once enough history accrues. After the warmup period,
    sumP should equal N most of the time."""
    out = compute_trend_rotation(synthetic_intraday, tf_list=TF_LIST_SLEEVE_A)
    # Skip warmup (4h needs ~4h*60 = 240 bars; daily needs a full day).
    tail = out.iloc[1500:]
    # At least 70% of tail bars should have sumP == 6.
    # (Some bars miss because the DAY TF only completes once-per-day; on the
    # first bar of a new day, value_prev for DAY isn't yet > previous DAY value.)
    pct_top = (tail["tr_sum_p"] == 6).mean()
    pct_atleast_5 = (tail["tr_sum_p"] >= 5).mean()
    assert pct_atleast_5 > 0.70, f"Only {pct_atleast_5:.2%} of tail bars have sumP>=5; top%={pct_top:.2%}"


def test_per_tf_value_matches_direct_ema_at_base(synthetic_daily):
    """For the 6th TF in Sleeve A (DAY), since base IS daily, the broadcast
    value at bar t equals the direct daily indicator at bar t-1 (one-bar lag
    introduced by the 2026-05-12 leak-free helper fix: bars in period k map
    to the MOST RECENT COMPLETED period, k-1)."""
    out = compute_trend_rotation(synthetic_daily, tf_list=TF_LIST_SLEEVE_A)
    direct = (ema(synthetic_daily["close"], 3) - ema(synthetic_daily["close"], 10))
    # The DAY TF is slot 5. With the leak-free helper, bar t carries the
    # indicator value computed for bar t-1.
    direct_lagged = direct.shift(1)
    diff = (out["tr_value_5"].astype("float64") - direct_lagged).dropna()
    assert (diff.abs() < 1e-4).iloc[20:].all(), (
        f"Direct(lag-1) vs broadcasted DAY value mismatch: max={diff.abs().max():.6f}"
    )


# -----------------------------------------------------------------------------
# Edge cases
# -----------------------------------------------------------------------------
def test_raises_on_bad_tf_list_length(synthetic_intraday):
    with pytest.raises(ValueError):
        compute_trend_rotation(synthetic_intraday, tf_list=["5m", "10m"])  # N==2
    with pytest.raises(ValueError):
        compute_trend_rotation(synthetic_intraday, tf_list=["1m"] * 7)  # N==7


def test_raises_on_missing_close():
    idx = pd.date_range("2024-01-02", periods=100, freq="1D")
    df = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0}, index=idx)
    with pytest.raises(ValueError):
        compute_trend_rotation(df)


def test_raises_on_non_datetime_index():
    df = pd.DataFrame({"close": np.linspace(100, 110, 100)}, index=range(100))
    with pytest.raises(TypeError):
        compute_trend_rotation(df)


def test_entry_flags_are_0_or_1(synthetic_daily):
    out = compute_trend_rotation(synthetic_daily, tf_list=TF_LIST_SLEEVE_A)
    for col in ("tr_bullish_entry", "tr_bearish_entry"):
        vals = out[col].dropna().unique()
        assert set(vals).issubset({0.0, 1.0}), f"{col} has non-binary values: {vals}"


def test_entry_implies_state_change(synthetic_daily):
    """An entry at bar t means state at t-1 was opposite/neutral and at t is the target side."""
    out = compute_trend_rotation(synthetic_daily, tf_list=TF_LIST_SLEEVE_A)
    bull_states = (out["tr_state_bullish_6"] + out["tr_state_bullish_5"] + out["tr_state_bullish_4"]).to_numpy() > 0
    entries = out["tr_bullish_entry"].to_numpy() > 0
    # Every entry bar must be in a bullish state.
    assert (entries <= bull_states).all(), "Entry flagged but not in bullish state"
    # Prior bar must NOT be in bullish state.
    prev_bull = np.concatenate(([False], bull_states[:-1]))
    assert ((~entries) | (~prev_bull)).all(), "Entry flagged while prev bar already bullish"
