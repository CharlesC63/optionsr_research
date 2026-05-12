"""Tests for squeeze_rotation_multi_tf.py — multi-TF TTM histogram aggregation.

Tests are designed to be FAST. Per checkpoint guidance, multi-TF resamples
on long synthetic series are expensive — we keep fixtures small (250-300
bars max) and use the Sleeve A daily-grain config which has only one
costly TF (the resample to 4h on daily bars is a near-no-op since daily
is already a higher TF than 4h).

For Config A (intraday 0DTE), we build a TINY intraday fixture so the 3m..20m
resamples stay cheap.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import pytest

from optionsr_research.indicators.squeeze_rotation_multi_tf import (
    compute_squeeze_rotation_multi_tf,
    TF_LIST_0DTE,
    TF_LIST_SLEEVE_A,
    DEFAULT_LENGTH,
)
from optionsr_research.indicators._helpers import (
    ema, linreg_endpoint,
)


# ---------------------------------------------------------------------------
# Fixtures — kept SMALL.
# ---------------------------------------------------------------------------
@pytest.fixture
def synthetic_daily() -> pd.DataFrame:
    """250 daily bars, smooth sine + trend. Used for Config B (Sleeve A).

    Daily index means resample to 4h/1h/30m/15m/5m yields trivial (per-day)
    aggregates — fast. Resample to DAY is a no-op.
    """
    n = 250
    idx = pd.date_range("2024-01-02", periods=n, freq="1D")
    t = np.arange(n)
    close = 100.0 + 20.0 * np.sin(t / 25.0) + 0.05 * t
    s = pd.Series(close, index=idx)
    return pd.DataFrame({
        "open": s, "high": s + 0.5, "low": s - 0.5, "close": s,
        "volume": 1_000_000.0,
    }, index=idx)


@pytest.fixture
def synthetic_intraday_small() -> pd.DataFrame:
    """1-min bars, 2 trading days, accelerating quadratic.

    Small enough that resamples for [3m, 5m, 10m, 15m, 20m] stay cheap.
    """
    n = 60 * 8 * 2  # 2 days × 8h × 60 = 960 bars
    idx = pd.date_range("2024-01-08 09:30", periods=n, freq="1min")
    t = np.arange(n, dtype=float)
    close = pd.Series(100.0 + 0.001 * t + 1e-7 * t * t, index=idx)
    return pd.DataFrame({
        "open": close, "high": close + 0.05, "low": close - 0.05,
        "close": close, "volume": 1000.0,
    }, index=idx)


# ---------------------------------------------------------------------------
# Schema tests
# ---------------------------------------------------------------------------
def test_output_schema_55_columns_n6(synthetic_daily):
    out = compute_squeeze_rotation_multi_tf(synthetic_daily, tf_list=TF_LIST_SLEEVE_A)
    assert out.shape[1] == 55
    # Spot-check key columns.
    for i in range(6):
        assert f"sr_hist_{i}" in out.columns
        assert f"sr_state_{i}" in out.columns
        assert f"sr_bullaccel_{i}" in out.columns
        assert f"sr_bulldecel_{i}" in out.columns
        assert f"sr_bearaccel_{i}" in out.columns
        assert f"sr_beardecel_{i}" in out.columns
    for k in (
        "sr_sum_p", "sr_sum_n", "sr_sum_pf", "sr_sum_nf",
        "sr_strict_bull_6", "sr_strict_bull_5", "sr_strict_bull_4",
        "sr_strict_bear_6", "sr_strict_bear_5", "sr_strict_bear_4",
        "sr_loose_bull_6", "sr_loose_bull_5", "sr_loose_bull_4",
        "sr_loose_bear_6", "sr_loose_bear_5", "sr_loose_bear_4",
        "sr_strict_signed", "sr_loose_signed", "sr_strictness_gap",
    ):
        assert k in out.columns, f"Missing {k}"


def test_output_schema_n5_config_a(synthetic_intraday_small):
    out = compute_squeeze_rotation_multi_tf(synthetic_intraday_small, tf_list=TF_LIST_0DTE)
    assert out.shape[1] == 55
    # Slot 5 (the 6th slot) should be all-NaN since N==5.
    assert out["sr_hist_5"].isna().all()
    assert out["sr_state_5"].isna().all()
    assert out["sr_bullaccel_5"].isna().all()
    assert out["sr_bulldecel_5"].isna().all()
    assert out["sr_bearaccel_5"].isna().all()
    assert out["sr_beardecel_5"].isna().all()


def test_dtypes_are_float32(synthetic_daily):
    out = compute_squeeze_rotation_multi_tf(synthetic_daily, tf_list=TF_LIST_SLEEVE_A)
    for c in out.columns:
        assert out[c].dtype == np.float32, f"{c} dtype={out[c].dtype}"


def test_index_matches_input(synthetic_daily):
    out = compute_squeeze_rotation_multi_tf(synthetic_daily, tf_list=TF_LIST_SLEEVE_A)
    pd.testing.assert_index_equal(out.index, synthetic_daily.index)


# ---------------------------------------------------------------------------
# Math correctness — state classification
# ---------------------------------------------------------------------------
def test_state_codes_are_in_0_3_range(synthetic_daily):
    out = compute_squeeze_rotation_multi_tf(synthetic_daily, tf_list=TF_LIST_SLEEVE_A)
    for i in range(6):
        codes = out[f"sr_state_{i}"].dropna().unique()
        assert set(codes).issubset({0.0, 1.0, 2.0, 3.0}), \
            f"sr_state_{i} has unexpected codes: {codes}"


def test_state_bools_mutually_exclusive_per_tf(synthetic_daily):
    """For each TF i, exactly one of bullaccel/bulldecel/bearaccel/beardecel is 1
    at every bar where the state code is valid."""
    out = compute_squeeze_rotation_multi_tf(synthetic_daily, tf_list=TF_LIST_SLEEVE_A)
    for i in range(6):
        cols = [f"sr_bullaccel_{i}", f"sr_bulldecel_{i}",
                f"sr_bearaccel_{i}", f"sr_beardecel_{i}"]
        valid = out[f"sr_state_{i}"].notna()
        s = out.loc[valid, cols].sum(axis=1)
        # Each TF, where state is not NaN, exactly one bool must fire.
        assert (s == 1).all(), \
            f"TF {i}: rows with non-unique state-bool: {s.value_counts()}"


def test_aggregate_ranges_n6(synthetic_daily):
    out = compute_squeeze_rotation_multi_tf(synthetic_daily, tf_list=TF_LIST_SLEEVE_A)
    for col, lo, hi in (
        ("sr_sum_p", 0, 6),
        ("sr_sum_pf", 0, 6),
        ("sr_sum_n", -6, 0),
        ("sr_sum_nf", -6, 0),
        ("sr_strict_signed", -6, 6),
        ("sr_loose_signed", -6, 6),
    ):
        v = out[col].to_numpy()
        assert v.min() >= lo and v.max() <= hi, \
            f"{col} range [{v.min()}, {v.max()}] violates [{lo}, {hi}]"


def test_aggregate_ranges_n5(synthetic_intraday_small):
    out = compute_squeeze_rotation_multi_tf(synthetic_intraday_small, tf_list=TF_LIST_0DTE)
    for col, lo, hi in (
        ("sr_sum_p", 0, 5),
        ("sr_sum_pf", 0, 5),
        ("sr_sum_n", -5, 0),
        ("sr_sum_nf", -5, 0),
    ):
        v = out[col].to_numpy()
        assert v.min() >= lo and v.max() <= hi, \
            f"{col} range [{v.min()}, {v.max()}] violates [{lo}, {hi}]"


def test_strict_signed_equals_sum_pf_plus_sum_nf(synthetic_daily):
    out = compute_squeeze_rotation_multi_tf(synthetic_daily, tf_list=TF_LIST_SLEEVE_A)
    expected = (out["sr_sum_pf"] + out["sr_sum_nf"]).astype("float32")
    pd.testing.assert_series_equal(out["sr_strict_signed"], expected, check_names=False)


def test_loose_signed_equals_sum_p_plus_sum_n(synthetic_daily):
    out = compute_squeeze_rotation_multi_tf(synthetic_daily, tf_list=TF_LIST_SLEEVE_A)
    expected = (out["sr_sum_p"] + out["sr_sum_n"]).astype("float32")
    pd.testing.assert_series_equal(out["sr_loose_signed"], expected, check_names=False)


def test_strictness_gap_non_negative(synthetic_daily):
    """sumP >= sumPF always (the strict bullish set is a subset of loose bullish)."""
    out = compute_squeeze_rotation_multi_tf(synthetic_daily, tf_list=TF_LIST_SLEEVE_A)
    assert (out["sr_strictness_gap"] >= 0).all()


def test_strict_bull_implies_loose_bull(synthetic_daily):
    """A bar at strict_bull_6 must also be at loose_bull_6 (strict ⊆ loose)."""
    out = compute_squeeze_rotation_multi_tf(synthetic_daily, tf_list=TF_LIST_SLEEVE_A)
    # If sumPF == 6 then every TF is state==3, which is also in sumP (state==3 OR 0).
    # So sumP must also be >= 6, meaning loose_bull_6 fires.
    mask = out["sr_strict_bull_6"] == 1
    if mask.any():
        assert (out.loc[mask, "sr_loose_bull_6"] == 1).all()


# ---------------------------------------------------------------------------
# Cross-validation with Squeeze Ultra TTM histogram
# ---------------------------------------------------------------------------
def test_per_tf_hist_matches_inertia_of_deviation_at_base(synthetic_daily):
    """For Sleeve A config, slot 5 is DAY. With the 2026-05-12 leak-free
    helper fix, the broadcasted hist at bar t equals the directly-computed
    Inertia-of-deviation at bar t-1 (most-recent-completed-period semantic)."""
    out = compute_squeeze_rotation_multi_tf(synthetic_daily, tf_list=TF_LIST_SLEEVE_A)

    # Compute the reference directly on daily bars (same formula).
    length = DEFAULT_LENGTH
    high = synthetic_daily["high"]
    low = synthetic_daily["low"]
    close = synthetic_daily["close"]
    hh = high.rolling(length, min_periods=length).max()
    ll = low.rolling(length, min_periods=length).min()
    donchian_mid = (hh + ll) / 2.0
    ema_mid = ema(close, length)
    midpoint_avg = (donchian_mid + ema_mid) / 2.0
    delta = close - midpoint_avg
    ref_hist = linreg_endpoint(delta, length).astype("float64").shift(1)

    got = out["sr_hist_5"].astype("float64")
    diff = (got - ref_hist).dropna()
    # Tolerate float32 round-trip.
    assert (diff.abs() < 1e-4).iloc[20:].all(), (
        f"Direct(lag-1) vs broadcasted DAY hist max diff = {diff.abs().max():.6g}"
    )


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------
def test_raises_on_bad_tf_list_length(synthetic_daily):
    with pytest.raises(ValueError):
        compute_squeeze_rotation_multi_tf(synthetic_daily, tf_list=["1D"])
    with pytest.raises(ValueError):
        compute_squeeze_rotation_multi_tf(synthetic_daily, tf_list=["1D"] * 7)


def test_raises_on_missing_close():
    idx = pd.date_range("2024-01-02", periods=100, freq="1D")
    df = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0}, index=idx)
    with pytest.raises(ValueError):
        compute_squeeze_rotation_multi_tf(df)


def test_raises_on_non_datetime_index():
    df = pd.DataFrame({"close": np.linspace(100, 110, 100)}, index=range(100))
    with pytest.raises(TypeError):
        compute_squeeze_rotation_multi_tf(df)


def test_warmup_period_no_premature_bucket_fires(synthetic_daily):
    """Bucket fires require all-N slots to be valid (have hEst), so they
    cannot fire during the warmup."""
    out = compute_squeeze_rotation_multi_tf(synthetic_daily, tf_list=TF_LIST_SLEEVE_A)
    # The slowest TF needs the most warmup; for DAY on daily data it's
    # length+1 = 21 bars. Before that the DAY hist is NaN, so no bucket
    # should fire.
    head = out.iloc[:20]
    for col in (
        "sr_strict_bull_6", "sr_strict_bear_6",
        "sr_loose_bull_6", "sr_loose_bear_6",
    ):
        assert (head[col] == 0).all(), \
            f"Premature bucket fire in {col} during warmup"
