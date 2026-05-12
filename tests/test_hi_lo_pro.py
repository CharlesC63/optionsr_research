"""Tests for Hi/Lo Pro (full rewrite)."""
import numpy as np
import pandas as pd
import pytest

from optionsr_research.indicators import hi_lo_pro as hlp


@pytest.fixture
def sine_bars():
    n = 400
    rng = np.random.default_rng(31)
    t = np.arange(n)
    close = 100 + 20 * np.sin(2 * np.pi * t / 80) + rng.normal(0, 0.3, n)
    high = close + np.abs(rng.normal(0.5, 0.15, n))
    low = close - np.abs(rng.normal(0.5, 0.15, n))
    return pd.DataFrame(
        {"high": high, "low": low, "close": close},
        index=pd.date_range("2025-01-01", periods=n, freq="D"),
    )


def test_columns_and_shape(sine_bars):
    out = hlp.compute(sine_bars, bar_freq="day")
    assert len(out) == len(sine_bars)
    assert len(hlp.PRIMARY_FEATURES) == 28
    for col in hlp.PRIMARY_FEATURES:
        assert col in out.columns


def test_p1_switches_by_freq(sine_bars):
    assert hlp.compute(sine_bars, bar_freq="5m")["p1_used"].iloc[-1] == 55
    assert hlp.compute(sine_bars, bar_freq="day")["p1_used"].iloc[-1] == 100
    assert hlp.compute(sine_bars, bar_freq="week")["p1_used"].iloc[-1] == 50


def test_freq_regime_encoding(sine_bars):
    assert hlp.compute(sine_bars, bar_freq="5m")["freq_regime"].iloc[-1] == 0
    assert hlp.compute(sine_bars, bar_freq="day")["freq_regime"].iloc[-1] == 1
    assert hlp.compute(sine_bars, bar_freq="week")["freq_regime"].iloc[-1] == 2


def test_thresholds_match_locked_tables():
    """The OB/OS arrays must match the locked spec verbatim."""
    assert hlp.HILOPRO_PARAMS["intraday"]["P1"] == 55
    assert hlp.HILOPRO_PARAMS["intraday"]["OB"] == [54, 60, 64, 69, 73, 49, 45, 38, 34, 30]
    assert hlp.HILOPRO_PARAMS["intraday"]["OS"] == [66, 61, 46, 36, 31, 71, 40, 75, 51, 55]
    assert hlp.HILOPRO_PARAMS["daily"]["P1"] == 100
    assert hlp.HILOPRO_PARAMS["daily"]["OB"] == [47, 58, 62, 64, 70, 45, 43, 38, 35, 31]
    assert hlp.HILOPRO_PARAMS["daily"]["OS"] == [66, 62, 54, 46, 40, 69, 36, 75, 48, 52]
    assert hlp.HILOPRO_PARAMS["aboveday"]["P1"] == 50
    assert hlp.HILOPRO_PARAMS["aboveday"]["OB"] == [59, 54, 64, 70, 75, 47, 43, 39, 34, 29]
    assert hlp.HILOPRO_PARAMS["aboveday"]["OS"] == [72, 61, 51, 25, 30, 66, 36, 75, 40, 56]


def test_cross_event_only_on_crossing_bar(sine_bars):
    out = hlp.compute(sine_bars, bar_freq="day")
    d = out["slow_d"]
    d_prev = d.shift(1)
    OS = hlp.HILOPRO_PARAMS["daily"]["OS"]
    # up_signal_1 must fire only when d_prev <= OS[0] AND d > OS[0]
    expected = ((d_prev <= OS[0]) & (d > OS[0])).fillna(False)
    assert (out["up_signal_1"].astype(bool) == expected).all()


def test_no_double_fire_when_above_threshold(sine_bars):
    """If slow_d stays above OS_i for multiple consecutive bars, up_signal_i fires once."""
    out = hlp.compute(sine_bars, bar_freq="day")
    # Find a run where up_signal_1 == 1
    fires = out["up_signal_1"].astype(bool)
    if fires.sum() > 0:
        # All fires must be the first bar above OS[0]
        OS0 = hlp.HILOPRO_PARAMS["daily"]["OS"][0]
        d = out["slow_d"]
        d_prev = d.shift(1)
        # On any fire bar, prev must be <= OS0
        fire_idxs = fires[fires].index
        assert (d_prev.loc[fire_idxs] <= OS0).all()


def test_net_signal_bounds(sine_bars):
    out = hlp.compute(sine_bars, bar_freq="day")
    assert out["net_signal"].between(-10, 10).all()


def test_major_aggregates(sine_bars):
    out = hlp.compute(sine_bars, bar_freq="day")
    expected_major = (
        out["up_signal_1"].astype(bool)
        | out["up_signal_6"].astype(bool)
        | out["up_signal_8"].astype(bool)
    )
    assert (out["up_signal_any_major"].astype(bool) == expected_major).all()

    expected_red = (
        out["down_signal_6"].astype(bool)
        | out["down_signal_7"].astype(bool)
        | out["down_signal_8"].astype(bool)
        | out["down_signal_9"].astype(bool)
        | out["down_signal_10"].astype(bool)
    )
    assert (out["down_signal_any_red"].astype(bool) == expected_red).all()


def test_at_least_some_signals_fire_on_sinusoid(sine_bars):
    out = hlp.compute(sine_bars, bar_freq="day")
    # On a clean sinusoid we'd expect many cross events across the 20 channels
    total_ups = sum(out[f"up_signal_{i}"].sum() for i in range(1, 11))
    total_dns = sum(out[f"down_signal_{i}"].sum() for i in range(1, 11))
    assert total_ups > 5
    assert total_dns > 5


def test_slow_d_double_smoothed(sine_bars):
    """slow_d is smoother than slow_k (it's a second EMA on top of FullK)."""
    out = hlp.compute(sine_bars, bar_freq="day")
    # Std-dev of diffs should be smaller for slow_d
    assert out["slow_d"].diff().std() < out["slow_k"].diff().std()
