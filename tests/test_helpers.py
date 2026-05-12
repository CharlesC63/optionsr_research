"""Tests for shared _helpers primitives."""
import numpy as np
import pandas as pd
import pytest

from optionsr_research.indicators._helpers import (
    ema, sma, tema, true_range, wilder_smooth, atr,
    directional_movement, compute_dmi_adx, stochastic_full,
    bollinger_bands, keltner_channels, linreg_endpoint,
    bars_since_band_touch, resample_higher_period,
)


def _ts(values, start="2024-01-02", freq="1D"):
    idx = pd.date_range(start=start, periods=len(values), freq=freq)
    return pd.Series(values, index=idx, dtype="float64")


def test_ema_basic():
    s = _ts([1.0, 2.0, 3.0, 4.0, 5.0])
    e = ema(s, 3)
    # alpha = 2/(3+1) = 0.5
    # ewm warmup: first valid is index 2 (min_periods=3)
    assert pd.isna(e.iloc[0])
    assert pd.isna(e.iloc[1])
    # Seeded recursively: x0=1, x1=0.5*2+0.5*1=1.5, x2=0.5*3+0.5*1.5=2.25
    np.testing.assert_allclose(e.iloc[2], 2.25)


def test_sma_basic():
    s = _ts([1.0, 2.0, 3.0, 4.0, 5.0])
    out = sma(s, 3)
    np.testing.assert_allclose(out.iloc[2], 2.0)
    np.testing.assert_allclose(out.iloc[4], 4.0)


def test_tema_returns_series():
    s = _ts(np.arange(1, 31, dtype=float))
    t = tema(s, 5)
    # On a linear ramp, TEMA collapses to ~current value (no lag).
    assert not t.dropna().empty
    # For deep enough warmup, TEMA on a linear series should equal the value itself.
    assert abs(t.iloc[-1] - s.iloc[-1]) < 0.1


def test_true_range():
    high = _ts([10, 11, 12])
    low = _ts([9, 10, 11])
    close = _ts([9.5, 10.5, 11.5])
    tr = true_range(high, low, close)
    # First bar: TR = high - low = 1
    np.testing.assert_allclose(tr.iloc[0], 1.0)
    # Second: max(11-10, |11-9.5|, |10-9.5|) = max(1, 1.5, 0.5) = 1.5
    np.testing.assert_allclose(tr.iloc[1], 1.5)


def test_wilder_smooth_basic():
    s = _ts([1.0] * 20)
    out = wilder_smooth(s, 14)
    # Constant input -> constant output once warmed up.
    np.testing.assert_allclose(out.iloc[-1], 1.0)


def test_compute_dmi_adx_shapes():
    n = 50
    rng = np.random.default_rng(42)
    closes = 100 + np.cumsum(rng.normal(0, 1, n))
    highs = closes + rng.uniform(0.1, 1.0, n)
    lows = closes - rng.uniform(0.1, 1.0, n)
    plus_di, minus_di, adx = compute_dmi_adx(_ts(highs), _ts(lows), _ts(closes), 14)
    # All values bounded between 0 and 100 when defined.
    valid = adx.dropna()
    assert (valid >= 0).all() and (valid <= 100).all()


def test_stochastic_full_bounded():
    n = 30
    close = _ts(np.linspace(10, 20, n))
    high = close + 0.5
    low = close - 0.5
    k, d = stochastic_full(high, low, close, k_period=5, d_period=3, slowing=3)
    valid_k = k.dropna()
    valid_d = d.dropna()
    assert (valid_k >= 0).all() and (valid_k <= 100).all()
    assert (valid_d >= 0).all() and (valid_d <= 100).all()


def test_bollinger_population_std():
    # Population stdev (ddof=0) matches TOS stdev() per 00_stdev.ts.
    s = _ts([1.0, 2.0, 3.0, 4.0, 5.0])
    mid, upper, lower = bollinger_bands(s, length=5, num_dev_up=2.0, num_dev_dn=-2.0)
    # Population stdev of [1,2,3,4,5] = sqrt(2.0) ≈ 1.4142
    np.testing.assert_allclose(mid.iloc[-1], 3.0)
    np.testing.assert_allclose(upper.iloc[-1] - mid.iloc[-1], 2 * np.sqrt(2.0))


def test_keltner_default_sma():
    n = 30
    close = _ts(np.linspace(100, 105, n))
    high = close + 0.5
    low = close - 0.5
    avg, upper, lower = keltner_channels(high, low, close, length=20, factor=1.5)
    valid = avg.dropna()
    assert not valid.empty
    assert (upper.dropna() > avg.dropna()).all()


def test_linreg_endpoint_on_linear_data():
    # Pure linear series: linreg endpoint should equal current observed value.
    s = _ts(np.arange(20, dtype=float))
    out = linreg_endpoint(s, 10)
    # On a linear series with slope=1, last point at index k has value k.
    # Window [k-9..k]: fits exactly, endpoint = k.
    np.testing.assert_allclose(out.iloc[-1], 19.0, atol=1e-9)
    np.testing.assert_allclose(out.iloc[10], 10.0, atol=1e-9)


def test_bars_since_band_touch_basic():
    touched = pd.Series([False, False, True, False, False, True, False])
    out = bars_since_band_touch(touched)
    # Before first touch: 0. Touch bar: 1. Next bar: 2. Then reset to 1 on next touch.
    assert list(out) == [0, 0, 1, 2, 3, 1, 2]


def test_bars_since_band_touch_initial_touch():
    touched = pd.Series([True, False, False])
    out = bars_since_band_touch(touched)
    assert list(out) == [1, 2, 3]


def test_resample_higher_period_daily_to_week():
    # 10 weekdays starting Mon 2024-01-01 -> 2 ISO weeks
    idx = pd.bdate_range("2024-01-01", periods=10)
    df = pd.DataFrame({
        "open": np.arange(10, dtype=float),
        "high": np.arange(10, dtype=float) + 1,
        "low": np.arange(10, dtype=float) - 1,
        "close": np.arange(10, dtype=float) + 0.5,
        "volume": np.ones(10),
    }, index=idx)
    # Default broadcast_lag=1 (leak-free): period 1 bars should map to <NA>.
    resampled, period_idx = resample_higher_period(df, "WEEK")
    assert len(resampled) >= 2
    # First-period bars carry <NA> under the leak-free default.
    assert pd.isna(period_idx.iloc[0])
    # Some later bars should have a valid completed-period id.
    assert period_idx.dropna().min() == 1

    # broadcast_lag=0 restores the legacy (leaky) sequential mapping.
    resampled_raw, raw_idx = resample_higher_period(df, "WEEK", broadcast_lag=0)
    assert raw_idx.iloc[0] == 1
    assert raw_idx.iloc[-1] >= 1
    # Volume summed per week (under the same aggregation)
    assert resampled_raw["volume"].iloc[0] == 5 or resampled_raw["volume"].iloc[-1] >= 5


def test_resample_higher_period_unknown_period_raises():
    idx = pd.bdate_range("2024-01-01", periods=5)
    df = pd.DataFrame({"open": [1.0]*5, "high": [1.0]*5, "low": [1.0]*5, "close": [1.0]*5}, index=idx)
    with pytest.raises(ValueError):
        resample_higher_period(df, "NOT_A_PERIOD")
