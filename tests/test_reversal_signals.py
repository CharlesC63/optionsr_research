"""Tests for Reversal Signals (HOLB/LOHB rewrite)."""
import numpy as np
import pandas as pd
import pytest

from optionsr_research.indicators import reversal_signals as rs
from optionsr_research.indicators import momentum_continuation as mc


@pytest.fixture
def swing_low_reclaim():
    """Construct a clear swing low followed by reclaim.

    Layout: 60 bars uptrend, then a 30-bar V-bottom, then 50 bars sharp recovery.
    The swing low's high becomes HOLB; the reclaim bar should fire buy_raw.
    """
    n = 140
    rng = np.random.default_rng(21)
    up = np.linspace(100, 120, 60)
    vbottom = np.concatenate([np.linspace(120, 90, 15), np.linspace(90, 105, 15)])
    rec = np.linspace(105, 135, n - 60 - 30)
    close = np.concatenate([up, vbottom, rec]) + rng.normal(0, 0.2, n)
    high = close + np.abs(rng.normal(0.5, 0.15, n))
    low = close - np.abs(rng.normal(0.5, 0.15, n))
    return pd.DataFrame(
        {"high": high, "low": low, "close": close},
        index=pd.date_range("2025-01-01", periods=n, freq="D"),
    )


def test_columns_and_shape(swing_low_reclaim):
    out = rs.compute(swing_low_reclaim)
    assert len(out) == len(swing_low_reclaim)
    assert len(rs.PRIMARY_FEATURES) == 18
    for col in rs.PRIMARY_FEATURES:
        assert col in out.columns


def test_low_bar_marks_21_bar_rolling_low(swing_low_reclaim):
    out = rs.compute(swing_low_reclaim)
    expected_low_min = swing_low_reclaim["low"].rolling(21, min_periods=21).min()
    expected_low_bar = (swing_low_reclaim["low"] == expected_low_min).fillna(False)
    assert (out["low_bar"].astype(bool) == expected_low_bar).all()


def test_holb_latches_high_of_low_bar(swing_low_reclaim):
    """HOLB must equal the high of the most recent low_bar (carry-forward)."""
    out = rs.compute(swing_low_reclaim)
    high = swing_low_reclaim["high"].astype(float)
    low_bar = out["low_bar"].astype(bool)
    expected_holb = high.where(low_bar).ffill()
    mask = expected_holb.notna() & out["holb"].notna()
    diff = (expected_holb[mask] - out["holb"][mask].astype(float)).abs().max()
    assert diff < 1e-5


def test_closed_above_holb_resets_on_low_bar(swing_low_reclaim):
    """Counter must be 0 on every low_bar."""
    out = rs.compute(swing_low_reclaim)
    lb = out["low_bar"].astype(bool)
    assert (out.loc[lb, "closed_above_holb"] == 0).all()


def test_buy_raw_is_0_to_1_transition(swing_low_reclaim):
    out = rs.compute(swing_low_reclaim)
    counter = out["closed_above_holb"]
    expected = ((counter == 1) & (counter.shift(1) == 0)).fillna(False)
    assert (out["buy_raw"].astype(bool) == expected).all()


def test_buy_raw_fires_at_least_once(swing_low_reclaim):
    """Synthetic fixture should produce at least one HOLB reclaim."""
    out = rs.compute(swing_low_reclaim)
    assert out["buy_raw"].sum() > 0


def test_buy_gated_by_pl_window(swing_low_reclaim):
    """buy=1 only when buy_raw=1 AND bars_since_low_break in [1,5]."""
    out = rs.compute(swing_low_reclaim)
    buy_bars = out["buy"] == 1
    if buy_bars.any():
        assert (out.loc[buy_bars, "buy_raw"] == 1).all()
        assert (out.loc[buy_bars, "bars_since_low_break"].between(1, 5)).all()


def test_buy_raw_subset_of_buy_disabled(swing_low_reclaim):
    """buy must always be a subset of buy_raw."""
    out = rs.compute(swing_low_reclaim)
    assert (out["buy"] <= out["buy_raw"]).all()
    assert (out["sell"] <= out["sell_raw"]).all()


def test_ph_pl_counters_match_momentum_continuation(swing_low_reclaim):
    """RS4: PH/PL primitives MUST be identical to Momentum Continuation's."""
    rs_out = rs.compute(swing_low_reclaim)
    mc_out = mc.compute(swing_low_reclaim.assign(volume=1.0e6))
    pd.testing.assert_series_equal(
        rs_out["bars_since_high_break"].astype("int32"),
        mc_out["bars_since_high_break"].astype("int32"),
        check_names=False,
    )
    pd.testing.assert_series_equal(
        rs_out["bars_since_low_break"].astype("int32"),
        mc_out["bars_since_low_break"].astype("int32"),
        check_names=False,
    )


def test_signal_collapses_double_fire():
    """If raw buy and sell fire on same bar (rare), final signal must be 0."""
    n = 80
    rng = np.random.default_rng(0)
    close = 100 + rng.normal(0, 1, n).cumsum() * 0.1
    df = pd.DataFrame({
        "high": close + 0.5, "low": close - 0.5, "close": close,
    }, index=pd.date_range("2025-01-01", periods=n, freq="D"))
    out = rs.compute(df)
    both = (out["buy"] == 1) & (out["sell"] == 1)
    if both.any():
        assert (out.loc[both, "signal"] == 0).all()


def test_close_minus_holb_pct_sign(swing_low_reclaim):
    """During the reclaim phase, close>HOLB → close_minus_holb_pct > 0."""
    out = rs.compute(swing_low_reclaim)
    above = out["closed_above_holb"] >= 1
    # When above, close>HOLB strictly, so pct must be > 0
    pos = out.loc[above, "close_minus_holb_pct"]
    pos = pos.dropna()
    assert (pos > 0).all()
