"""Tests for EMA Fib Stack (Option C tiered, TOS-faithful)."""
import numpy as np
import pandas as pd
import pytest

from optionsr_research.indicators import ema_fib_stack as efs
from optionsr_research.indicators._helpers import ema


@pytest.fixture
def bull_trend():
    """Strong uptrend — should produce SP=+2 for most of late series."""
    n = 400
    rng = np.random.default_rng(3)
    close = 100 + np.linspace(0, 60, n) + rng.normal(0, 0.3, n)
    high = close + 0.5
    low = close - 0.5
    return pd.DataFrame(
        {"high": high, "low": low, "close": close},
        index=pd.date_range("2025-01-01", periods=n, freq="D"),
    )


@pytest.fixture
def bear_trend():
    n = 400
    rng = np.random.default_rng(4)
    close = 200 - np.linspace(0, 80, n) + rng.normal(0, 0.3, n)
    high = close + 0.5
    low = close - 0.5
    return pd.DataFrame(
        {"high": high, "low": low, "close": close},
        index=pd.date_range("2025-01-01", periods=n, freq="D"),
    )


@pytest.fixture
def post_drawdown_breakout():
    """Drawdown then sharp recovery to new high — should trigger stack_state_unreliable."""
    n = 400
    rng = np.random.default_rng(5)
    # 250 bars of decline, then 150 bars of sharp rebound
    decline = 200 - np.linspace(0, 80, 250)
    rebound = 120 + np.linspace(0, 90, 150)  # ends at 210 — new high
    close = np.concatenate([decline, rebound]) + rng.normal(0, 0.3, n)
    high = close + 0.5
    low = close - 0.5
    return pd.DataFrame(
        {"high": high, "low": low, "close": close},
        index=pd.date_range("2025-01-01", periods=n, freq="D"),
    )


def test_columns_and_shape(bull_trend):
    out = efs.compute(bull_trend)
    assert len(out) == len(bull_trend)
    assert len(efs.PRIMARY_FEATURES) == 14
    for col in efs.PRIMARY_FEATURES:
        assert col in out.columns


def test_full_bull_stack_in_uptrend(bull_trend):
    """After ~120 bars, EMA89 has tracked enough that SP should dominate."""
    out = efs.compute(bull_trend)
    tail = out.iloc[200:]
    sp_pct = tail["sp_state"].mean()
    assert sp_pct > 0.9, f"SP only {sp_pct:.0%} in clear uptrend"
    assert (tail["stack_state_full"] == 2).mean() > 0.9


def test_full_bear_stack_in_downtrend(bear_trend):
    out = efs.compute(bear_trend)
    tail = out.iloc[200:]
    assert tail["sn_state"].mean() > 0.9
    assert (tail["stack_state_full"] == -2).mean() > 0.9


def test_sp_sn_mutually_exclusive(bull_trend, bear_trend):
    for fix in (bull_trend, bear_trend):
        out = efs.compute(fix)
        both = (out["sp_state"] == 1) & (out["sn_state"] == 1)
        assert both.sum() == 0


def test_spw_snw_masked_against_full_stacks(bull_trend, bear_trend):
    for fix in (bull_trend, bear_trend):
        out = efs.compute(fix)
        # SPW=1 must imply SP=0 and SN=0
        spw_bars = out["spw_state"] == 1
        assert (out.loc[spw_bars, "sp_state"] == 0).all()
        assert (out.loc[spw_bars, "sn_state"] == 0).all()
        snw_bars = out["snw_state"] == 1
        assert (out.loc[snw_bars, "sp_state"] == 0).all()
        assert (out.loc[snw_bars, "sn_state"] == 0).all()


def test_stack_state_full_encoding(bull_trend):
    """5-level encoding: +2=SP, +1=SPW, 0=neutral, -1=SNW, -2=SN."""
    out = efs.compute(bull_trend)
    sp = out["sp_state"] == 1
    spw = out["spw_state"] == 1
    sn = out["sn_state"] == 1
    snw = out["snw_state"] == 1
    assert (out.loc[sp, "stack_state_full"] == 2).all()
    assert (out.loc[spw, "stack_state_full"] == 1).all()
    assert (out.loc[sn, "stack_state_full"] == -2).all()
    assert (out.loc[snw, "stack_state_full"] == -1).all()


def test_fast_stack_matches_squeeze_ultra_logic(bull_trend):
    """fast_bull MUST equal EMA8>EMA13>EMA21 from same EMA helper."""
    close = bull_trend["close"].astype(float)
    e8, e13, e21 = ema(close, 8), ema(close, 13), ema(close, 21)
    expected_bull = ((e8 > e13) & (e13 > e21)).fillna(False)
    expected_bear = ((e8 < e13) & (e13 < e21)).fillna(False)
    out = efs.compute(bull_trend)
    assert (out["fast_bull"].astype(bool) == expected_bull).all()
    assert (out["fast_bear"].astype(bool) == expected_bear).all()


def test_rank_correlation_full_bull(bull_trend):
    """In sustained uptrend, rank_correlation_full → +1."""
    out = efs.compute(bull_trend)
    tail = out["rank_correlation_full"].iloc[200:]
    assert (tail >= 0.95).mean() > 0.9


def test_rank_correlation_full_bear(bear_trend):
    out = efs.compute(bear_trend)
    tail = out["rank_correlation_full"].iloc[200:]
    assert (tail <= -0.95).mean() > 0.9


def test_no_close_gt_ema8_requirement(bull_trend):
    """F2: TOS doesn't use close>EMA8 — pure ordering. A bar where close<EMA8 but EMAs
    are stacked must still register SP=1."""
    out = efs.compute(bull_trend)
    close = bull_trend["close"].astype(float)
    e8 = ema(close, 8)
    below_ema8 = close < e8
    # Some bars in uptrend dip below EMA8 momentarily but EMAs remain stacked
    overlap = below_ema8 & (out["sp_state"] == 1)
    assert overlap.sum() > 0, "expected at least some bars where close<EMA8 yet SP=1"


def test_stack_state_unreliable_fires_on_post_drawdown_breakout(post_drawdown_breakout):
    """Caveat flag: bars breaking 21-bar high while full stack is NOT +2."""
    out = efs.compute(post_drawdown_breakout)
    # During the rebound phase (after bar 280), price is breaking new 21-bar highs
    # but EMA89 is still depressed from the decline → stack_state_full < +2 → flag = 1
    rebound_window = out.iloc[280:380]
    assert rebound_window["stack_state_unreliable"].sum() > 5, (
        "expected unreliable flag to fire during post-drawdown breakout"
    )


def test_fast_full_disagree_during_breakout(post_drawdown_breakout):
    """During the rebound, fast stack flips bullish well before full stack does."""
    out = efs.compute(post_drawdown_breakout)
    # In a rebound window, fast=+1 while full<=0 should appear
    rebound = out.iloc[270:330]
    disagree = rebound["fast_full_disagree"].sum()
    assert disagree > 5, f"expected fast/full disagreement during rebound, got {disagree}"


def test_dispersion_sign_matches_regime(bull_trend, bear_trend):
    """ema_dispersion_full = (EMA8 - EMA89)/close. >0 in uptrend, <0 in downtrend."""
    bull_out = efs.compute(bull_trend)
    bear_out = efs.compute(bear_trend)
    assert bull_out["ema_dispersion_full"].iloc[200:].mean() > 0
    assert bear_out["ema_dispersion_full"].iloc[200:].mean() < 0


def test_all_rising_in_uptrend(bull_trend):
    out = efs.compute(bull_trend)
    assert out["all_rising_full"].iloc[200:].mean() > 0.7
    assert out["all_falling_full"].iloc[200:].sum() == 0
