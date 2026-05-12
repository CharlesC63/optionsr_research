"""Tests for B3 Ensemble (full rewrite)."""
import numpy as np
import pandas as pd
import pytest

from optionsr_research.indicators import b3_ensemble as b3
from optionsr_research.indicators._helpers import ema, sma


@pytest.fixture
def bull_market():
    """Accelerating uptrend — forces macd_hist to remain positive so B3BULL
    fires consistently. On a perfectly linear trend, macd_hist oscillates
    around 0 by design (signal line catches up to MACD line). B3 requires
    accelerating momentum to register a clean bull regime."""
    n = 600
    rng = np.random.default_rng(50)
    # Quadratic acceleration
    close = 100 + 0.0005 * np.arange(n) ** 2 + rng.normal(0, 0.4, n)
    high = close + 0.5
    low = close - 0.5
    return pd.DataFrame(
        {"high": high, "low": low, "close": close},
        index=pd.date_range("2023-01-01", periods=n, freq="D"),
    )


@pytest.fixture
def bear_market():
    n = 600
    rng = np.random.default_rng(51)
    # Accelerating decline
    close = 300 - 0.0005 * np.arange(n) ** 2 + rng.normal(0, 0.4, n)
    high = close + 0.5
    low = close - 0.5
    return pd.DataFrame(
        {"high": high, "low": low, "close": close},
        index=pd.date_range("2023-01-01", periods=n, freq="D"),
    )


def test_columns_and_shape(bull_market):
    out = b3.compute(bull_market)
    assert len(out) == len(bull_market)
    for col in b3.PRIMARY_FEATURES:
        assert col in out.columns


def test_b3_bull_in_uptrend(bull_market):
    out = b3.compute(bull_market)
    # After 250 bars (sma200 warmup + EMA settling), bull regime should dominate
    tail = out.iloc[300:]
    assert tail["b3_bull"].mean() > 0.8, f"only {tail['b3_bull'].mean():.0%} bull"
    assert (tail["signal"] == 1).mean() > 0.8


def test_b3_bear_in_downtrend(bear_market):
    out = b3.compute(bear_market)
    tail = out.iloc[300:]
    assert tail["b3_bear"].mean() > 0.8
    assert (tail["signal"] == -1).mean() > 0.8


def test_b3_bull_bear_mutually_exclusive(bull_market, bear_market):
    for fix in (bull_market, bear_market):
        out = b3.compute(fix)
        both = (out["b3_bull"] == 1) & (out["b3_bear"] == 1)
        assert both.sum() == 0


def test_macd_period_24_52_9(bull_market):
    """BE2: MACD must be (24, 52, 9), not (12, 26, 9)."""
    out = b3.compute(bull_market)
    close = bull_market["close"].astype(float)
    expected_line = ema(close, 24) - ema(close, 52)
    mask = expected_line.notna() & out["macd_line"].notna()
    diff = (expected_line[mask] - out["macd_line"][mask].astype(float)).abs().max()
    assert diff < 1e-3


def test_ema_55_uses_length_55(bull_market):
    """BE3: ema_55 must be EMA(close, 55), not 51."""
    out = b3.compute(bull_market)
    close = bull_market["close"].astype(float)
    expected = ema(close, 55)
    mask = expected.notna() & out["ema_55"].notna()
    rel_err = ((expected[mask] - out["ema_55"][mask].astype(float)).abs() / expected[mask].abs()).max()
    assert rel_err < 1e-5
    # Confirm NOT 51
    expected_51 = ema(close, 51)
    rel_err_51 = ((expected_51[mask] - out["ema_55"][mask].astype(float)).abs() / expected_51[mask].abs()).max()
    assert rel_err_51 > 1e-4, "ema_55 must not equal EMA(close, 51)"


def test_sp_conditions_imply_b3_bull_when_macd_pos(bull_market):
    """All 7 SP sub-conditions + macd_hist>0 must yield b3_bull=1."""
    out = b3.compute(bull_market)
    all_sp = (
        (out["sp_ema5_gt_ema8"] == 1)
        & (out["sp_ema8_gt_ema21"] == 1)
        & (out["sp_ema8_gt_sma200"] == 1)
        & (out["sp_ema21_gt_ema34"] == 1)
        & (out["sp_ema21_gt_sma50"] == 1)
        & (out["sp_close_gt_sma50"] == 1)
        & (out["sp_close_gt_sma200"] == 1)
        & (out["sma50_slope_up"] == 1)
        & (out["macd_hist"] > 0)
    )
    # On bars where all conditions hold, b3_bull must be 1
    assert (out.loc[all_sp, "b3_bull"] == 1).all()


def test_b3_sqz_features_are_distinct(bull_market):
    """BE4: 5 b3_* features exposed including b3_bull/b3_bear ungated + 3 sqz variants."""
    out = b3.compute(bull_market)
    expected = {"b3_bull", "b3_bear", "b3_bull_squeezed", "b3_bear_squeezed", "b3_sqz_active"}
    assert expected.issubset(set(out.columns))
    # b3_bull_squeezed must be subset of b3_bull
    assert (out["b3_bull_squeezed"] <= out["b3_bull"]).all()
    assert (out["b3_bear_squeezed"] <= out["b3_bear"]).all()
    # b3_sqz_active equals big3_squeeze_on
    assert (out["b3_sqz_active"] == out["big3_squeeze_on"]).all()


def test_big3_squeeze_val_definition(bull_market):
    """big3_squeeze_val = BB(20,2.0).upper - KC(20,1.75).upper."""
    out = b3.compute(bull_market)
    expected = out["bb_upper_20_2"].astype(float) - out["kc_upper_20_175"].astype(float)
    diff = (expected - out["big3_squeeze_val"].astype(float)).abs().max()
    assert diff < 1e-3


def test_transition_flags(bull_market):
    out = b3.compute(bull_market)
    # b3_bull_entry fires only when signal==1 AND prev signal != 1
    sig = out["signal"]
    expected_entry = ((sig == 1) & (sig.shift(1) != 1)).fillna(False)
    assert (out["b3_bull_entry"].astype(bool) == expected_entry).all()


def test_run_length_resets_on_flip(bull_market):
    out = b3.compute(bull_market)
    sig = out["signal"]
    flip = (sig != sig.shift(1)) & sig.shift(1).notna()
    # On a flip bar, run_length must be 0
    flip.iloc[0] = False
    runs = out["b3_current_run_length"]
    assert (runs[flip] == 0).all()


def test_signed_run_length_sign_matches_signal(bull_market):
    out = b3.compute(bull_market)
    sig = out["signal"].astype(int)
    runs = out["b3_current_run_length"].astype(int)
    # signed = run * sign(signal)
    expected = runs * sig
    assert (out["b3_signed_run_length"].astype(int) == expected).all()


def test_slope_pct_continuous_in_uptrend(bull_market):
    out = b3.compute(bull_market)
    tail = out["sma50_slope_pct"].iloc[300:].dropna()
    # In sustained uptrend, slope_pct > 0
    assert (tail > 0).mean() > 0.95


def test_no_macd_12_26_default():
    """Sanity: directly verify the module's constants are NOT (12,26,9)."""
    assert b3.MACD_FAST == 24
    assert b3.MACD_SLOW == 52
    assert b3.MACD_SIGNAL_PERIOD == 9
