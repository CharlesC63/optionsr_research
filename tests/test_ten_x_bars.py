"""Tests for 10x Bars."""
import numpy as np
import pandas as pd
import pytest

from optionsr_research.indicators import ten_x_bars as tx
from optionsr_research.indicators import ready_aim_fire as raf
from optionsr_research.indicators._helpers import compute_dmi_adx


@pytest.fixture
def trend_bars():
    """Synthetic regime: clear up trend then sideways then down trend."""
    n = 500
    rng = np.random.default_rng(11)
    seg = n // 3
    up = np.linspace(100, 130, seg)
    flat = 130 + rng.normal(0, 0.3, seg)
    dn = np.linspace(130, 95, n - 2 * seg)
    close = np.concatenate([up, flat, dn]) + rng.normal(0, 0.2, n)
    high = close + np.abs(rng.normal(0.4, 0.15, n))
    low = close - np.abs(rng.normal(0.4, 0.15, n))
    volume = rng.lognormal(mean=10, sigma=0.5, size=n)
    return pd.DataFrame(
        {"high": high, "low": low, "close": close, "volume": volume},
        index=pd.date_range("2025-01-01", periods=n, freq="5min"),
    )


def test_columns_and_shape(trend_bars):
    out = tx.compute(trend_bars)
    assert len(out) == len(trend_bars)
    expected = set(tx.PRIMARY_FEATURES + tx.DIAGNOSTIC_FEATURES)
    assert expected.issubset(set(out.columns))


def test_signal_trinary(trend_bars):
    out = tx.compute(trend_bars)
    vals = set(out["signal"].dropna().unique().tolist())
    assert vals.issubset({-1.0, 0.0, 1.0})
    # All three states must appear on a regime fixture
    assert vals == {-1.0, 0.0, 1.0}


def test_signal_logic_matches_dmi(trend_bars):
    """signal MUST equal: +1 if plus_di>minus_di and adx>20; -1 reverse; else 0."""
    out = tx.compute(trend_bars)
    plus, minus, adx = compute_dmi_adx(
        trend_bars["high"], trend_bars["low"], trend_bars["close"], 14
    )
    long_state = (plus > minus) & (adx > 20)
    short_state = (minus > plus) & (adx > 20)
    expected = pd.Series(
        np.select([long_state, short_state], [1.0, -1.0], default=0.0),
        index=trend_bars.index,
    )
    expected = expected.where(adx.notna(), 0.0)
    pd.testing.assert_series_equal(
        out["signal"].astype(float), expected, check_names=False, check_dtype=False
    )


def test_adx_matches_raf(trend_bars):
    """Cross-validation: 10x ADX must equal RAF ADX (both float32 with same source helper)."""
    raf_out = raf.compute(trend_bars)
    tx_out = tx.compute(trend_bars)
    mask = raf_out["adx_value"].notna() & tx_out["adx"].notna()
    diff = (raf_out["adx_value"][mask].astype(float) - tx_out["adx"][mask].astype(float)).abs().max()
    assert diff < 1e-5, f"10x-RAF ADX mismatch (max diff {diff})"


def test_vol_strength_gated_zero_on_neutral(trend_bars):
    """vol_strength_gated must be 0 wherever signal == 0."""
    out = tx.compute(trend_bars)
    neutral = out["signal"] == 0
    assert (out.loc[neutral, "vol_strength_gated"] == 0).all()


def test_vol_strength_gated_subset_of_ungated(trend_bars):
    out = tx.compute(trend_bars)
    # gated bars must always be a subset of ungated
    gated = out["vol_strength_gated"] == 1
    ungated = out["vol_strength"] == 1
    assert (gated <= ungated).all()


def test_entry_bars_only_on_transition(trend_bars):
    out = tx.compute(trend_bars)
    sig = out["signal"]
    long_entry = out["long_entry_bar"].astype(bool)
    # On long_entry_bar: signal==1 AND prev signal != 1
    assert (sig[long_entry] == 1).all()
    assert (sig.shift(1)[long_entry] != 1).all()
    short_entry = out["short_entry_bar"].astype(bool)
    assert (sig[short_entry] == -1).all()
    assert (sig.shift(1)[short_entry] != -1).all()
    # And entries must fire at least once per direction
    assert long_entry.sum() > 0
    assert short_entry.sum() > 0


def test_run_length_resets_on_flip(trend_bars):
    out = tx.compute(trend_bars)
    sig = out["signal"]
    runs = out["current_trend_run_length"]
    # On a flip bar (signal differs from prev), run_length must be 0
    flip = (sig != sig.shift(1)) & sig.shift(1).notna()
    # First bar is always a flip from NaN; skip it
    flip.iloc[0] = False
    assert (runs[flip] == 0).all()
    # Inside a constant block, run_length must increase by 1 each bar
    non_flip = ~flip & sig.shift(1).notna()
    diffs = runs.diff()[non_flip].iloc[1:]
    assert (diffs == 1).all()


def test_signal_valid_warmup(trend_bars):
    out = tx.compute(trend_bars)
    # First ~14 bars must be invalid (ADX warmup)
    assert (out["signal_valid"].iloc[:14] == 0).all()
    # Eventually valid
    assert out["signal_valid"].iloc[-1] == 1


def test_no_volume_input():
    """Robustness: works without a volume column."""
    n = 80
    rng = np.random.default_rng(1)
    close = 100 + rng.normal(0, 1, n).cumsum() * 0.1
    df = pd.DataFrame(
        {"high": close + 0.5, "low": close - 0.5, "close": close},
        index=pd.date_range("2025-01-01", periods=n, freq="5min"),
    )
    out = tx.compute(df)
    assert len(out) == n
    # p_vol/vol_strength should be all-NaN / all-zero respectively
    assert out["p_vol"].isna().all()
    assert (out["vol_strength"] == 0).all()
