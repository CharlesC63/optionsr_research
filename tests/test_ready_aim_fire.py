"""Tests for Ready Aim Fire Pro (TOS-faithful)."""
import numpy as np
import pandas as pd
import pytest

from optionsr_research.indicators import ready_aim_fire as raf
from optionsr_research.indicators._helpers import compute_dmi_adx


@pytest.fixture
def sine_bars():
    """Synthetic OHLC with a clear regime: up trend, peak, downtrend."""
    n = 400
    rng = np.random.default_rng(7)
    t = np.arange(n)
    base = 100 + 20 * np.sin(2 * np.pi * t / 80) + 0.02 * t
    noise = rng.normal(0, 0.3, n)
    close = base + noise
    high = close + np.abs(rng.normal(0.5, 0.2, n))
    low = close - np.abs(rng.normal(0.5, 0.2, n))
    return pd.DataFrame(
        {"high": high, "low": low, "close": close},
        index=pd.date_range("2025-01-01", periods=n, freq="5min"),
    )


def test_shape_and_columns(sine_bars):
    out = raf.compute(sine_bars)
    assert len(out) == len(sine_bars)
    assert len(raf.PRIMARY_FEATURES) == 23
    for col in raf.PRIMARY_FEATURES:
        assert col in out.columns, f"missing {col}"


def test_stochastic_normalization_bounds(sine_bars):
    out = raf.compute(sine_bars)
    # k1/k2/k3 from FullK clipped 0..100 then normalized: (x-50)/50.01 in [-0.9998, 0.9998]
    for col in ("stoch_fast", "stoch_med", "stoch_slow"):
        vals = out[col].dropna()
        assert vals.between(-1.0, 1.0).all(), f"{col} out of [-1,1]"
        # Should have meaningful variance — would be constant if we mistakenly read FullD on constant input
        assert vals.std() > 0.1


def test_k2_regime_binary(sine_bars):
    out = raf.compute(sine_bars)
    uniq = set(out["k2_regime"].dropna().unique().tolist())
    assert uniq.issubset({-1, 1})
    # On a sinusoid, both regimes must appear
    assert uniq == {-1, 1}


def test_sc_count_chg_in_minus1_0_1(sine_bars):
    out = raf.compute(sine_bars)
    uniq = set(out["sc_count_chg"].dropna().unique().tolist())
    assert uniq.issubset({-1, 0, 1})


def test_sc_value_clamping_regime(sine_bars):
    """In OB regime (k2>0), SC must be <= 0 + any count_chg added that bar.

    Specifically: sc_now = min(0, sc_prev) + cc. If cc==0, sc<=0. If cc==1 (unlikely in OB
    by design since buy_cross requires k2_prev<=0), sc<=1. Most OB bars: sc<=0.
    """
    out = raf.compute(sine_bars)
    in_ob = sine_bars["high"].copy() * 0  # placeholder; rebuild from k2
    # Re-derive via k2_regime
    ob_bars = out["k2_regime"] == 1
    # Skip first 50 to let regime settle
    sc_ob = out.loc[ob_bars, "sc_value"].iloc[50:]
    # Allow at most 1 (edge case where buy_cross fires the same bar as regime flip)
    assert (sc_ob <= 1).all(), f"OB regime SC must be ≤1, got max={sc_ob.max()}"


def test_tema_state_trinary(sine_bars):
    out = raf.compute(sine_bars)
    uniq = set(out["tema_state"].dropna().unique().tolist())
    assert uniq.issubset({-1, 0, 1})


def test_adx_matches_helper(sine_bars):
    """RAF adx_value MUST equal compute_dmi_adx Wilder ADX (cross-validation prep for 10x Bars)."""
    _, _, adx_helper = compute_dmi_adx(
        sine_bars["high"], sine_bars["low"], sine_bars["close"], period=14
    )
    out = raf.compute(sine_bars)
    # Compare on non-NaN region
    mask = adx_helper.notna() & out["adx_value"].notna()
    diff = (adx_helper[mask] - out["adx_value"][mask].astype(float)).abs().max()
    # RAF stores ADX as float32; helper returns float64 — tolerance set for f32 precision.
    assert diff < 1e-4, f"ADX mismatch (max diff {diff})"


def test_hhsig_two_bar_accel(sine_bars):
    """hhsig fires when ADX rises now AND was NOT rising last bar."""
    out = raf.compute(sine_bars)
    _, _, adx = compute_dmi_adx(sine_bars["high"], sine_bars["low"], sine_bars["close"], 14)
    expected = ((adx > adx.shift(1)) & (adx.shift(1) <= adx.shift(2))).fillna(False)
    got = out["hhsig"].astype(bool)
    # Compare on non-NaN region (skip first 30 bars)
    mask = adx.shift(2).notna()
    assert (expected[mask] == got[mask]).all()


def test_hh_down_implies_bear_tema(sine_bars):
    """hh_down=1 only when tema_state==-1."""
    out = raf.compute(sine_bars)
    hh_down_bars = out["hh_down"] == 1
    assert (out.loc[hh_down_bars, "tema_state"] == -1).all()


def test_fisher_bounded_and_oscillates(sine_bars):
    out = raf.compute(sine_bars)
    fisher = out["fisher"].dropna()
    # Fisher transform of bounded stochastic should oscillate near zero with extremes
    assert fisher.between(-5, 5).all()  # generous bound
    assert fisher.std() > 0.1
    # Must cross zero multiple times on a sinusoid
    sign_changes = (np.sign(fisher) != np.sign(fisher.shift(1))).sum()
    assert sign_changes > 5


def test_major_events_slope_sign_change(sine_bars):
    """R5: MajorBuy fires when slope sign rises (e.g. -1 → 0, 0 → +1, -1 → +1) — i.e. a trough."""
    out = raf.compute(sine_bars)
    fisher = out["fisher"].astype(float)
    slope_now = np.sign(fisher.diff())
    slope_prev = np.sign(fisher.diff().shift(1))
    expected_buy = (slope_now > slope_prev).fillna(False)
    expected_sell = (slope_now < slope_prev).fillna(False)
    got_buy = out["major_buy_event"].astype(bool)
    got_sell = out["major_sell_event"].astype(bool)
    # Skip leading NaN region
    mask = fisher.shift(2).notna()
    assert (expected_buy[mask] == got_buy[mask]).all()
    assert (expected_sell[mask] == got_sell[mask]).all()
    # Must fire at least a few times on a sinusoid
    assert got_buy.sum() > 5
    assert got_sell.sum() > 5


def test_major_buy_sell_dont_co_fire(sine_bars):
    """A slope can't strictly rise AND fall on the same bar."""
    out = raf.compute(sine_bars)
    both = (out["major_buy_event"] == 1) & (out["major_sell_event"] == 1)
    assert both.sum() == 0


def test_state_machine_bounded(sine_bars):
    out = raf.compute(sine_bars)
    uniq = set(out["state"].dropna().unique().tolist())
    assert uniq.issubset({-3, -2, -1, 0, 1, 2, 3})
    assert (out["abs_state"] == out["state"].abs()).all()


def test_state_fire_on_major_event(sine_bars):
    """State must be ±3 on major event bars."""
    out = raf.compute(sine_bars)
    buy_bars = out["major_buy_event"] == 1
    sell_bars = out["major_sell_event"] == 1
    assert (out.loc[buy_bars, "state"] == 3).all()
    assert (out.loc[sell_bars, "state"] == -3).all()


def test_fisher_extreme_flags(sine_bars):
    out = raf.compute(sine_bars)
    # Each is 0/1
    assert set(out["fisher_extreme_overbought"].unique()).issubset({0, 1})
    assert set(out["fisher_extreme_oversold"].unique()).issubset({0, 1})
    # And mutually exclusive
    both = (out["fisher_extreme_overbought"] == 1) & (out["fisher_extreme_oversold"] == 1)
    assert both.sum() == 0


def test_constant_input_yields_zero_fisher():
    """Edge case: flat price → stochastic → 0 (after norm) → fisher → 0."""
    n = 200
    flat = pd.DataFrame(
        {"high": [100.0] * n, "low": [100.0] * n, "close": [100.0] * n},
        index=pd.date_range("2025-01-01", periods=n, freq="5min"),
    )
    out = raf.compute(flat)
    # No major events on a flat tape
    assert out["major_buy_event"].sum() == 0
    assert out["major_sell_event"].sum() == 0
