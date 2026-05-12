"""Tests for Squeeze Ultra TOS-faithful restoration."""
import numpy as np
import pandas as pd
import pytest

from optionsr_research.indicators import squeeze_ultra


def _build_df(close_arr, hl_spread=0.5):
    idx = pd.date_range("2024-01-01", periods=len(close_arr), freq="1D")
    close = pd.Series(close_arr, index=idx, dtype=float)
    return pd.DataFrame({
        "open": close.shift(1).fillna(close.iloc[0]),
        "high": close + hl_spread,
        "low": close - hl_spread,
        "close": close,
        "volume": pd.Series(1_000_000, index=idx, dtype=float),
    })


def test_compute_returns_19_primary_plus_aux():
    df = _build_df(np.linspace(100, 105, 50))
    out = squeeze_ultra.compute(df, bar_freq="day")
    # All required columns present
    for col in squeeze_ultra.PRIMARY_FEATURES:
        assert col in out.columns, f"Missing primary {col}"
    for col in squeeze_ultra.AUXILIARY_FEATURES:
        assert col in out.columns


def test_length_intraday_vs_daily():
    df = _build_df(np.linspace(100, 110, 60))
    out_day = squeeze_ultra.compute(df, bar_freq="day")
    out_5m = squeeze_ultra.compute(df, bar_freq="5m")
    assert (out_day["length_used"] == 21).all()
    assert (out_5m["length_used"] == 13).all()


def test_squeeze_type_bounded():
    df = _build_df(np.linspace(100, 105, 50))
    out = squeeze_ultra.compute(df, bar_freq="day")
    assert out["squeeze_type"].isin([0, 1, 2, 3]).all()


def test_ideal_squeeze_only_long():
    # Synthetic squeeze release: tight range then breakout up
    n = 80
    quiet = np.full(40, 100.0) + np.random.default_rng(7).normal(0, 0.05, 40)
    rally = np.linspace(100, 110, 40)
    closes = np.concatenate([quiet, rally])
    df = _build_df(closes, hl_spread=0.2)
    out = squeeze_ultra.compute(df, bar_freq="day")
    # Ideal squeeze should ONLY be 0 or 1 (binary, long-only)
    assert out["ideal_squeeze"].isin([0, 1]).all()
    # signal == ideal_squeeze (alias)
    assert (out["signal"] == out["ideal_squeeze"]).all()


def test_synthetic_squeeze_release_activates():
    # Build a clear squeeze: low vol then expansion with bullish stack
    np.random.seed(0)
    n = 120
    # Phase 1: low-vol consolidation around 100 (forces BB inside KC)
    quiet = 100 + np.random.normal(0, 0.05, 60)
    # Phase 2: trending up with EMA stack alignment
    trend = np.linspace(100, 110, 60)
    closes = np.concatenate([quiet, trend])
    df = _build_df(closes, hl_spread=0.1)
    out = squeeze_ultra.compute(df, bar_freq="day")
    # At least some bars should report squeeze_type > 0 in the quiet phase.
    quiet_squeeze = out["squeeze_type"].iloc[30:60]
    assert (quiet_squeeze > 0).any(), "Expected some squeeze tier > 0 during low-vol phase"


def test_momentum_color_bounded_and_int8():
    df = _build_df(np.linspace(100, 105, 50))
    out = squeeze_ultra.compute(df, bar_freq="day")
    assert out["momentum_color"].dtype == np.int8
    assert out["momentum_color"].isin([0, 1, 2, 3]).all()


def test_transitions_complement_squeeze_type():
    df = _build_df(np.linspace(100, 110, 80))
    out = squeeze_ultra.compute(df, bar_freq="day")
    # entered_X requires squeeze_type==X this bar AND not X last bar
    sq = out["squeeze_type"]
    prev = sq.shift(1).fillna(0).astype(int)
    expected_entered_mid = ((sq == 2) & (prev != 2)).astype(int)
    assert (out["entered_mid_squeeze"].astype(int) == expected_entered_mid).all()


def test_label_states_complement():
    df = _build_df(np.linspace(100, 105, 50))
    out = squeeze_ultra.compute(df, bar_freq="day")
    # is_squeeze_over == (squeeze_type == 0)
    assert (out["is_squeeze_over"] == (out["squeeze_type"] == 0).astype("int8")).all()


def test_no_invented_short_columns():
    df = _build_df(np.linspace(100, 105, 50))
    out = squeeze_ultra.compute(df, bar_freq="day")
    # Drop the port-invented short branch
    assert "stack_short" not in out.columns
    assert "ideal_short" not in out.columns
    # signal must be {0,1}, not {-1,0,1}
    assert out["signal"].isin([0, 1]).all()
