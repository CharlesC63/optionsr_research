"""Tests for Bucket A Pilot 1 baseline module.

These six tests cover hard-gate composition, each variant trigger, no-look-ahead
forward-return wiring, and graceful empty-result behaviour.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from optionsr_research.buckets.bucket_a.pilot_1_baseline import (  # noqa: E402
    ORATS_27_TICKERS,
    attach_forward_returns,
    cohort_label,
    compute_cell_metrics,
    hard_gate,
    load_close_panel,
    triple_barrier_hit,
    variant_a_trigger,
    variant_b_trigger,
    variant_c_trigger,
    variant_d_trigger,
)


def _synthetic_panel(n: int = 30, ticker: str = "TST") -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=n)
    base = pd.DataFrame({
        "ticker": ticker,
        "date": dates,
        "close": np.linspace(100.0, 110.0, n),
        "high": np.linspace(101.0, 111.0, n),
        "low": np.linspace(99.0, 109.0, n),
        "open": np.linspace(100.0, 110.0, n),
        "b3__ema_8": np.linspace(99.5, 110.0, n),
        "b3__ema_21": np.linspace(98.0, 109.0, n),
        "b3__ema_34": np.linspace(97.0, 108.0, n),
        "b3__ema_55": np.linspace(95.0, 106.0, n),
        "ema_89_derived": np.linspace(93.0, 104.0, n),
        "atr_21_derived": np.full(n, 2.0),
        "regime_bucket_a_gate": np.ones(n, dtype=bool),
        "sqz_u__squeeze_type": np.zeros(n, dtype=int),
        "sqz_u__is_squeeze_over": np.zeros(n, dtype=int),
        "sqz_u__entered_mid_squeeze": np.zeros(n, dtype=int),
        "sqz_u__entered_high_squeeze": np.zeros(n, dtype=int),
        "sqz_u__momentum_increasing": np.zeros(n, dtype=int),
        "ten_x__signal": np.zeros(n, dtype=int),
        "momcont__signal": np.zeros(n, dtype=int),
        "regime_vol_level": ["mid"] * n,
        "regime_trajectory": ["up"] * n,
        "regime_trend": ["bull"] * n,
    })
    return base


def test_hard_gate_requires_all_four_conditions():
    """Hard gate flips false if any of the four locked conditions is false."""
    df = _synthetic_panel(n=10)
    df["sqz_u__squeeze_type"] = 3
    # Should be true on all rows when ema stack + zone + regime + squeeze all hold
    assert hard_gate(df).all()

    # Knock out EMA stack
    df_bad = df.copy()
    df_bad.loc[5, "b3__ema_8"] = 50.0  # below ema_21
    g = hard_gate(df_bad)
    assert not g.loc[5]
    # Knock out keltner zone
    df_bad = df.copy()
    df_bad.loc[6, "close"] = 1000.0
    assert not hard_gate(df_bad).loc[6]
    # Knock out regime
    df_bad = df.copy()
    df_bad.loc[7, "regime_bucket_a_gate"] = False
    assert not hard_gate(df_bad).loc[7]
    # Knock out squeeze
    df_bad = df.copy()
    df_bad.loc[8, "sqz_u__is_squeeze_over"] = 1
    assert not hard_gate(df_bad).loc[8]


def test_variant_a_fires_on_entered_mid_or_high():
    df = _synthetic_panel(n=10)
    df.loc[3, "sqz_u__entered_mid_squeeze"] = 1
    df.loc[7, "sqz_u__entered_high_squeeze"] = 1
    a = variant_a_trigger(df)
    assert a.loc[3]
    assert a.loc[7]
    assert a.sum() == 2


def test_variant_b_requires_n_consecutive_bars_and_momentum():
    df = _synthetic_panel(n=15)
    # squeeze_type >= 2 on bars 4..14 (11 bars)
    df.loc[4:14, "sqz_u__squeeze_type"] = 3
    df.loc[4:14, "sqz_u__momentum_increasing"] = 1
    b3 = variant_b_trigger(df, n_bars=3)
    # First fire should be at bar index 4 + (3 - 1) = 6
    assert not b3.loc[5]
    assert b3.loc[6]
    b5 = variant_b_trigger(df, n_bars=5)
    assert not b5.loc[7]
    assert b5.loc[8]


def test_variant_c_dip_below_then_close_above():
    df = _synthetic_panel(n=15)
    # Make close < ema_21 at bar 5
    df.loc[5, "close"] = df.loc[5, "b3__ema_21"] - 1.0
    # And close > ema_21 at bar 6 (was already true via linspace)
    df.loc[6, "close"] = df.loc[6, "b3__ema_21"] + 1.0
    c = variant_c_trigger(df)
    assert c.loc[6]
    # bar 0 (no history) should be False
    assert not c.loc[0]


def test_no_lookahead_in_forward_returns():
    """fwd_ret_h must equal close[t+h]/close[t]-1 with NO trailing peeks."""
    df = _synthetic_panel(n=12)
    df2 = attach_forward_returns(df, horizons=[3])
    # Manual check on bar 0: close[3]/close[0]-1
    c0 = df["close"].iloc[0]
    c3 = df["close"].iloc[3]
    expected = c3 / c0 - 1.0
    assert np.isclose(df2["fwd_ret_3"].iloc[0], expected)
    # Last 3 rows must be NaN (no future close)
    assert df2["fwd_ret_3"].iloc[-1] != df2["fwd_ret_3"].iloc[-1]  # NaN
    assert df2["fwd_ret_3"].iloc[-3:].isna().all()


def test_empty_signal_returns_nan_metrics_not_crash():
    df = _synthetic_panel(n=20)
    df2 = attach_forward_returns(df, horizons=[5])
    in_setup = pd.Series(False, index=df2.index)  # zero signals
    tb = triple_barrier_hit(df2, h=5)
    out = compute_cell_metrics(df2, in_setup, h=5, triple_barrier_df=tb)
    assert out["trade_count"] == 0
    assert np.isnan(out["win_rate"])
    assert np.isnan(out["sharpe"])
    assert np.isnan(out["path_ic"])


def test_variant_d_requires_a_or_b_and_confirmation():
    df = _synthetic_panel(n=15)
    # Set up A trigger on bar 5
    df.loc[5, "sqz_u__entered_mid_squeeze"] = 1
    # Cross-confirmation only on bar 5 (matches)
    df.loc[5, "ten_x__signal"] = 1
    d = variant_d_trigger(df, n_bars_for_b=5)
    assert d.loc[5]
    # Without confirmation, A alone does not fire D
    df2 = df.copy()
    df2.loc[5, "ten_x__signal"] = 0
    assert not variant_d_trigger(df2, n_bars_for_b=5).loc[5]


def test_cohort_partition_assigns_each_ticker_to_one_label():
    """cohort_label maps any ticker to exactly one of two disjoint labels and
    the ORATS-27 frozenset is the canonical 27-name set."""
    # ORATS-27 set is exactly 27 names
    assert len(ORATS_27_TICKERS) == 27
    # Every ORATS-27 ticker labels as orats27
    for t in ORATS_27_TICKERS:
        assert cohort_label(t) == "orats27"
    # A spread of expanded-universe (non-ORATS) names label as equity79
    for t in ["AMD", "NFLX", "CRM", "PLTR", "COIN", "BAC", "WMT", "ORCL"]:
        assert cohort_label(t) == "equity79"
    # Sentinel for a definitely-not-in-set ticker
    assert cohort_label("DEFINITELY_NOT_REAL_XYZ") == "equity79"


def test_load_close_panel_uses_panel_dir_extra_fallback(tmp_path):
    """load_close_panel prefers panel_dir but falls back to panel_dir_extra for
    tickers not present in the primary directory. This is the expanded-universe
    IO contract that lets the 27 ORATS tickers live in the original panel root
    while the 79 added tickers live in the expanded panel root."""
    primary = tmp_path / "primary"
    extra = tmp_path / "extra"
    primary.mkdir()
    extra.mkdir()

    def _mkparq(d: Path, ticker: str) -> None:
        df = pd.DataFrame({
            "ticker": ticker,
            "date": pd.bdate_range("2024-01-02", periods=5),
            "open": np.arange(5.0),
            "high": np.arange(5.0) + 0.5,
            "low": np.arange(5.0) - 0.5,
            "close": np.arange(5.0),
        })
        df.to_parquet(d / f"{ticker}.parquet", index=False)

    # AAA only in primary, BBB only in extra, CCC in both (primary wins),
    # DDD in neither (silently skipped)
    _mkparq(primary, "AAA")
    _mkparq(extra, "BBB")
    _mkparq(primary, "CCC")
    _mkparq(extra, "CCC")  # tagged different content not relevant — we just check ticker resolution

    panel = load_close_panel(["AAA", "BBB", "CCC", "DDD"], panel_dir=str(primary), panel_dir_extra=str(extra))
    found = set(panel["ticker"].unique())
    assert found == {"AAA", "BBB", "CCC"}
    # Each ticker present exactly once (no duplicate from CCC appearing in both)
    counts = panel.groupby("ticker").size()
    assert (counts == 5).all()
