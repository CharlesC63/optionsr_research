"""Tests for Quant Pivots."""
import numpy as np
import pandas as pd
import pytest

from optionsr_research.indicators import quant_pivots as qp


@pytest.fixture
def daily_bars():
    """3 years of daily OHLC for AAPL-like sustained uptrend."""
    n = 800
    rng = np.random.default_rng(13)
    close = 100 + np.linspace(0, 60, n) + rng.normal(0, 1.0, n)
    open_ = close + rng.normal(0, 0.3, n)
    high = np.maximum(open_, close) + np.abs(rng.normal(0.8, 0.2, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0.8, 0.2, n))
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close},
        index=pd.date_range("2023-01-02", periods=n, freq="B"),
    )


@pytest.fixture
def intraday_bars():
    """Intraday 5-min bars."""
    n = 400
    rng = np.random.default_rng(14)
    close = 200 + rng.normal(0, 0.5, n).cumsum() * 0.05
    open_ = close + rng.normal(0, 0.05, n)
    high = np.maximum(open_, close) + np.abs(rng.normal(0.2, 0.05, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0.2, 0.05, n))
    idx = pd.date_range("2025-01-02 09:30", periods=n, freq="5min")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


def test_columns_and_shape(daily_bars):
    out = qp.compute(daily_bars)
    assert len(out) == len(daily_bars)
    assert len(qp.PRIMARY_FEATURES) == 37
    # 'analysis_period' is included via param echo plus all features, total 38
    for col in qp.PRIMARY_FEATURES:
        assert col in out.columns


def test_default_analysis_period_daily_is_month(daily_bars):
    """Q11: daily+ bars default to MONTH."""
    out = qp.compute(daily_bars)
    assert (out["analysis_period"] == "MONTH").all()


def test_default_analysis_period_intraday_is_week(intraday_bars):
    """Q11: sub-195min bars default to WEEK."""
    out = qp.compute(intraday_bars)
    assert (out["analysis_period"] == "WEEK").all()


def test_explicit_analysis_period_overrides(daily_bars):
    out = qp.compute(daily_bars, analysis_period="WEEK")
    assert (out["analysis_period"] == "WEEK").all()


def test_period_open_horizontal_within_period(daily_bars):
    """Q2: period_open must be flat within a period (e.g. constant across each month)."""
    out = qp.compute(daily_bars)
    # Group by period_count, period_open must be constant within each
    nunique = out.groupby("period_count")["period_open"].nunique(dropna=True)
    # Each non-NaN period_count group should have at most 1 unique period_open
    assert (nunique <= 1).all()


def test_h1_h2_l1_l2_ordering_within_period(daily_bars):
    """L2 < L1 < period_open < H1 < H2 — when stats are valid."""
    out = qp.compute(daily_bars)
    valid = out["h1"].notna() & out["h2"].notna() & out["l1"].notna() & out["l2"].notna()
    sub = out[valid]
    # In an uptrend ave_up>0 and ave_down>0, so the ordering holds
    assert (sub["l2"] <= sub["l1"]).all()
    assert (sub["l1"] <= sub["period_open"]).all()
    assert (sub["period_open"] <= sub["h1"]).all()
    assert (sub["h1"] <= sub["h2"]).all()


def test_h2_l2_use_symmetric_sd_multiplier(daily_bars):
    """Q4: down_sd must be multiplied by h2_l2_sd. With h2_l2_sd=2.0,
    L2 should drop further below period_open compared to default 1.0."""
    out_default = qp.compute(daily_bars, h2_l2_sd=1.0)
    out_widened = qp.compute(daily_bars, h2_l2_sd=2.0)
    valid = out_default["l2"].notna() & out_widened["l2"].notna()
    # Widened L2 should be strictly lower (further from open)
    assert (out_widened.loc[valid, "l2"] < out_default.loc[valid, "l2"]).all()
    # And widened H2 should be strictly higher
    assert (out_widened.loc[valid, "h2"] > out_default.loc[valid, "h2"]).all()


def test_just_crossed_above_h2_transition(daily_bars):
    out = qp.compute(daily_bars)
    close = daily_bars["close"]
    expected = ((close > out["h2"]) & (close.shift(1) <= out["h2"].shift(1))).fillna(False)
    assert (out["just_crossed_above_h2"].astype(bool) == expected).all()


def test_insufficient_data_flag(daily_bars):
    """Before calculation_period (30) full periods, insufficient_data == 1."""
    out = qp.compute(daily_bars)
    # period_count must be a positive Int64
    early = out[out["period_count"].fillna(0).astype(int) < 30]
    assert (early["insufficient_data"] == 1).all()
    # And after warmup, should clear
    late = out[out["period_count"].fillna(0).astype(int) >= 30]
    assert (late["insufficient_data"] == 0).all()


def test_quarter_plus_uses_year_quarter_avg(daily_bars):
    """Q5: when analysis_period >= QUARTER, calculation_period uses year_quarter_averaging_period."""
    out = qp.compute(daily_bars, analysis_period="QUARTER", year_quarter_averaging_period=4)
    # After 4 quarters' data, insufficient_data should clear
    # Synthetic ~3 years = ~12 quarters → plenty
    valid_at_end = out["insufficient_data"].iloc[-1] == 0
    assert valid_at_end


def test_proj_open_uses_period_close(daily_bars):
    """proj_open broadcasts period close. Within a period, proj_open should be constant."""
    out = qp.compute(daily_bars)
    nunique = out.groupby("period_count")["proj_open"].nunique(dropna=True)
    assert (nunique <= 1).all()


def test_no_leakage_in_up_down_pct(daily_bars):
    """up_pct/down_pct use PRIOR period stats — first period of data should be NaN."""
    out = qp.compute(daily_bars)
    # period_count==1 means first period; up_pct must be NaN there
    first_period = out[out["period_count"] == 1]
    if len(first_period) > 0:
        assert first_period["up_pct"].isna().all()
        assert first_period["down_pct"].isna().all()
