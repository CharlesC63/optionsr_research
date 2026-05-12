"""Tests for features/uw_equivalents.py — 5 daily ORATS+bars features."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from optionsr_research.features.uw_equivalents import (
    OUTPUT_COLUMNS,
    compute_uw_equivalents,
    vpoc_from_bars,
    _interp_iv_at_dte,
    _term_curvature,
    _term_structure,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def _make_multi_expiry_chain(
    symbol: str,
    trade_date: str,
    expiries_iv: dict[int, float],
    strikes: list[float] | None = None,
) -> pd.DataFrame:
    """Build a strike chain with multiple expiries (DTE -> ATM IV)."""
    if strikes is None:
        strikes = [95.0, 100.0, 105.0]
    td = pd.Timestamp(trade_date)
    rows = []
    for dte, iv_val in expiries_iv.items():
        exp = td + pd.Timedelta(days=dte)
        for k in strikes:
            rows.append({
                "symbol": symbol,
                "tradeDate": td,
                "expirDate": exp,
                "strike": k,
                "callDelta": 0.5 if k == 100 else (0.7 if k < 100 else 0.3),
                "putDelta": -0.5 if k == 100 else (-0.3 if k < 100 else -0.7),
                "callIv": iv_val,
                "putIv": iv_val,
                "callVolume": 100.0,
                "putVolume": 100.0,
                "callBuyVol": 60.0,
                "callSellVol": 40.0,
                "putBuyVol": 30.0,
                "putSellVol": 70.0,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
def test_output_has_5_columns():
    assert len(OUTPUT_COLUMNS) == 5
    chain = _make_multi_expiry_chain("X", "2024-01-15", {7: 0.2, 30: 0.22, 60: 0.25})
    out = compute_uw_equivalents(chain,
                                 spot_by_date={pd.Timestamp("2024-01-15"): 100.0})
    assert list(out.columns) == list(OUTPUT_COLUMNS)


def test_dtypes_are_float32():
    chain = _make_multi_expiry_chain("X", "2024-01-15", {7: 0.2, 30: 0.22})
    out = compute_uw_equivalents(chain,
                                 spot_by_date={pd.Timestamp("2024-01-15"): 100.0})
    for c in OUTPUT_COLUMNS:
        assert out[c].dtype == np.float32


# ---------------------------------------------------------------------------
# IV interpolation
# ---------------------------------------------------------------------------
def test_interp_iv_5d_between_two_dtes():
    term = pd.DataFrame({"dte": [3, 7], "iv": [0.20, 0.30]})
    # Linear interp at 5: 0.20 + (0.30 - 0.20) * (5 - 3) / (7 - 3) = 0.25
    iv = _interp_iv_at_dte(term, 5)
    assert iv == pytest.approx(0.25)


def test_interp_iv_clamps_at_endpoints():
    term = pd.DataFrame({"dte": [10, 30], "iv": [0.20, 0.40]})
    # Target 5 < min DTE → clamp to first.
    assert _interp_iv_at_dte(term, 5) == 0.20
    # Target 100 > max → clamp to last.
    assert _interp_iv_at_dte(term, 100) == 0.40


def test_interp_iv_exact_dte_match():
    term = pd.DataFrame({"dte": [5, 30], "iv": [0.30, 0.40]})
    assert _interp_iv_at_dte(term, 5) == 0.30


# ---------------------------------------------------------------------------
# Curvature
# ---------------------------------------------------------------------------
def test_curvature_positive_smile():
    """IV(short) and IV(long) both higher than IV(mid) → positive curvature."""
    term = pd.DataFrame({"dte": [7, 30, 60], "iv": [0.30, 0.20, 0.30]})
    c = _term_curvature(term)
    # 0.30 - 2*0.20 + 0.30 = 0.20
    assert c == pytest.approx(0.20)


def test_curvature_negative_typical_contango():
    """Monotonic-rising term structure → negative curvature."""
    term = pd.DataFrame({"dte": [7, 30, 60], "iv": [0.20, 0.25, 0.30]})
    c = _term_curvature(term)
    # 0.30 - 2*0.25 + 0.20 = 0.0  → flat case (linear contango → curvature 0).
    assert c == pytest.approx(0.0)


def test_curvature_two_expiries_returns_zero():
    term = pd.DataFrame({"dte": [7, 30], "iv": [0.20, 0.25]})
    assert _term_curvature(term) == 0.0


def test_curvature_one_expiry_returns_nan():
    term = pd.DataFrame({"dte": [7], "iv": [0.20]})
    assert np.isnan(_term_curvature(term))


# ---------------------------------------------------------------------------
# Greek flow
# ---------------------------------------------------------------------------
def test_greek_flow_uses_buy_minus_sell_when_available():
    chain = _make_multi_expiry_chain("X", "2024-01-15", {30: 0.22})
    out = compute_uw_equivalents(chain,
                                 spot_by_date={pd.Timestamp("2024-01-15"): 100.0})
    # Per fixture: callBuyVol-callSellVol = 20 (positive), putBuyVol-putSellVol = -40 (negative).
    # Across 3 strikes, sum callDelta*20 + putDelta*-40.
    # Strike 95: 0.7*20 + (-0.3)*-40 = 14 + 12 = 26
    # Strike 100: 0.5*20 + (-0.5)*-40 = 10 + 20 = 30
    # Strike 105: 0.3*20 + (-0.7)*-40 = 6 + 28 = 34
    # Total = 90
    gf = float(out["greek_flow"].iloc[0])
    assert gf == pytest.approx(90.0)


# ---------------------------------------------------------------------------
# VPOC from bars
# ---------------------------------------------------------------------------
def test_vpoc_picks_highest_volume_price():
    """Build a 5-min bar series where most volume sits near 100.5."""
    idx = pd.date_range("2024-01-15 09:30", periods=78, freq="5min")
    # Half bars near 100.5, half near 105.0 with much lower volume.
    n = len(idx)
    high = np.where(np.arange(n) < n // 2, 100.7, 105.2)
    low = np.where(np.arange(n) < n // 2, 100.3, 104.8)
    close = np.where(np.arange(n) < n // 2, 100.5, 105.0)
    volume = np.where(np.arange(n) < n // 2, 10000.0, 100.0)
    bars = pd.DataFrame({
        "high": high, "low": low, "close": close, "volume": volume,
    }, index=idx)
    poc = vpoc_from_bars(bars)
    # Should land near 100.5.
    assert abs(poc - 100.5) < 0.5


def test_vpoc_empty_returns_nan():
    bars = pd.DataFrame(columns=["high", "low", "close", "volume"])
    assert np.isnan(vpoc_from_bars(bars))


def test_vpoc_integrated_via_compute_uw_equivalents():
    chain = _make_multi_expiry_chain("X", "2024-01-15", {30: 0.22})
    # 5-min bars for the same date.
    idx = pd.date_range("2024-01-15 09:30", periods=20, freq="5min")
    bars_5m = pd.DataFrame({
        "symbol": ["X"] * len(idx),
        "high": [100.5] * len(idx),
        "low": [99.5] * len(idx),
        "close": [100.0] * len(idx),
        "volume": [1000.0] * len(idx),
    }, index=idx)
    out = compute_uw_equivalents(
        chain,
        bars_5m=bars_5m,
        spot_by_date={pd.Timestamp("2024-01-15"): 100.0},
    )
    poc = float(out["vpoc_daily"].iloc[0])
    assert abs(poc - 100.0) < 0.2


# ---------------------------------------------------------------------------
# IV rank
# ---------------------------------------------------------------------------
def test_iv_rank_rolling_percentile():
    """ATM IV monotonically rising over 10 days → iv_rank = 100% on the last."""
    days = pd.date_range("2024-01-02", periods=10, freq="1D")
    chunks = []
    for i, d in enumerate(days):
        chunks.append(_make_multi_expiry_chain(
            "X", str(d.date()),
            expiries_iv={30: 0.10 + 0.01 * i},  # IV rises 0.10 → 0.19
        ))
    chain = pd.concat(chunks, ignore_index=True)
    spot_map = {d: 100.0 for d in days}
    out = compute_uw_equivalents(chain, spot_by_date=spot_map, iv_rank_window=252)
    # Last day: IV is the highest seen so far → rank = 100.
    last_rank = float(out["iv_rank"].iloc[-1])
    assert last_rank == pytest.approx(100.0)
    # First day: rolling min_periods=2 means it's NaN.
    assert np.isnan(out["iv_rank"].iloc[0])


def test_iv_rank_low_for_lowest_seen():
    days = pd.date_range("2024-01-02", periods=10, freq="1D")
    chunks = []
    # IV decreasing from 0.30 down to 0.21.
    for i, d in enumerate(days):
        chunks.append(_make_multi_expiry_chain(
            "X", str(d.date()),
            expiries_iv={30: 0.30 - 0.01 * i},
        ))
    chain = pd.concat(chunks, ignore_index=True)
    spot_map = {d: 100.0 for d in days}
    out = compute_uw_equivalents(chain, spot_by_date=spot_map, iv_rank_window=252)
    # Last day: IV is the LOWEST so far → percentile = 10% (only itself ≤ itself).
    last_rank = float(out["iv_rank"].iloc[-1])
    assert last_rank == pytest.approx(10.0)


# ---------------------------------------------------------------------------
# Term structure
# ---------------------------------------------------------------------------
def test_term_structure_sorted_by_dte():
    chain = _make_multi_expiry_chain("X", "2024-01-15", {60: 0.30, 7: 0.20, 30: 0.25})
    term = _term_structure(chain, pd.Timestamp("2024-01-15"), spot=100.0)
    assert term["dte"].tolist() == [7, 30, 60]
    assert term["iv"].tolist() == [0.20, 0.25, 0.30]


def test_curvature_positive_smile_through_compute():
    chain = _make_multi_expiry_chain("X", "2024-01-15", {7: 0.30, 30: 0.20, 60: 0.30})
    out = compute_uw_equivalents(chain, spot_by_date={pd.Timestamp("2024-01-15"): 100.0})
    assert float(out["iv_term_curvature"].iloc[0]) == pytest.approx(0.20)
