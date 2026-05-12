"""Tests for features/options_positioning.py — 26 ORATS-derived features."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from optionsr_research.features.options_positioning import (
    OUTPUT_COLUMNS,
    compute_features_for_date,
    compute_options_positioning,
    _interp_zero_gamma,
    _gex_per_strike,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def _make_chain(
    symbol: str = "TEST",
    trade_date: str = "2024-01-15",
    expir_date: str = "2024-02-16",
    strikes: list[float] | None = None,
    call_oi: list[float] | None = None,
    put_oi: list[float] | None = None,
    call_delta: list[float] | None = None,
    put_delta: list[float] | None = None,
    gamma: list[float] | None = None,
    vanna: list[float] | None = None,
    charm: list[float] | None = None,
) -> pd.DataFrame:
    """Construct a one-expiry strike chain."""
    if strikes is None:
        strikes = [90.0, 95.0, 100.0, 105.0, 110.0]
    n = len(strikes)

    def default(v, fill):
        return v if v is not None else [fill] * n

    return pd.DataFrame({
        "symbol": [symbol] * n,
        "tradeDate": [pd.Timestamp(trade_date)] * n,
        "expirDate": [pd.Timestamp(expir_date)] * n,
        "strike": strikes,
        "callOpenInterest": default(call_oi, 100.0),
        "putOpenInterest": default(put_oi, 100.0),
        "callDelta": default(call_delta, 0.5),
        "putDelta": default(put_delta, -0.5),
        "gamma": default(gamma, 0.01),
        "vanna": default(vanna, 0.001),
        "charm": default(charm, 0.0005),
    })


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
def test_output_has_26_columns():
    assert len(OUTPUT_COLUMNS) == 26
    chain = _make_chain()
    out = compute_options_positioning(chain, spot_by_date={pd.Timestamp("2024-01-15"): 100.0})
    assert list(out.columns) == list(OUTPUT_COLUMNS)
    assert out.shape == (1, 26)


def test_dtypes_are_float32():
    chain = _make_chain()
    out = compute_options_positioning(chain, spot_by_date={pd.Timestamp("2024-01-15"): 100.0})
    for c in OUTPUT_COLUMNS:
        assert out[c].dtype == np.float32, f"{c} dtype={out[c].dtype}"


# ---------------------------------------------------------------------------
# Group 1: Call wall
# ---------------------------------------------------------------------------
def test_call_wall_picks_max_oi_above_spot():
    chain = _make_chain(
        strikes=[90, 95, 100, 105, 110],
        call_oi=[10, 20, 30, 500, 100],  # max above spot is at 105
    )
    f = compute_features_for_date(chain, pd.Timestamp("2024-01-15"), spot=100.0)
    assert f["call_wall_strike"] == 105.0
    assert f["call_wall_oi"] == 500.0
    assert f["call_wall_distance_pct"] == pytest.approx(0.05)
    assert f["at_call_wall"] == 0.0  # 5% > 50bps threshold


def test_at_call_wall_fires_within_50bps():
    chain = _make_chain(
        strikes=[100.0, 100.4, 105.0],
        call_oi=[10, 1000, 50],  # max above spot is 100.4 = 40 bps above spot 100
    )
    f = compute_features_for_date(chain, pd.Timestamp("2024-01-15"), spot=100.0)
    assert f["call_wall_strike"] == 100.4
    assert f["at_call_wall"] == 1.0


def test_call_wall_empty_above_spot():
    """All calls have zero OI above spot → call_wall_strike = NaN, at_call_wall = 0."""
    chain = _make_chain(
        strikes=[90, 95, 100, 105, 110],
        call_oi=[10, 20, 30, 0, 0],  # nothing above spot 100
    )
    f = compute_features_for_date(chain, pd.Timestamp("2024-01-15"), spot=100.0)
    assert np.isnan(f["call_wall_strike"])
    assert f["at_call_wall"] == 0.0


# ---------------------------------------------------------------------------
# Group 2: Put wall
# ---------------------------------------------------------------------------
def test_put_wall_picks_max_oi_below_spot():
    chain = _make_chain(
        strikes=[90, 95, 100, 105, 110],
        put_oi=[200, 999, 50, 30, 20],  # max below spot is 95
    )
    f = compute_features_for_date(chain, pd.Timestamp("2024-01-15"), spot=100.0)
    assert f["put_wall_strike"] == 95.0
    assert f["put_wall_oi"] == 999.0
    assert f["put_wall_distance_pct"] == pytest.approx(-0.05)


# ---------------------------------------------------------------------------
# Group 3: Zero gamma — interpolation test
# ---------------------------------------------------------------------------
def test_interp_zero_gamma_simple():
    """Cumulative GEX: [-2, -1, 0.5, 1.5] at strikes [90, 95, 100, 105].
    Crossover is between 95 (−1) and 100 (+0.5). Linear interp: at K where 0 = −1 + 1.5*(K−95)/5 → K = 95 + 5/1.5 ≈ 98.333."""
    strikes = np.array([90.0, 95.0, 100.0, 105.0])
    cum = np.array([-2.0, -1.0, 0.5, 1.5])
    zg, unb = _interp_zero_gamma(strikes, cum)
    assert not unb
    assert zg == pytest.approx(95.0 + 5.0 / 1.5, abs=1e-6)


def test_interp_zero_gamma_unbounded_positive():
    strikes = np.array([90.0, 95.0, 100.0, 105.0])
    cum = np.array([1.0, 2.0, 3.0, 4.0])
    zg, unb = _interp_zero_gamma(strikes, cum)
    assert unb
    assert zg < 90.0


def test_interp_zero_gamma_unbounded_negative():
    strikes = np.array([90.0, 95.0, 100.0, 105.0])
    cum = np.array([-4.0, -3.0, -2.0, -1.0])
    zg, unb = _interp_zero_gamma(strikes, cum)
    assert unb
    assert zg > 105.0


def test_regime_long_gamma_flag():
    """spot below zero_gamma_strike → regime_long_gamma = 1 (vol-amplifying)."""
    # Design a chain where cumulative GEX crosses zero above spot.
    # callOI heavy at higher strikes pushes GEX positive there.
    chain = _make_chain(
        strikes=[90, 95, 100, 105, 110],
        call_oi=[10, 10, 10, 100, 200],
        put_oi=[200, 100, 10, 10, 10],
        gamma=[0.01, 0.01, 0.01, 0.01, 0.01],
    )
    f = compute_features_for_date(chain, pd.Timestamp("2024-01-15"), spot=95.0)
    # Spot 95 < zero_gamma_strike (should be above 95) → regime_long_gamma = 1
    assert f["zero_gamma_strike"] > 95.0
    assert f["regime_long_gamma"] == 1.0


# ---------------------------------------------------------------------------
# Group 4: Pin strike
# ---------------------------------------------------------------------------
def test_max_delta_strike_picks_highest_magnitude():
    chain = _make_chain(
        strikes=[90, 95, 100, 105, 110],
        call_oi=[10, 50, 100, 50, 10],
        put_oi=[10, 50, 100, 50, 10],
        call_delta=[0.9, 0.7, 0.5, 0.3, 0.1],
        put_delta=[-0.1, -0.3, -0.5, -0.7, -0.9],
    )
    f = compute_features_for_date(chain, pd.Timestamp("2024-01-15"), spot=100.0)
    # |0.5*100 - (-0.5)*100| * 100 * 100 = 1,000,000 at 100 → max here
    assert f["max_delta_strike"] == 100.0
    assert f["at_pin_strike"] == 1.0


# ---------------------------------------------------------------------------
# Group 5: Vanna/Charm walls
# ---------------------------------------------------------------------------
def test_vanna_wall_picks_highest_magnitude_strike():
    chain = _make_chain(
        strikes=[90, 95, 100, 105, 110],
        vanna=[0.01, 0.02, 0.005, 0.05, 0.03],  # max |vanna| at 105
    )
    f = compute_features_for_date(chain, pd.Timestamp("2024-01-15"), spot=100.0)
    assert f["vanna_wall_strike"] == 105.0


# ---------------------------------------------------------------------------
# Group 6: Gamma profile
# ---------------------------------------------------------------------------
def test_gamma_concentration_full_when_one_strike_has_all_gex():
    chain = _make_chain(
        strikes=[90, 95, 100, 105, 110],
        call_oi=[0, 0, 1000, 0, 0],
        put_oi=[0, 0, 0, 0, 0],
        gamma=[0.0, 0.0, 0.1, 0.0, 0.0],
    )
    f = compute_features_for_date(chain, pd.Timestamp("2024-01-15"), spot=100.0)
    # gamma is zero everywhere except strike 100 → all GEX at one strike.
    assert f["gamma_concentration_top5_pct"] == pytest.approx(1.0)
    assert f["max_gex_strike"] == 100.0


def test_gex_below_above_partitions_spot():
    chain = _make_chain(
        strikes=[90, 95, 100, 105, 110],
        call_oi=[100, 100, 100, 100, 100],
        put_oi=[0, 0, 0, 0, 0],  # callOI − putOI > 0 everywhere → all GEX positive
        gamma=[0.01] * 5,
    )
    f = compute_features_for_date(chain, pd.Timestamp("2024-01-15"), spot=100.0)
    # spot=100, 5% window = [95, 105]. gex_below_spot_5pct sums at 95, 100.
    # gex_above_spot_5pct sums at 100, 105.
    assert f["gex_below_spot_5pct"] > 0
    assert f["gex_above_spot_5pct"] > 0


# ---------------------------------------------------------------------------
# Group 7: Velocity
# ---------------------------------------------------------------------------
def test_velocity_diffs_across_days():
    # Two days: call wall at 105 on day 1, at 110 on day 2.
    chain1 = _make_chain(
        symbol="X", trade_date="2024-01-15",
        strikes=[100, 105, 110], call_oi=[10, 500, 50])
    chain2 = _make_chain(
        symbol="X", trade_date="2024-01-16",
        strikes=[100, 105, 110], call_oi=[10, 50, 500])
    chain = pd.concat([chain1, chain2], ignore_index=True)
    spot_map = {
        pd.Timestamp("2024-01-15"): 100.0,
        pd.Timestamp("2024-01-16"): 100.0,
    }
    out = compute_options_positioning(chain, spot_by_date=spot_map)
    # Day 1 velocity is NaN (no prior day). Day 2 should show +5.
    v = out["call_wall_strike_change_1d"]
    assert np.isnan(v.iloc[0])
    assert v.iloc[1] == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# Cross-validation: sum(gex_K) == manual reference
# ---------------------------------------------------------------------------
def test_sum_gex_equals_manual_reference():
    """The 5 GEX-profile features compute over the aggregated chain; the sum of
    per-strike gex_K must equal the manual reference."""
    chain = _make_chain(
        strikes=[90, 95, 100, 105, 110],
        call_oi=[100, 200, 300, 400, 500],
        put_oi=[50, 60, 70, 80, 90],
        gamma=[0.01, 0.02, 0.03, 0.02, 0.01],
    )
    # Single-expiry chain with DTE = 32 days (from 2024-01-15 to 2024-02-16).
    # _aggregate_for_gex weights by 1/sqrt(DTE) but since there's one expiry,
    # the relative ordering and totals (modulo the constant weight) are preserved.
    agg = chain[["strike", "gamma", "callOpenInterest", "putOpenInterest"]].copy()
    gex_ref = (agg["gamma"] * (agg["callOpenInterest"] - agg["putOpenInterest"])
               * 100.0 * (100.0 ** 2))
    out = compute_options_positioning(
        chain, spot_by_date={pd.Timestamp("2024-01-15"): 100.0}
    )
    # The function sums GEX (signed) within ±5% bands. Below ∪ above includes
    # strikes 95, 100, 105. The total over the 5-strike chain includes 90 and 110
    # which lie outside the ±5% band.
    # Verify the partial sums (within ±5%) match the manual reference partial sums.
    below_ref = gex_ref.iloc[[1, 2]].sum()   # strikes 95, 100
    above_ref = gex_ref.iloc[[2, 3]].sum()   # strikes 100, 105
    got_below = float(out["gex_below_spot_5pct"].iloc[0])
    got_above = float(out["gex_above_spot_5pct"].iloc[0])
    assert got_below == pytest.approx(below_ref, rel=1e-4)
    assert got_above == pytest.approx(above_ref, rel=1e-4)


def test_multi_symbol_velocity_independence():
    """Velocity diffs must reset across symbols."""
    days = [pd.Timestamp("2024-01-15"), pd.Timestamp("2024-01-16")]
    chains = []
    for sym, ks in [("A", [10, 500, 50]), ("B", [10, 50, 500])]:
        for d in days:
            chains.append(_make_chain(
                symbol=sym, trade_date=str(d.date()),
                strikes=[100, 105, 110],
                call_oi=ks))
    chain = pd.concat(chains, ignore_index=True)
    spot_map = {d: 100.0 for d in days}
    out = compute_options_positioning(chain, spot_by_date=spot_map)
    # Each symbol's first day should have NaN velocity, not a cross-symbol diff.
    for sym in ("A", "B"):
        first_day_row = out.loc[(sym, days[0])]
        assert np.isnan(first_day_row["call_wall_strike_change_1d"])


def test_index_is_multiindex_symbol_tradedate():
    chain = _make_chain()
    out = compute_options_positioning(
        chain, spot_by_date={pd.Timestamp("2024-01-15"): 100.0}
    )
    assert out.index.names == ["symbol", "tradeDate"]
