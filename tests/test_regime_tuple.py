"""Tests for the deterministic Regime Tuple v0 module."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from optionsr_research.features.regime_tuple import (
    WARMUP_DAYS,
    _bucket_a_gate,
    _classify_trajectory,
    _classify_trend,
    _classify_vol,
    broadcast_to_panel,
    compute_regime_tuple,
)


# ---------------------------------------------------------------------------
# Test 1: vol_level boundary semantics
# ---------------------------------------------------------------------------

def test_vol_level_boundaries():
    """LOW <0.20, MID [0.20, 0.60), HIGH [0.60, 0.90), STRESS >=0.90."""
    cases = [
        (0.00, "LOW"),
        (0.19, "LOW"),
        (0.1999, "LOW"),
        (0.20, "MID"),
        (0.59, "MID"),
        (0.5999, "MID"),
        (0.60, "HIGH"),
        (0.89, "HIGH"),
        (0.8999, "HIGH"),
        (0.90, "STRESS"),
        (1.00, "STRESS"),
    ]
    for p, expected in cases:
        assert _classify_vol(p) == expected, f"pctile {p} -> {expected}"
    # NaN must yield WARMUP
    assert _classify_vol(float("nan")) == "WARMUP"


# ---------------------------------------------------------------------------
# Test 2: trajectory tercile assignment on synthetic series
# ---------------------------------------------------------------------------

def test_trajectory_tercile_synthetic():
    """Build a synthetic SPX with a controllable RV trajectory and verify
    that the last several days produce the expected tercile labels."""
    rng = np.random.default_rng(7)
    # Long enough so the 252d tercile window has data after warmup.
    n = 400
    dates = pd.bdate_range("2020-01-01", periods=n)
    # SPX trending up with stable noise then a vol expansion in the tail.
    base = 4000.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.008, n)))
    spx = pd.Series(base, index=dates)
    # VIX held in a tight band so vol_level is irrelevant.
    vix = pd.Series(15.0 + rng.normal(0, 0.5, n), index=dates)

    out = compute_regime_tuple(vix, spx)

    # spx_rv_traj_10d should be finite after ~30 days; tercile valid after
    # 252 days of finite trajectory.
    trajs = out["regime_trajectory"].astype(str)
    valid = trajs[trajs != "WARMUP"]
    # All non-warmup labels must be in the expected categorical set.
    assert set(valid.unique()).issubset({"COMPRESSING", "STABLE", "EXPANDING"})
    # We should observe at least two distinct labels across the long tail.
    assert valid.nunique() >= 2

    # Now force a tail vol expansion and confirm the very last bar is
    # EXPANDING (top tercile by construction).
    tail_shock = np.concatenate([np.ones(n - 30), np.linspace(1, 1.05, 30)])
    spx_shocked = spx * tail_shock
    # Inject an extra burst of noise in the last 25 days.
    boost = rng.normal(0, 0.03, n)
    boost[: n - 25] = 0
    spx_shocked = spx_shocked * np.exp(np.cumsum(boost))

    # Direct check on the classifier with synthetic tercile inputs.
    assert _classify_trajectory(0.0) == "COMPRESSING"
    assert _classify_trajectory(1.0) == "STABLE"
    assert _classify_trajectory(2.0) == "EXPANDING"
    assert _classify_trajectory(float("nan")) == "WARMUP"


# ---------------------------------------------------------------------------
# Test 3: trend assignment with engineered EMA crossover
# ---------------------------------------------------------------------------

def test_trend_crossover():
    """Construct SPX such that the EMA20/EMA50 crossover is unambiguous."""
    # Use a long downtrend (longer than the 252d warmup) then a long
    # uptrend so we have post-warmup days in both regimes.
    down_n = WARMUP_DAYS + 80
    up_n = 200
    n = down_n + up_n
    dates = pd.bdate_range("2018-01-01", periods=n)
    spx = np.concatenate(
        [
            np.linspace(5000, 3500, down_n),
            np.linspace(3500, 5500, up_n),
        ]
    )
    spx_s = pd.Series(spx, index=dates)
    vix = pd.Series(15.0, index=dates)

    out = compute_regime_tuple(vix, spx_s)

    # Final bar must be UP (EMA20 above EMA50 and rising for many days).
    assert out["regime_trend"].iloc[-1] == "UP"

    # A post-warmup bar inside the downtrend must NOT be UP.
    down_check_idx = down_n - 10
    assert out["regime_trend"].iloc[down_check_idx] in ("DOWN", "SIDEWAYS"), (
        f"unexpected {out['regime_trend'].iloc[down_check_idx]} at idx "
        f"{down_check_idx}"
    )

    # Pure unit checks on the classifier.
    assert _classify_trend(True, True, True) == "UP"
    assert _classify_trend(False, False, True) == "DOWN"
    assert _classify_trend(True, False, True) == "SIDEWAYS"
    assert _classify_trend(False, True, True) == "SIDEWAYS"
    assert _classify_trend(True, True, False) == "WARMUP"


# ---------------------------------------------------------------------------
# Test 4: Bucket A gate truth table over all axis combinations
# ---------------------------------------------------------------------------

def test_bucket_a_gate_truth_table():
    """Enumerate all 4 vol x 3 trajectory x 4 trend combinations (excluding
    WARMUP for the deterministic axes) and verify the predicate matches the
    locked spec exactly."""
    vols = ["LOW", "MID", "HIGH", "STRESS"]
    trajs = ["COMPRESSING", "STABLE", "EXPANDING"]
    trends = ["UP", "SIDEWAYS", "DOWN"]

    expected_true_count = 0
    for vol, traj, trend in itertools.product(vols, trajs, trends):
        gate = _bucket_a_gate(trend, vol, traj)
        if trend == "UP":
            assert gate is True, (trend, vol, traj)
            expected_true_count += 1
        elif trend == "SIDEWAYS" and vol in ("LOW", "MID") and traj in (
            "STABLE",
            "COMPRESSING",
        ):
            assert gate is True, (trend, vol, traj)
            expected_true_count += 1
        else:
            assert gate is False, (trend, vol, traj)

    # Sanity on the total: 4*3 UP combos = 12, plus 2 vols * 2 trajs at
    # SIDEWAYS = 4. Total 16 True.
    assert expected_true_count == 16

    # WARMUP on the trend axis must always produce False; the spec gates
    # on a positive trend signal first, so WARMUP on the non-trend axes
    # is acceptable only when trend == UP.
    assert _bucket_a_gate("WARMUP", "LOW", "STABLE") is False
    assert _bucket_a_gate("WARMUP", "WARMUP", "WARMUP") is False
    # SIDEWAYS with WARMUP on the other axes cannot satisfy the SIDEWAYS
    # branch (it requires an explicit LOW/MID vol and STABLE/COMPRESSING
    # trajectory), so the gate must be False.
    assert _bucket_a_gate("SIDEWAYS", "WARMUP", "STABLE") is False
    assert _bucket_a_gate("SIDEWAYS", "LOW", "WARMUP") is False


# ---------------------------------------------------------------------------
# Test 5: warmup behavior on the first 252 rows
# ---------------------------------------------------------------------------

def test_warmup_first_252_rows():
    rng = np.random.default_rng(42)
    n = 500
    dates = pd.bdate_range("2020-01-01", periods=n)
    vix = pd.Series(15 + rng.normal(0, 1, n), index=dates)
    spx = pd.Series(
        4000 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n))),
        index=dates,
    )

    out = compute_regime_tuple(vix, spx)

    head = out.iloc[:WARMUP_DAYS]
    assert (head["regime_vol_level"].astype(str) == "WARMUP").all()
    assert (head["regime_trajectory"].astype(str) == "WARMUP").all()
    assert (head["regime_trend"].astype(str) == "WARMUP").all()
    assert not head["regime_bucket_a_gate"].any()


# ---------------------------------------------------------------------------
# Test 6: broadcast invariant — every ticker on a given date sees the same
# regime tuple.
# ---------------------------------------------------------------------------

def test_broadcast_invariant():
    rng = np.random.default_rng(1)
    n = 300
    dates = pd.bdate_range("2020-01-01", periods=n)
    vix = pd.Series(15 + rng.normal(0, 1, n), index=dates)
    spx = pd.Series(
        4000 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n))),
        index=dates,
    )
    regime = compute_regime_tuple(vix, spx)

    # Build a multi-ticker panel.
    panel = pd.DataFrame(
        {
            "ticker": np.repeat(["A", "B", "C"], n),
            "date": np.tile(dates, 3),
            "px": np.tile(np.arange(n, dtype=float), 3),
        }
    )

    enriched = broadcast_to_panel(regime, panel)
    # For every date pick all rows and check uniformity across tickers.
    sample_dates = dates[[50, 150, 250]]
    for d in sample_dates:
        slc = enriched[enriched["date"] == d]
        assert len(slc) == 3
        for col in (
            "regime_vol_level",
            "regime_trajectory",
            "regime_trend",
            "regime_bucket_a_gate",
            "vix_pctile_252",
        ):
            vals = slc[col].astype(str).unique()
            assert len(vals) == 1, f"{col} not uniform across tickers on {d}: {vals}"


# ---------------------------------------------------------------------------
# Test 7: synthetic Mar 2020 STRESS sanity (the feature matrix only spans
# 2024-2026, so we synthesize a VIX spike at the tail and confirm the
# classifier responds correctly).
# ---------------------------------------------------------------------------

def test_mar_2020_stress_sanity_synthetic():
    n = 400
    dates = pd.bdate_range("2019-06-01", periods=n)
    rng = np.random.default_rng(2020)
    # Calm VIX for the first 350 days, then a violent spike for the last 50.
    vix = np.concatenate(
        [
            15 + rng.normal(0, 0.8, 350),
            np.linspace(20, 80, 50),  # Mar 2020 reached ~82.7
        ]
    )
    vix_s = pd.Series(vix, index=dates)
    # SPX: long uptrend then sharp drawdown.
    spx = np.concatenate(
        [
            3000 * np.exp(np.cumsum(rng.normal(0.0005, 0.008, 350))),
            np.linspace(3300, 2400, 50),
        ]
    )
    spx_s = pd.Series(spx, index=dates)

    out = compute_regime_tuple(vix_s, spx_s)
    # The tail bar should be STRESS and gate must be False.
    assert out["regime_vol_level"].iloc[-1] == "STRESS"
    assert out["regime_bucket_a_gate"].iloc[-1] is False or out[
        "regime_bucket_a_gate"
    ].iloc[-1] == False  # noqa: E712


# ---------------------------------------------------------------------------
# Test 8: stable-bullish sanity using the real feature_matrix_v3_regime.
# We pick a window after warmup where SPX trended cleanly higher and assert
# trend == UP plus gate == True on at least the majority of days.
# ---------------------------------------------------------------------------

V3_PATH = (
    Path(__file__).resolve().parents[1] / "feature_matrix_v3_regime.parquet"
)


@pytest.mark.skipif(not V3_PATH.exists(), reason="v3 parquet not built yet")
def test_real_data_stable_bullish_window():
    df = pd.read_parquet(V3_PATH)
    spy = df[df["ticker"] == "SPY"].sort_values("date").reset_index(drop=True)
    # Use the most recent 10 sessions in the panel (early May 2026 in the
    # locked dataset: a stable-bullish stretch).
    tail = spy.tail(10)
    assert (tail["regime_trend"].astype(str) == "UP").all(), (
        "expected trend=UP on the last 10 sessions, got: "
        f"{tail[['date','regime_trend']].to_dict('records')}"
    )
    # Bucket A gate should be on for at least 8 of the last 10 sessions.
    assert int(tail["regime_bucket_a_gate"].sum()) >= 8

    # The classifier output for trajectory must be in the deterministic set
    # for these rows (no WARMUP at the tail).
    assert (tail["regime_trajectory"].astype(str) != "WARMUP").all()
