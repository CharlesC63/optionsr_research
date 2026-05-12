"""Tests for the Bucket A Pilot 2.5 leakage audit module."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from optionsr_research.buckets.bucket_a.pilot_2_5_leakage_audit import (
    code_inspection_verdict,
    gate_residual_ic,
    shuffled_ic,
    within_period_constancy,
)


# --- Code inspection -------------------------------------------------------

def test_code_inspection_day_slot_passes() -> None:
    # Slot 0 = DAY in DAILY_PLUS_TF_LIST
    verdict, _ = code_inspection_verdict("tr__tr_value_0")
    assert verdict == "PASS"
    verdict, _ = code_inspection_verdict("tr__tr_rising_0")
    assert verdict == "PASS"


def test_code_inspection_monthly_slot_fails() -> None:
    # Slot 4 = M in DAILY_PLUS_TF_LIST
    verdict, note = code_inspection_verdict("tr__tr_falling_4")
    assert verdict == "FAIL"
    assert "MONTH" in note


def test_code_inspection_quarter_slot_fails() -> None:
    verdict, _ = code_inspection_verdict("tr__tr_value_5")
    assert verdict == "FAIL"


def test_code_inspection_aggregate_fails() -> None:
    # Aggregates across all slots inherit the worst leak
    verdict, _ = code_inspection_verdict("tr__tr_signed_state")
    assert verdict == "FAIL"
    verdict, _ = code_inspection_verdict("sr__sr_loose_signed")
    assert verdict == "FAIL"


def test_code_inspection_sr_per_slot() -> None:
    verdict, _ = code_inspection_verdict("sr__sr_bullaccel_0")
    assert verdict == "PASS"
    verdict, _ = code_inspection_verdict("sr__sr_bullaccel_3")
    assert verdict == "FAIL"  # WEEK slot


def test_code_inspection_daily_indicators() -> None:
    # b3__sma50_slope_down and ema__snw_state are computed on daily bars only
    assert code_inspection_verdict("b3__sma50_slope_down")[0] == "PASS"
    assert code_inspection_verdict("ema__snw_state")[0] == "PASS"


def test_code_inspection_marginal_two_day() -> None:
    verdict, _ = code_inspection_verdict("tr__tr_value_1")
    assert verdict == "MARGINAL"


# --- Constancy probe -------------------------------------------------------

def test_within_period_constancy_daily_feature() -> None:
    # Synthetic: daily-varying feature on 90 trading days
    rng = np.random.default_rng(0)
    dates = pd.date_range("2024-01-02", periods=60, freq="B")
    df = pd.DataFrame({
        "ticker": ["AAA"] * 60,
        "date": dates,
        "x": rng.normal(size=60),
    })
    # Most months will have ~20 distinct values; certainly >> 1.5
    assert within_period_constancy(df, "x", period="M") > 5


def test_within_period_constancy_monthly_constant() -> None:
    # Synthetic: feature held constant within each month
    dates = pd.date_range("2024-01-02", periods=60, freq="B")
    df = pd.DataFrame({
        "ticker": ["AAA"] * 60,
        "date": dates,
    })
    df["x"] = df["date"].dt.to_period("M").astype(str).astype("category").cat.codes.astype(float)
    avg = within_period_constancy(df, "x", period="M")
    assert avg == 1.0


# --- Shuffled IC -----------------------------------------------------------

def test_shuffled_ic_collapses_for_signal() -> None:
    # A real linear-related (x, y) pair has high IC; under label shuffle it
    # should collapse to near zero.
    rng = np.random.default_rng(42)
    n = 5_000
    x = rng.normal(size=n)
    y = 0.5 * x + rng.normal(size=n) * 0.5
    panel = pd.DataFrame({"x": x, "fwd_ret_5_w": y})
    avg_shuffled = shuffled_ic(panel, "x", n_iter=20, seed=7)
    assert abs(avg_shuffled) < 0.02


# --- Gate residual --------------------------------------------------------

def test_gate_residual_collapses_when_feature_is_gate() -> None:
    # Construct: feature is literally a linear combo of regime cols
    rng = np.random.default_rng(11)
    n = 1_000
    vol = rng.integers(0, 3, size=n).astype(float)
    traj = rng.integers(0, 2, size=n).astype(float)
    gate = rng.integers(0, 2, size=n).astype(bool)
    y = rng.normal(size=n)
    feat = 2.0 * vol + 1.0 * traj - 0.5 * gate.astype(float) + 0.01 * rng.normal(size=n)
    panel = pd.DataFrame({
        "regime_vol_level": vol,
        "regime_trajectory": traj,
        "regime_bucket_a_gate": gate,
        "regime_trend": np.zeros(n),
        "regime_long_gamma": np.zeros(n),
        "x": feat,
        "fwd_ret_5_w": y,
    })
    ic_resid = gate_residual_ic(panel, "x")
    assert abs(ic_resid) < 0.05  # residual close to zero because feature ~ gate
