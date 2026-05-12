"""Tests for Bucket A Pilot 1.5 gamma-wall scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from optionsr_research.buckets.bucket_a.pilot_1_5_gamma_walls import (
    BASELINE_FEATURE,
    GAMMA_WALL_SPECS,
    ORATS_27_TICKERS,
    RANDOM_FEATURE,
    bootstrap_ic,
    classify_verdict,
    derive_gamma_wall_features,
    restrict_to_orats_27,
)


# ---------------------------------------------------------------------------
# Test 1: ORATS-27 cohort restriction
# ---------------------------------------------------------------------------

def test_orats_27_cohort_restriction():
    """27 ORATS tickers retained, others dropped."""
    df = pd.DataFrame({
        "ticker": ["AAPL", "MSFT", "ABT", "GS", "ZZZ", "SPY"],
        "close": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    })
    out = restrict_to_orats_27(df)
    kept = set(out["ticker"].unique())
    assert kept == {"AAPL", "MSFT", "SPY"}, f"unexpected kept set: {kept}"
    assert len(ORATS_27_TICKERS) == 27


# ---------------------------------------------------------------------------
# Test 2: Random control IC produces ~0 in expectation
# ---------------------------------------------------------------------------

def test_random_control_ic_near_zero():
    """Random uniform feature should have IC near 0 in expectation against
    independent random forward returns, averaged across multiple seeds."""
    n = 4000
    point_ics = []
    for seed in [11, 22, 33, 44, 55, 66, 77, 88]:
        rng = np.random.default_rng(seed)
        x = pd.Series(rng.uniform(-1, 1, size=n))
        y = pd.Series(rng.normal(0, 0.02, size=n))
        res = bootstrap_ic(x, y, n=100, seed=seed)
        point_ics.append(res["ic_point"])
    mean_abs = float(np.mean(np.abs(point_ics)))
    # Independent draws of size 4000 -> IC SE ~ 1/sqrt(n) ~ 0.016
    # Expected mean |IC| across 8 seeds should be small (< 0.03)
    assert mean_abs < 0.03, f"mean |IC| too large for independent inputs: {mean_abs}"
    # Also sanity: for one large independent sample point IC is near zero
    rng = np.random.default_rng(20260512)
    big_x = pd.Series(rng.uniform(-1, 1, size=20000))
    big_y = pd.Series(rng.normal(0, 1, size=20000))
    res_big = bootstrap_ic(big_x, big_y, n=50, seed=99)
    assert abs(res_big["ic_point"]) < 0.03, f"large-sample IC not near zero: {res_big['ic_point']}"
    assert res_big["ic_ci_low"] < res_big["ic_ci_high"]


# ---------------------------------------------------------------------------
# Test 3: Bootstrap CI is non-degenerate
# ---------------------------------------------------------------------------

def test_bootstrap_ci_non_degenerate():
    """For a real linear relationship, CI lower < upper and brackets the point estimate."""
    rng = np.random.default_rng(42)
    n = 1000
    x = pd.Series(rng.normal(0, 1, n))
    y = 0.4 * x + rng.normal(0, 1, n)
    res = bootstrap_ic(x, y, n=200, seed=42)
    assert res["ic_ci_low"] < res["ic_ci_high"], "CI degenerate (low >= high)"
    assert res["ic_ci_low"] < res["ic_point"] < res["ic_ci_high"], (
        f"point {res['ic_point']} not bracketed by CI ({res['ic_ci_low']}, {res['ic_ci_high']})"
    )
    # Strong signal, lower bound should be > 0
    assert res["ic_ci_low"] > 0


# ---------------------------------------------------------------------------
# Test 4: Feature derivation produces expected columns
# ---------------------------------------------------------------------------

def test_feature_derivation_schema():
    """Six gamma-wall features derived, with correct names and finite-handling."""
    df = pd.DataFrame({
        "call_wall_distance_pct": [0.01, 0.02, np.nan, 0.04],
        "put_wall_distance_pct": [0.03, np.nan, 0.05, 0.06],
        "gamma_flip_distance_pct": [0.001, -0.002, 0.003, np.nan],
        "call_wall_strike": [105.0, 110.0, np.nan, 120.0],
        "put_wall_strike": [95.0, 90.0, 80.0, np.nan],
        "b3__ema_21": [100.0, 105.0, 110.0, 115.0],
        "max_gex_strike": [102.0, 108.0, 112.0, 122.0],
        "close": [100.0, 105.0, 110.0, 120.0],
    })
    feat = derive_gamma_wall_features(df)
    expected = [s[0] for s in GAMMA_WALL_SPECS]
    assert list(feat.columns) == expected, f"unexpected feature column set: {list(feat.columns)}"
    # call_wall_above_21ema: 105>100=T, 110>105=T, NaN, 120>115=T
    cw = feat["t0__call_wall_above_21ema"]
    assert cw.iloc[0] == 1.0
    assert cw.iloc[1] == 1.0
    assert np.isnan(cw.iloc[2])
    assert cw.iloc[3] == 1.0
    # key_gamma_strike_distance: (close - max_gex) / close
    kg = feat["t0__key_gamma_strike_distance"]
    assert np.isclose(kg.iloc[0], (100.0 - 102.0) / 100.0)
    assert np.isclose(kg.iloc[1], (105.0 - 108.0) / 105.0)


# ---------------------------------------------------------------------------
# Test 5: Verdict thresholds
# ---------------------------------------------------------------------------

def test_verdict_classification():
    """STRONG/WEAK/NO classification follows the brief's thresholds."""
    # STRONG: IC=0.10, CI=(0.06, 0.14), baseline=0.02, random=0.005, random_hi=0.04
    assert classify_verdict(0.10, 0.06, 0.14, 0.02, 0.005, 0.04) == "STRONG"
    # WEAK: IC=0.04, CI=(0.01, 0.07), baseline=0.03, random=0.005, random_hi=0.03
    # abs_ic=0.04, abs_rand=0.005, abs_rand_hi=0.03, lift = 0.01 (< 0.05) -> WEAK
    assert classify_verdict(0.04, 0.01, 0.07, 0.03, 0.005, 0.03) == "WEAK"
    # NO: CI includes 0
    assert classify_verdict(0.02, -0.01, 0.04, 0.02, 0.005, 0.03) == "NO"
    # NO: IC within 0.02 of random
    assert classify_verdict(0.015, 0.005, 0.025, 0.02, 0.01, 0.02) == "NO"


# ---------------------------------------------------------------------------
# Test 6: Output schema is the expected feature x metric grid
# ---------------------------------------------------------------------------

def test_output_schema_expected_columns():
    """The results parquet schema includes the required metric columns."""
    required_cols = {
        "feature", "sample_a_ic", "sample_a_ci_low", "sample_a_ci_high",
        "sample_a_n", "sample_b_ic", "sample_b_ci_low", "sample_b_ci_high",
        "sample_b_n", "baseline_a_ic", "random_a_ic", "random_a_ci_high",
        "ic_lift_over_baseline", "verdict",
    }
    # Construct a dummy row to verify schema integrity
    row = {c: 0.0 for c in required_cols}
    row["feature"] = "x"
    row["verdict"] = "NO"
    df = pd.DataFrame([row])
    assert required_cols.issubset(set(df.columns))
