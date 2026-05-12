"""Tests for Bucket A Pilot 2 v2 (leak-free matrix).

Mirrors the original Pilot 2 test suite. Covers feature-pool exclusion,
random-control noise floor, bootstrap CI non-degeneracy, orthogonality
selection invariant, and top-25 well-formedness.

In addition, asserts the leak-fix sanity check: tr__tr_falling_4 should now
have |IC_A| < 0.10 (it was -0.290 in v1 due to the resample_higher_period
broadcast leak).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from optionsr_research.buckets.bucket_a.pilot_2_v2_univariate_ic import (
    BASELINE_FEATURES,
    ID_COLS,
    RANDOM_CONTROL,
    REGIME_EXCLUDE,
    bootstrap_ic_ci,
    derive_feature_pool,
    greedy_orthogonal_select,
    load_matrix,
    measurement_a_panel,
    measurement_b_panel,
    score_features,
    spearman_ic,
    winsorise,
)


MATRIX = (
    "/home/user/workspace/optionsr_research/"
    "feature_matrix_v3_regime_expanded_leakfree.parquet"
)
TRADES = (
    "/home/user/workspace/optionsr_research/"
    "bucket_a/pilot_1_hygiene/per_variant/B_N5_h5.parquet"
)


@pytest.fixture(scope="module")
def matrix():
    return load_matrix(MATRIX)


@pytest.fixture(scope="module")
def pool_pair(matrix):
    return derive_feature_pool(matrix)


@pytest.fixture(scope="module")
def panel_a(matrix):
    return measurement_a_panel(matrix)


@pytest.fixture(scope="module")
def panel_b(matrix):
    return measurement_b_panel(matrix, TRADES)


def test_feature_pool_excludes_regime_and_orats_and_ids(pool_pair):
    pool, orats_only = pool_pair
    pool_set = set(pool)
    # No id columns
    assert not (pool_set & set(ID_COLS))
    # No regime gate columns
    assert not (pool_set & set(REGIME_EXCLUDE))
    # No ORATS-only columns
    assert not (pool_set & set(orats_only))
    # Reasonable pool size (v1 was 325; v2 should be very close)
    assert 300 <= len(pool) <= 340, f"pool size {len(pool)} outside expected band"


def test_measurement_b_has_expected_558_rows(panel_b):
    # The Pilot 1 hygiene B_N5_h5 file has exactly 558 trades; some may drop
    # if fwd_ret_5 is unavailable, but the panel should be very close.
    assert 540 <= len(panel_b) <= 558
    # all entries should be in 2024-01-02..2026-05-08
    assert panel_b["date"].min() >= pd.Timestamp("2024-01-02")


def test_random_control_ic_near_zero_within_bootstrap_ci(panel_a):
    panel = panel_a.copy()
    rng = np.random.default_rng(123)
    panel[RANDOM_CONTROL] = rng.uniform(-1.0, 1.0, size=len(panel))
    panel["fwd_ret_5_w"] = winsorise(panel["fwd_ret_5"])
    ic, lo, hi = bootstrap_ic_ci(
        panel, RANDOM_CONTROL, "fwd_ret_5_w", n_boot=200, seed=7
    )
    # noise floor: |IC| should be tiny and CI should bracket zero (or be small)
    assert abs(ic) < 0.05
    assert lo < hi  # CI is non-degenerate
    assert (hi - lo) > 0.001


def test_tr_falling_4_leak_collapsed(panel_a):
    """Smoking-gun: tr__tr_falling_4 was -0.290 in v1; must now be near zero."""
    if "tr__tr_falling_4" not in panel_a.columns:
        pytest.skip("tr__tr_falling_4 absent from leak-free matrix")
    sub = panel_a[["tr__tr_falling_4", "fwd_ret_5"]].dropna()
    ic = spearman_ic(
        sub["tr__tr_falling_4"].to_numpy(),
        sub["fwd_ret_5"].to_numpy(),
    )
    assert abs(ic) < 0.10, (
        f"tr__tr_falling_4 IC_A={ic:.4f} still leaky (expected |IC| < 0.10)"
    )


def test_orthogonality_filter_respects_rho_threshold(panel_a, pool_pair):
    pool, _ = pool_pair
    # Take an arbitrary slice of pool and run greedy selection with strict cap
    panel = panel_a.copy()
    panel["fwd_ret_5_w"] = winsorise(panel["fwd_ret_5"])
    candidates = [
        c for c in pool[:60] if c in panel.columns and panel[c].notna().any()
    ]
    selected, rho_mat = greedy_orthogonal_select(
        panel, candidates, rho_max=0.7, top_n=10
    )
    assert 1 <= len(selected) <= 10
    # off-diagonal should all be at most 0.7 in absolute value
    if not rho_mat.empty:
        vals = rho_mat.to_numpy().copy()
        np.fill_diagonal(vals, 0.0)
        assert np.nanmax(np.abs(vals)) <= 0.7 + 1e-9


def test_score_features_well_formed_on_small_pool(panel_a, panel_b, pool_pair):
    pool, _ = pool_pair
    small = pool[:8]
    df = score_features(
        panel_a, panel_b, small, n_boot=100, seed=42, verbose_every=0
    )
    # 8 features + random control row
    assert len(df) == 9
    needed = {
        "feature", "IC_A", "CI_A_lo", "CI_A_hi", "N_A",
        "IC_B", "CI_B_lo", "CI_B_hi", "N_B",
        "abs_IC_A", "sign_consistent", "family",
    }
    assert needed.issubset(df.columns)
    rc = df[df["feature"] == RANDOM_CONTROL].iloc[0]
    assert abs(rc["IC_A"]) < 0.05
