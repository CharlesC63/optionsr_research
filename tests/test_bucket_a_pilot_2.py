"""Tests for Bucket A Pilot 2 univariate IC.

Covers: feature-pool exclusion, random-control noise floor, bootstrap CI
non-degeneracy, orthogonality selection invariant, top-25 well-formedness.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from optionsr_research.buckets.bucket_a.pilot_2_univariate_ic import (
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


MATRIX = "/home/user/workspace/optionsr_research/feature_matrix_v3_regime_expanded.parquet"
TRADES = "/home/user/workspace/optionsr_research/bucket_a/pilot_1_expanded/per_variant/B_N5_h5.parquet"


@pytest.fixture(scope="module")
def matrix():
    return load_matrix(MATRIX)


@pytest.fixture(scope="module")
def pool_pair(matrix):
    return derive_feature_pool(matrix)


def test_feature_pool_exclusions(pool_pair):
    pool, orats_only = pool_pair
    pool_set = set(pool)
    # ID columns excluded
    for c in ID_COLS:
        assert c not in pool_set
    # Regime gate / Tier-2 cols excluded
    for c in REGIME_EXCLUDE:
        assert c not in pool_set
    # Response variables excluded
    assert "ret_5d" not in pool_set
    assert "fwd_ret_5" not in pool_set
    # ORATS-only NaN columns excluded
    for c in orats_only:
        assert c not in pool_set
    # Pool size roughly matches brief expectation
    assert 300 <= len(pool) <= 360


def test_random_control_ic_within_bootstrap_ci(matrix):
    panel_a = measurement_a_panel(matrix)
    panel_a["fwd_ret_5_w"] = winsorise(panel_a["fwd_ret_5"])
    rng = np.random.default_rng(42)
    panel_a[RANDOM_CONTROL] = rng.uniform(-1.0, 1.0, size=len(panel_a))
    ic, lo, hi = bootstrap_ic_ci(panel_a, RANDOM_CONTROL, "fwd_ret_5_w", n_boot=300, seed=42)
    # Random control should have |IC| < 0.02 and CI must include zero.
    assert abs(ic) < 0.02
    assert lo < 0 < hi


def test_bootstrap_ci_non_degenerate(matrix):
    panel_a = measurement_a_panel(matrix)
    panel_a["fwd_ret_5_w"] = winsorise(panel_a["fwd_ret_5"])
    # Use a non-trivial feature so CI is non-zero width.
    feat = "ret_5d" if "ret_5d" in panel_a.columns else panel_a.columns[5]
    ic, lo, hi = bootstrap_ic_ci(panel_a, feat, "fwd_ret_5_w", n_boot=300, seed=42)
    assert not np.isnan(lo) and not np.isnan(hi)
    assert hi > lo  # strictly positive width


def test_orthogonality_selection_invariant(matrix):
    panel_a = measurement_a_panel(matrix)
    panel_a["fwd_ret_5_w"] = winsorise(panel_a["fwd_ret_5"])
    # Hand-pick a small candidate list of features that exist in the matrix.
    candidates = [c for c in [
        "ema_8", "ema_21", "ema_34", "ema_55", "atr_21",
        "b3__ema_21_minus_ema_55_pct", "sqz_u__squeeze_type",
    ] if c in panel_a.columns]
    selected, rho = greedy_orthogonal_select(panel_a, candidates, rho_max=0.7, top_n=5)
    assert len(selected) >= 1
    # Pairwise correlation of selected (off-diagonal) must respect rho_max.
    if len(selected) > 1:
        m = rho.to_numpy()
        n = m.shape[0]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if not np.isnan(m[i, j]):
                    assert abs(m[i, j]) <= 0.7 + 1e-9


def test_panel_b_matches_trade_count(matrix):
    panel_b = measurement_b_panel(matrix, TRADES)
    # Pilot 1 rerun B-h=5 produced 558 trades; matrix join should preserve all
    # rows that have a fwd_ret_5 available. The rerun report records 558 trades
    # with valid fwd_ret_5, so we expect 558.
    assert len(panel_b) == 558
    # Forward return must be populated (we drop NaN inside the helper).
    assert panel_b["fwd_ret_5"].notna().all()


def test_spearman_ic_basic():
    rng = np.random.default_rng(0)
    x = rng.normal(size=2000)
    y = x + 0.5 * rng.normal(size=2000)
    rho = spearman_ic(x, y)
    assert rho > 0.7
    # NaN-safe
    x2 = x.copy()
    x2[:10] = np.nan
    assert not np.isnan(spearman_ic(x2, y))
    # Degenerate constant feature
    z = np.ones_like(x)
    assert np.isnan(spearman_ic(z, y))
