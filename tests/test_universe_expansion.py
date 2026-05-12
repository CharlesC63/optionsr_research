"""Universe expansion integrity tests for feature_matrix_v3_regime_expanded.parquet.

Eight tests covering row counts, NaN structure for new tickers, equity-side
coverage, regime broadcast consistency, gate boolean type, per-ticker date
continuity, per-date ticker-count consistency, and EMA(5) close-reconstruct
sanity against Massive raw close.
"""
from __future__ import annotations
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path("/home/user/workspace/optionsr_research")
MATRIX_PATH = REPO_ROOT / "feature_matrix_v3_regime_expanded.parquet"
ADD_LIST_PATH = REPO_ROOT / "data" / "expanded_universe_2026_05_12.txt"
PANEL_DIR = Path("/home/user/workspace/sleeve_A_30pit_v2/panel_volume_joined_expanded")

RETAINED_27 = {
    "AAPL", "ABBV", "AMZN", "AVGO", "BRK_B", "COST", "GLD", "GOOGL", "HD",
    "IWM", "JNJ", "JPM", "LLY", "MA", "META", "MSFT", "NVDA", "PG", "QQQ",
    "SPX", "SPY", "TLT", "TSLA", "UNH", "V", "XLF", "XOM",
}

# ORATS option columns that MUST be NaN for new tickers
ORATS_OPTION_COLS = [
    "at_call_wall", "at_pin_strike", "at_put_wall", "butterfly_25d",
    "call_wall_distance_pct", "call_wall_oi", "call_wall_strike",
    "call_wall_strike_change_1d", "charm_wall_distance_pct",
    "charm_wall_strike", "gamma_concentration_top5_pct",
    "gamma_flip_distance_pct", "gex", "gex_above_spot_5pct",
    "gex_below_spot_5pct", "gex_skew_strike_weighted", "greek_flow",
    "interpolated_iv_5d", "iv_rank", "iv_skew_25d", "iv_term_curvature",
    "massive_volume", "max_delta_distance_pct", "max_delta_strike",
    "max_delta_strike_change_1d", "max_gex_strike", "put_wall_distance_pct",
    "put_wall_oi", "put_wall_strike", "regime_long_gamma",
    "risk_reversal_25d", "vanna_wall_distance_pct", "vanna_wall_strike",
    "vol_risk_prem", "vpoc_daily", "zero_gamma_strike",
    "zero_gamma_strike_change_1d",
]

EQUITY_EMA_COLS = ["b3__ema_5", "b3__ema_8", "b3__ema_21", "b3__ema_34", "b3__ema_55"]


@pytest.fixture(scope="module")
def matrix() -> pd.DataFrame:
    return pd.read_parquet(MATRIX_PATH)


@pytest.fixture(scope="module")
def add_tickers() -> set[str]:
    return {
        line.strip() for line in ADD_LIST_PATH.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }


def test_01_row_count_within_tolerance(matrix: pd.DataFrame, add_tickers: set[str]):
    """Row count = 27_old * (840 or 834 for BRK_B) + N_new * 840 within +/-1%."""
    # Old part: BRK_B has 834 rows; the other 26 have 840
    expected_old = 26 * 840 + 1 * 834  # = 21,840 + 834 = 22,674
    expected_new = len(add_tickers) * 840
    expected_total = expected_old + expected_new
    actual = len(matrix)
    tol = max(1, int(expected_total * 0.01))
    assert abs(actual - expected_total) <= tol, (
        f"row count {actual} not within {tol} of expected {expected_total} "
        f"(old={expected_old}, new={expected_new})"
    )


def test_02_orats_cols_all_nan_for_new_tickers(matrix: pd.DataFrame, add_tickers: set[str]):
    """No new ticker has any non-null in the 37 ORATS option columns."""
    new = matrix[matrix["ticker"].isin(add_tickers)]
    for col in ORATS_OPTION_COLS:
        if col not in matrix.columns:
            continue
        n_nonnull = new[col].notna().sum()
        assert n_nonnull == 0, (
            f"col {col} has {n_nonnull} non-null values for new tickers; "
            f"expected all NaN"
        )


def test_03_new_tickers_full_equity_ema_coverage_in_ic_window(
    matrix: pd.DataFrame, add_tickers: set[str]
):
    """EMA(5/8/21/34/55) all non-null for new tickers on 2024-01-02 onward."""
    ic_start = pd.Timestamp("2024-01-02")
    new = matrix[(matrix["ticker"].isin(add_tickers)) & (matrix["date"] >= ic_start)]
    for col in EQUITY_EMA_COLS:
        n_null = new[col].isna().sum()
        assert n_null == 0, (
            f"col {col} has {n_null} null values for new tickers in IC window; "
            f"expected zero"
        )


def test_04_regime_cells_identical_old_vs_new(matrix: pd.DataFrame, add_tickers: set[str]):
    """Regime cell on 2024-06-14 (closest trading day to 2024-06-15) is identical
    for an old ticker (AAPL) and a new ticker (AMD)."""
    sample = pd.Timestamp("2024-06-14")
    regime_cols = [
        "regime_vol_level", "regime_trajectory", "regime_trend",
        "regime_bucket_a_gate", "vix_pctile_252",
        "spx_rv_20d", "spx_rv_traj_10d", "spx_ema_trend_signal",
    ]
    aapl = matrix[(matrix["ticker"] == "AAPL") & (matrix["date"] == sample)]
    amd = matrix[(matrix["ticker"] == "AMD") & (matrix["date"] == sample)]
    assert len(aapl) == 1 and len(amd) == 1, "missing rows for sample date"
    for c in regime_cols:
        a = aapl[c].iloc[0]
        b = amd[c].iloc[0]
        if isinstance(a, float) and math.isnan(a) and math.isnan(b):
            continue
        assert a == b, f"regime col {c} mismatch on {sample.date()}: AAPL={a} AMD={b}"


def test_05_bucket_a_gate_is_boolean_for_all_rows(matrix: pd.DataFrame):
    """regime_bucket_a_gate exists and is boolean for all rows."""
    assert "regime_bucket_a_gate" in matrix.columns
    col = matrix["regime_bucket_a_gate"]
    # Must be bool dtype OR all values are bool/None
    if col.dtype == bool:
        return
    unique_types = {type(v).__name__ for v in col.dropna().unique()}
    assert unique_types.issubset({"bool", "bool_"}), (
        f"regime_bucket_a_gate has non-bool values: {unique_types}"
    )


def test_06_per_ticker_date_continuity(matrix: pd.DataFrame):
    """No gaps > 4 calendar days within each ticker's series, with one
    documented exception: BRK_B has a 13-day symbol-transition gap around
    2025-01-06 (834 rows total). The brief explicitly says to preserve that.
    """
    allowed = {("BRK_B", "2025-01-06")}
    bad: list[tuple[str, str, int]] = []
    for ticker, g in matrix.groupby("ticker"):
        dates = g["date"].sort_values().tolist()
        for i in range(1, len(dates)):
            gap_days = (dates[i] - dates[i - 1]).days
            if gap_days > 4 and (ticker, str(dates[i].date())) not in allowed:
                bad.append((ticker, str(dates[i].date()), gap_days))
    assert not bad, f"date-gap violations (>4 cal-days): {bad[:10]}"


def test_07_per_date_ticker_count_consistency(matrix: pd.DataFrame):
    """Per-date ticker count is consistent within +/-2 across the IC window."""
    ic_start = pd.Timestamp("2024-01-02")
    ic_end = pd.Timestamp("2026-05-08")
    ic = matrix[(matrix["date"] >= ic_start) & (matrix["date"] <= ic_end)]
    counts = ic.groupby("date")["ticker"].nunique()
    median = int(counts.median())
    spread_low = (counts < median - 2).sum()
    spread_high = (counts > median + 2).sum()
    assert spread_low == 0 and spread_high == 0, (
        f"date counts not within +/-2 of median {median}: "
        f"low-violations={spread_low}, high-violations={spread_high}, "
        f"min={counts.min()}, max={counts.max()}"
    )


def test_08_b3_ema_5_close_reconstruct_matches_massive_raw(matrix: pd.DataFrame):
    """b3__ema_5 close-reconstruction on 2023-01-10 matches Massive raw close
    to <0.001% for 3 random new tickers.

    Reconstruction: close = (ema5_t - (1-alpha) * ema5_{t-1}) / alpha
    where alpha = 2 / (5 + 1) = 1/3.
    """
    import random
    rng = random.Random(42)
    add_tickers_list = sorted([
        line.strip() for line in ADD_LIST_PATH.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ])
    sample_tickers = rng.sample(add_tickers_list, 3)
    alpha = 2.0 / (5 + 1)
    sample_date = pd.Timestamp("2023-01-10")  # ~5 trading days after start so EMA5 is mature
    for ticker in sample_tickers:
        sub = matrix[matrix["ticker"] == ticker].sort_values("date").reset_index(drop=True)
        idx = sub.index[sub["date"] == sample_date]
        assert len(idx) == 1, f"{ticker}: no row for {sample_date.date()}"
        i = int(idx[0])
        ema_t = sub.loc[i, "b3__ema_5"]
        ema_tm1 = sub.loc[i - 1, "b3__ema_5"]
        close_reconstructed = (ema_t - (1.0 - alpha) * ema_tm1) / alpha

        panel = pd.read_parquet(PANEL_DIR / f"{ticker}.parquet")
        ref = panel.loc[panel["date"] == sample_date, "close"].iloc[0]
        rel_err = abs(close_reconstructed - ref) / abs(ref)
        assert rel_err < 1e-5, (
            f"{ticker} on {sample_date.date()}: reconstructed close "
            f"{close_reconstructed:.6f} vs Massive raw {ref:.6f}, "
            f"rel_err={rel_err:.2e}"
        )


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
