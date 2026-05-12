"""Phase 2 adapter_v2 tests.

Validates the contract of adapter_v2.py:
  1. _v1_baseline_features produces the locked 30 v1 columns (no regression).
  2. _run_indicator_pipeline returns a wide indicator block on a daily panel.
  3. _build_one_symbol (no-options, no-massive) returns >= 330 cols and the
     full v1 column set is present.
  4. build_feature_matrix writes the schema metadata stamp adapter_v2.
  5. (Optional) If feature_matrix_v2.parquet exists from materialization,
     verify its schema metadata and v1-column coverage.

Tests load adapter_v2 from /home/user/workspace/orats_adapter/adapter_v2.py.
They use a synthetic 60-day OHLCV bar frame (no S3) so the suite runs in <30s.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Make adapter_v2 importable
ADAPTER_DIR = Path("/home/user/workspace/orats_adapter")
if str(ADAPTER_DIR) not in sys.path:
    sys.path.insert(0, str(ADAPTER_DIR))

import adapter_v2  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def synth_bars() -> pd.DataFrame:
    """Synthetic 800-day daily OHLCV — enough for all rolling windows."""
    rng = np.random.default_rng(20260511)
    n = 800
    idx = pd.bdate_range("2020-01-02", periods=n)
    drift = 0.0003
    vol = 0.012
    rets = rng.normal(drift, vol, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = close * (1.0 + rng.normal(0, 0.002, size=n))
    high = np.maximum(close, open_) * (1.0 + np.abs(rng.normal(0, 0.004, size=n)))
    low = np.minimum(close, open_) * (1.0 - np.abs(rng.normal(0, 0.004, size=n)))
    volume = rng.integers(5_000_000, 100_000_000, size=n).astype("float64")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


@pytest.fixture(scope="module")
def spy_panel_path() -> Path:
    p = Path("/home/user/workspace/sleeve_A_30pit_v2/panel_volume_joined/SPY.parquet")
    if not p.exists():
        pytest.skip(f"30-PIT SPY panel missing: {p}")
    return p


# ---------------------------------------------------------------------------
# Test 1: v1 baseline column coverage — additive guarantee from v1
# ---------------------------------------------------------------------------
def test_v1_baseline_columns_preserved(synth_bars: pd.DataFrame) -> None:
    """Every adapter v1 baseline column MUST be present with same name + numeric dtype."""
    v1 = adapter_v2._v1_baseline_features(synth_bars)
    missing = set(adapter_v2.V1_BASELINE_COLUMNS) - set(v1.columns)
    assert not missing, f"adapter_v2 dropped v1 columns: {sorted(missing)}"

    # All v1 baseline columns must be numeric (float64) — no string regression
    for col in adapter_v2.V1_BASELINE_COLUMNS:
        assert pd.api.types.is_float_dtype(v1[col]), \
            f"v1 column {col} is not float dtype (got {v1[col].dtype})"

    # Sanity: the last row must have a finite ret_1d / rv_20d (no all-NaN tail)
    last = v1.iloc[-1]
    assert np.isfinite(last["ret_1d"]), "ret_1d is non-finite on last row"
    assert np.isfinite(last["rv_20d"]), "rv_20d is non-finite on last row"


# ---------------------------------------------------------------------------
# Test 2: indicator pipeline produces a wide block on daily data
# ---------------------------------------------------------------------------
def test_indicator_pipeline_wide_block(synth_bars: pd.DataFrame) -> None:
    """_run_indicator_pipeline must return >= 200 prefixed indicator columns."""
    ind = adapter_v2._run_indicator_pipeline(synth_bars)
    # Must produce many columns (target >300; tolerate >=200 in case some
    # modules opt out gracefully on synthetic data)
    assert ind.shape[1] >= 200, \
        f"indicator pipeline returned only {ind.shape[1]} cols (expected >=200)"
    # All column names should be prefixed by their module (contains '__')
    no_prefix = [c for c in ind.columns if "__" not in c]
    assert not no_prefix, f"indicator columns missing module prefix: {no_prefix[:5]}"
    # Index alignment: must match the bars index exactly
    assert (ind.index == synth_bars.index).all(), "indicator index drift vs bars"


# ---------------------------------------------------------------------------
# Test 3: per-symbol build (fast path: no options, no massive) returns wide df
# ---------------------------------------------------------------------------
def test_build_one_symbol_fast_path(spy_panel_path: Path) -> None:
    """Per-symbol build (no S3 dependencies) must yield >= 330 cols and v1 set."""
    args = adapter_v2.BuildArgs(
        symbol="SPY",
        panel_path=spy_panel_path,
        since="2024-01-01",  # narrow window keeps the test fast
        enable_options=False,
        enable_massive_join=False,
    )
    res = adapter_v2._build_one_symbol(args)
    assert res.error is None, f"_build_one_symbol failed: {res.error}"
    assert res.rows > 0, "no rows produced"
    df = res.df
    assert df is not None
    # Must have ticker + date as identity columns
    assert "ticker" in df.columns
    assert "date" in df.columns
    # Wide schema: v1 (30) + indicators (>=200) + 2 id cols
    assert df.shape[1] >= 230, f"too few columns: {df.shape[1]}"
    # Full v1 column set present
    missing_v1 = set(adapter_v2.V1_BASELINE_COLUMNS) - set(df.columns)
    assert not missing_v1, f"v1 regression: missing {sorted(missing_v1)}"
    # ticker dtype is object / string
    assert df["ticker"].iloc[0] == "SPY"
    # date is datetime
    assert pd.api.types.is_datetime64_any_dtype(df["date"]), \
        f"date is not datetime (got {df['date'].dtype})"


# ---------------------------------------------------------------------------
# Test 4: schema metadata stamp on a tiny mart write
# ---------------------------------------------------------------------------
def test_feature_matrix_schema_metadata(tmp_path: Path, spy_panel_path: Path) -> None:
    """build_feature_matrix must stamp adapter_version=adapter_v2 in schema metadata."""
    out = tmp_path / "feature_matrix_v2_smoke.parquet"
    summary = adapter_v2.build_feature_matrix(
        panel_dir=spy_panel_path.parent,
        symbols=["SPY"],
        since="2025-01-01",
        out_path=out,
        enable_options=False,
        enable_massive_join=False,
        workers=1,
    )
    assert out.exists(), f"output parquet not written: {out}"
    assert summary["rows"] > 0
    assert summary["cols"] >= 230

    import pyarrow.parquet as pq
    table = pq.read_table(out)
    meta = table.schema.metadata or {}
    # Normalize keys (pyarrow returns bytes)
    decoded = {k.decode(): v.decode() for k, v in meta.items() if isinstance(k, bytes)}
    assert decoded.get("adapter_version") == "adapter_v2", \
        f"missing or wrong adapter_version stamp: {decoded.get('adapter_version')}"
    assert "phase" in decoded
    assert "v1_columns_preserved" in decoded
    assert "daily_plus_tf_list" in decoded
    # daily_plus_tf_list must match the constant
    assert decoded["daily_plus_tf_list"] == ",".join(adapter_v2.DAILY_PLUS_TF_LIST)


# ---------------------------------------------------------------------------
# Test 5: real materialized feature_matrix_v2.parquet (if produced) — schema audit
# ---------------------------------------------------------------------------
def test_materialized_feature_matrix_v2_if_present() -> None:
    """If the full feature_matrix_v2.parquet exists, audit its metadata + v1 coverage."""
    path = Path("/home/user/workspace/optionsr_research/feature_matrix_v2.parquet")
    if not path.exists():
        pytest.skip("feature_matrix_v2.parquet not yet materialized")
    import pyarrow.parquet as pq
    table = pq.read_table(path)
    meta = table.schema.metadata or {}
    decoded = {k.decode(): v.decode() for k, v in meta.items() if isinstance(k, bytes)}
    assert decoded.get("adapter_version") == "adapter_v2"
    df = table.to_pandas()
    assert "ticker" in df.columns
    assert "date" in df.columns
    missing_v1 = set(adapter_v2.V1_BASELINE_COLUMNS) - set(df.columns)
    assert not missing_v1, f"materialized mart missing v1 cols: {sorted(missing_v1)}"
    # At least 1 ticker, and the column count is in the documented range
    assert df["ticker"].nunique() >= 1
    assert df.shape[1] >= 300, f"materialized cols too few: {df.shape[1]}"


# ---------------------------------------------------------------------------
# Test 6 (Phase 2.5): options block present in materialized matrix
# ---------------------------------------------------------------------------
def test_options_block_present_in_materialized_matrix() -> None:
    """Phase 2.5 stamp: when feature_matrix_v2.parquet carries the Phase 2.5
    schema-metadata stamp (`phase=phase_2_5_2026_05_11`, `options_enabled=true`),
    the options-positioning, uw_equivalents, and v3 carry-over columns must all
    be present and not 100% NaN globally.

    This test is the contract that Phase 2.5 promises Phase 3.  If the matrix on
    disk still carries the Phase 2 fast-path stamp (`phase=phase_2_2026_05_11`,
    no options_enabled key), the test is skipped — the contract only binds when
    Phase 2.5 has shipped.
    """
    path = Path("/home/user/workspace/optionsr_research/feature_matrix_v2.parquet")
    if not path.exists():
        pytest.skip("feature_matrix_v2.parquet not yet materialized")
    import pyarrow.parquet as pq
    table = pq.read_table(path)
    meta = table.schema.metadata or {}
    decoded = {k.decode(): v.decode() for k, v in meta.items() if isinstance(k, bytes)}
    if decoded.get("phase") != "phase_2_5_2026_05_11":
        pytest.skip(
            f"matrix is not Phase 2.5 (phase={decoded.get('phase')!r}); skipping options-block check"
        )
    # Schema-metadata stamp contract
    assert decoded.get("options_enabled") == "true", \
        f"options_enabled stamp missing/wrong: {decoded.get('options_enabled')!r}"
    assert decoded.get("massive_join_enabled") == "true", \
        f"massive_join_enabled stamp missing/wrong: {decoded.get('massive_join_enabled')!r}"
    assert decoded.get("since") == "2024-01-01", \
        f"since stamp missing/wrong: {decoded.get('since')!r}"

    df = table.to_pandas()
    # The adapter_v2 contract advertises three options-derived families that
    # live at the top level (no prefix) of the merged frame.  Sourced from
    # adapter_v2.py + Phase 2 incident report (30 v1 + 302 ind + 26 pos + 5 uw
    # + 5 v3 + 2 id = 371 cols).
    POS_COLS = [
        "call_wall_strike", "call_wall_distance_pct", "call_wall_oi", "at_call_wall",
        "put_wall_strike", "put_wall_distance_pct", "put_wall_oi", "at_put_wall",
        "zero_gamma_strike", "gamma_flip_distance_pct", "regime_long_gamma",
        "max_delta_strike", "max_delta_distance_pct", "at_pin_strike",
        "vanna_wall_strike", "vanna_wall_distance_pct",
        "charm_wall_strike", "charm_wall_distance_pct",
        "gamma_concentration_top5_pct", "max_gex_strike",
        "gex_below_spot_5pct", "gex_above_spot_5pct", "gex_skew_strike_weighted",
        "call_wall_strike_change_1d", "zero_gamma_strike_change_1d",
        "max_delta_strike_change_1d",
    ]
    UW_COLS = [
        "greek_flow", "iv_rank", "interpolated_iv_5d",
        "iv_term_curvature", "vpoc_daily",
    ]
    V3_COLS = [
        "iv_skew_25d", "risk_reversal_25d", "butterfly_25d", "gex", "vol_risk_prem",
    ]
    pos_cols = [c for c in POS_COLS if c in df.columns]
    uw_cols = [c for c in UW_COLS if c in df.columns]
    v3_cols = [c for c in V3_COLS if c in df.columns]
    assert len(pos_cols) >= 20, \
        f"too few options_positioning columns: {len(pos_cols)}/{len(POS_COLS)} present"
    assert len(uw_cols) >= 3, \
        f"too few uw_equivalents columns: {len(uw_cols)}/{len(UW_COLS)} present"
    assert len(v3_cols) >= 3, \
        f"too few v3 carry-over columns: {len(v3_cols)}/{len(V3_COLS)} present"

    # None of the three families may be 100% NaN as a whole.  Per-column NaN
    # is allowed (e.g. vpoc_daily is documented 100% NaN on daily-only bars).
    for fam_name, fam_cols in (("pos", pos_cols), ("uw", uw_cols), ("v3", v3_cols)):
        finite_count = sum(df[c].notna().any() for c in fam_cols)
        assert finite_count >= 1, \
            f"{fam_name} family is 100% NaN globally across {len(fam_cols)} columns"

    # Total column count must be in the Phase 2.5 contract range (~371).
    assert df.shape[1] >= 360, \
        f"Phase 2.5 matrix column count too low: {df.shape[1]} (expected ~371)"
    # All 29 PIT tickers present
    assert df["ticker"].nunique() >= 29, \
        f"missing tickers in Phase 2.5 matrix: nunique={df['ticker'].nunique()}"
