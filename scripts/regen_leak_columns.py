"""Regenerate the 96 leak-classified columns in the v3 regime-expanded matrix.

After the 2026-05-12 patch to `resample_higher_period` (`broadcast_lag=1`
default), the 96 columns under families {qp_projection, sr_aggregate, sr_slot,
tr_aggregate, tr_slot} must be recomputed from raw OHLC. The other 283 CLEAN
columns are preserved BYTE-IDENTICALLY.

Inputs
------
  feature_matrix_v3_regime_expanded.parquet      (89,034 x 379)
  panel_volume_joined/{TICKER}.parquet           (primary OHLC)
  panel_volume_joined_expanded/{TICKER}.parquet  (fallback OHLC)
  bucket_a/leak_audit/column_inventory.parquet   (96 LEAK_* columns)

Outputs
-------
  feature_matrix_v3_regime_expanded_leakfree.parquet   (89,034 x 379)
  bucket_a/leak_audit/regen_hash_audit.parquet         (clean-col hashes)
  bucket_a/leak_audit/regen_log.json                   (per-ticker counts)
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/user/workspace/optionsr_research")
sys.path.insert(0, str(REPO_ROOT / "src"))

from optionsr_research.indicators import quant_pivots
from optionsr_research.indicators.squeeze_rotation_multi_tf import (
    compute_squeeze_rotation_multi_tf,
)
from optionsr_research.indicators.trend_rotation import compute_trend_rotation

DAILY_PLUS_TF_LIST = ["DAY", "TWO_DAYS", "THREE_DAYS", "W", "M", "Q"]

MATRIX_IN = REPO_ROOT / "feature_matrix_v3_regime_expanded.parquet"
MATRIX_OUT = REPO_ROOT / "feature_matrix_v3_regime_expanded_leakfree.parquet"
INVENTORY = REPO_ROOT / "bucket_a/leak_audit/column_inventory.parquet"
HASH_AUDIT = REPO_ROOT / "bucket_a/leak_audit/regen_hash_audit.parquet"
REGEN_LOG = REPO_ROOT / "bucket_a/leak_audit/regen_log.json"

PANEL_DIRS = [
    Path("/home/user/workspace/sleeve_A_30pit_v2/panel_volume_joined"),
    Path("/home/user/workspace/sleeve_A_30pit_v2/panel_volume_joined_expanded"),
]


def _load_ohlc(ticker: str) -> pd.DataFrame | None:
    fname = f"{ticker}.parquet"
    for pd_dir in PANEL_DIRS:
        fpath = pd_dir / fname
        if fpath.exists():
            df = pd.read_parquet(fpath)
            df = df[["date", "open", "high", "low", "close", "volume"]].copy()
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date").drop_duplicates("date", keep="last")
            df = df.set_index("date")
            return df
    return None


def _hash_cols(df: pd.DataFrame, cols: list[str]) -> dict[str, str]:
    out = {}
    for c in cols:
        h = hashlib.sha256(
            pd.util.hash_pandas_object(df[c], index=False).values.tobytes()
        ).hexdigest()
        out[c] = h
    return out


def main() -> None:
    t0 = time.time()
    print("=== Bucket A leak-column regen ===", flush=True)

    inv = pd.read_parquet(INVENTORY)
    leak_cols = inv[inv["classification"].isin(["LEAK_HIGH", "LEAK_LOW"])][
        "column_name"
    ].tolist()
    print(f"Loaded inventory: {len(leak_cols)} leak columns", flush=True)
    assert len(leak_cols) == 96, f"Expected 96 leak columns, got {len(leak_cols)}"

    print(f"Reading source matrix {MATRIX_IN.name}...", flush=True)
    matrix = pd.read_parquet(MATRIX_IN)
    print(f"  shape: {matrix.shape}", flush=True)
    assert matrix.shape == (89034, 379), f"Unexpected shape {matrix.shape}"
    matrix["date"] = pd.to_datetime(matrix["date"])

    # Snapshot clean-column hashes BEFORE regen for parity check.
    clean_cols = [c for c in matrix.columns if c not in leak_cols]
    print(f"Hashing {len(clean_cols)} CLEAN cols (pre-regen)...", flush=True)
    pre_hashes = _hash_cols(matrix, clean_cols)

    # Build per-ticker recomputation.
    tickers = sorted(matrix["ticker"].unique())
    print(f"Recomputing leak cols across {len(tickers)} tickers...", flush=True)

    # Each ticker yields a DataFrame indexed by (ticker, date) with the 96
    # leak columns. Concatenate at the end and assign back.
    chunks: list[pd.DataFrame] = []
    log: dict[str, dict] = {}

    # Pre-compute the column families we expect to emit; the indicator
    # functions return un-prefixed columns, so prefix here to match matrix.
    leak_tr = sorted([c for c in leak_cols if c.startswith("tr__")])
    leak_sr = sorted([c for c in leak_cols if c.startswith("sr__")])
    leak_qp = sorted([c for c in leak_cols if c.startswith("qp__")])

    for ti, t in enumerate(tickers, 1):
        ohlc = _load_ohlc(t)
        if ohlc is None or ohlc.empty:
            print(f"  [{ti}/{len(tickers)}] {t}: NO PANEL DATA -> NaN", flush=True)
            log[t] = {"rows": 0, "status": "missing_panel"}
            # Build an all-NaN frame matching the matrix slice for this ticker
            sub = matrix[matrix["ticker"] == t][["ticker", "date"]].copy()
            for c in leak_cols:
                sub[c] = np.nan
            chunks.append(sub)
            continue

        # Limit OHLC to dates strictly <= matrix max date to mirror the
        # adapter's per-ticker computation; warmup is allowed to start
        # before the matrix window (so EMA(slow=10) at Q has converged).
        max_date_in_matrix = matrix[matrix["ticker"] == t]["date"].max()
        if pd.notna(max_date_in_matrix):
            ohlc = ohlc.loc[: max_date_in_matrix]

        if len(ohlc) < 30:
            print(f"  [{ti}/{len(tickers)}] {t}: only {len(ohlc)} bars -> NaN", flush=True)
            log[t] = {"rows": len(ohlc), "status": "short_panel"}
            sub = matrix[matrix["ticker"] == t][["ticker", "date"]].copy()
            for c in leak_cols:
                sub[c] = np.nan
            chunks.append(sub)
            continue

        # Compute the three indicators on full warmup-bearing OHLC.
        tr_df = compute_trend_rotation(ohlc, tf_list=DAILY_PLUS_TF_LIST)
        sr_df = compute_squeeze_rotation_multi_tf(ohlc, tf_list=DAILY_PLUS_TF_LIST)
        qp_df = quant_pivots.compute(ohlc)  # default analysis_period for daily

        # Prefix columns to match matrix naming convention.
        tr_df = tr_df.rename(columns={c: f"tr__{c}" for c in tr_df.columns})
        sr_df = sr_df.rename(columns={c: f"sr__{c}" for c in sr_df.columns})
        qp_df = qp_df.rename(columns={c: f"qp__{c}" for c in qp_df.columns})

        # Select only the leak columns we need.
        tr_sel = tr_df[[c for c in leak_tr if c in tr_df.columns]]
        sr_sel = sr_df[[c for c in leak_sr if c in sr_df.columns]]
        qp_sel = qp_df[[c for c in leak_qp if c in qp_df.columns]]

        # Sanity: report missing
        missing_tr = [c for c in leak_tr if c not in tr_df.columns]
        missing_sr = [c for c in leak_sr if c not in sr_df.columns]
        missing_qp = [c for c in leak_qp if c not in qp_df.columns]
        if missing_tr or missing_sr or missing_qp:
            print(
                f"  [{ti}/{len(tickers)}] {t}: MISSING expected cols "
                f"tr={missing_tr} sr={missing_sr} qp={missing_qp}",
                flush=True,
            )

        # Join into one frame indexed by date.
        combined = pd.concat([tr_sel, sr_sel, qp_sel], axis=1)
        combined.index.name = "date"
        combined = combined.reset_index()
        combined["ticker"] = t

        # Restrict to the matrix's (ticker, date) keys so the merge is exact.
        keys = matrix[matrix["ticker"] == t][["ticker", "date"]]
        merged = keys.merge(combined, on=["ticker", "date"], how="left")

        # Fill any cols still missing with NaN (e.g. dtype-only mismatches).
        for c in leak_cols:
            if c not in merged.columns:
                merged[c] = np.nan
        merged = merged[["ticker", "date"] + leak_cols]
        chunks.append(merged)
        log[t] = {
            "rows": len(merged),
            "tr_cols": len(tr_sel.columns),
            "sr_cols": len(sr_sel.columns),
            "qp_cols": len(qp_sel.columns),
            "status": "ok",
        }
        if ti % 10 == 0 or ti == len(tickers):
            elapsed = time.time() - t0
            print(
                f"  [{ti}/{len(tickers)}] {t}: ok ({elapsed:.1f}s elapsed)",
                flush=True,
            )

    print("Concatenating ticker chunks...", flush=True)
    regen = pd.concat(chunks, axis=0, ignore_index=True)
    # Ensure same row order as matrix.
    matrix_key = matrix[["ticker", "date"]].copy()
    matrix_key["_orig_idx"] = np.arange(len(matrix_key))
    regen = regen.merge(matrix_key, on=["ticker", "date"], how="left")
    regen = regen.sort_values("_orig_idx").drop(columns="_orig_idx").reset_index(drop=True)

    assert len(regen) == len(matrix), (
        f"Regen length mismatch: {len(regen)} vs matrix {len(matrix)}"
    )
    # Verify the (ticker, date) join is byte-perfect with matrix order.
    assert (regen["ticker"].values == matrix["ticker"].values).all()
    assert (regen["date"].values == matrix["date"].values).all()

    # Build new matrix: copy original then overwrite the 96 leak cols.
    print("Building leak-free matrix...", flush=True)
    out = matrix.copy()
    for c in leak_cols:
        # Match original dtype if possible.
        orig_dtype = matrix[c].dtype
        new_vals = regen[c].values
        try:
            out[c] = pd.Series(new_vals, index=out.index).astype(orig_dtype)
        except (TypeError, ValueError):
            # Fallback: preserve numeric, allowing pandas to widen to float64.
            out[c] = pd.Series(new_vals, index=out.index)

    # Hash check: ALL clean cols byte-identical pre vs post.
    print(f"Verifying {len(clean_cols)} CLEAN columns are byte-identical...", flush=True)
    post_hashes = _hash_cols(out, clean_cols)
    mismatches = [c for c in clean_cols if pre_hashes[c] != post_hashes[c]]
    if mismatches:
        print(f"  MISMATCHES ({len(mismatches)}):", mismatches[:10], flush=True)
        raise SystemExit("Clean-column hash mismatch -- abort.")
    print("  All clean cols preserved byte-identically.", flush=True)

    # Persist artifacts.
    print(f"Writing matrix to {MATRIX_OUT.name}...", flush=True)
    out.to_parquet(MATRIX_OUT, index=False)
    print(f"  bytes: {MATRIX_OUT.stat().st_size:,}", flush=True)

    pd.DataFrame(
        {"column": clean_cols, "hash": [pre_hashes[c] for c in clean_cols]}
    ).to_parquet(HASH_AUDIT, index=False)

    with REGEN_LOG.open("w") as fh:
        json.dump(
            {
                "tickers_processed": len(tickers),
                "leak_columns": len(leak_cols),
                "clean_columns": len(clean_cols),
                "output_shape": list(out.shape),
                "elapsed_seconds": time.time() - t0,
                "per_ticker": log,
            },
            fh,
            indent=2,
            default=str,
        )

    print(
        f"=== Done in {time.time() - t0:.1f}s. shape={out.shape} ===", flush=True
    )


if __name__ == "__main__":
    main()
