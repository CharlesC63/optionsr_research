"""Enrich feature_matrix_v2 with the deterministic Regime Tuple v0.

Reads feature_matrix_v2.parquet, reconstructs VIX and SPX daily close from
the existing EMA(5) columns (close = (EMA_t - (1-a)*EMA_{t-1})/a, a=1/3),
computes the regime tuple, broadcasts it onto every (ticker, date) row,
and writes feature_matrix_v3_regime.parquet with phase metadata.

Run:
    python scripts/enrich_feature_matrix_with_regime.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from optionsr_research.features.regime_tuple import (
    broadcast_to_panel,
    compute_regime_tuple,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
V2_PATH = REPO_ROOT / "feature_matrix_v2.parquet"
V3_PATH = REPO_ROOT / "feature_matrix_v3_regime.parquet"


def reconstruct_close_from_ema5(ema5: pd.Series) -> pd.Series:
    """Invert the EMA(5) recursion to recover the underlying close series.

    EMA_t = a * close_t + (1-a) * EMA_{t-1}, with a = 2/(5+1) = 1/3.
    Solving for close_t yields a clean recovery for all rows where the
    prior EMA is available.
    """
    alpha = 2.0 / (5 + 1)
    return (ema5 - (1.0 - alpha) * ema5.shift(1)) / alpha


def main() -> None:
    print(f"[load] {V2_PATH}")
    df = pd.read_parquet(V2_PATH)
    print(f"[load] shape={df.shape} tickers={df['ticker'].nunique()}")

    # Extract per-ticker close from EMA(5) backout.
    vix_rows = df[df["ticker"] == "VIX"].sort_values("date").set_index("date")
    spx_rows = df[df["ticker"] == "SPX"].sort_values("date").set_index("date")

    vix_close = reconstruct_close_from_ema5(vix_rows["b3__ema_5"]).rename("vix_close")
    spx_close = reconstruct_close_from_ema5(spx_rows["b3__ema_5"]).rename("spx_close")

    # Keep the full date range (including leading NaN rows from the EMA
    # backout) so the warmup logic in compute_regime_tuple emits WARMUP
    # categoricals at the head of the panel rather than dropping rows.
    vix_close = vix_close.sort_index()
    spx_close = spx_close.sort_index()
    print(
        f"[close] vix_close n={len(vix_close)} range=[{vix_close.min():.2f}, {vix_close.max():.2f}]"
    )
    print(
        f"[close] spx_close n={len(spx_close)} range=[{spx_close.min():.2f}, {spx_close.max():.2f}]"
    )

    print("[regime] computing tuple")
    regime = compute_regime_tuple(vix_close=vix_close, spx_close=spx_close)
    print(f"[regime] regime rows={len(regime)} columns={list(regime.columns)}")

    print("[regime] broadcasting to panel")
    enriched = broadcast_to_panel(regime, df)
    print(f"[regime] enriched shape={enriched.shape}")

    # Cast regime categoricals to plain string for portable parquet write.
    for c in ("regime_vol_level", "regime_trajectory", "regime_trend"):
        enriched[c] = enriched[c].astype(str)

    # Build pyarrow table with stamped schema metadata.
    table = pa.Table.from_pandas(enriched, preserve_index=False)

    # Carry forward the v2 metadata so downstream consumers can chain phases.
    existing_meta = {}
    try:
        v2_schema = pq.read_schema(V2_PATH)
        if v2_schema.metadata:
            existing_meta = {k.decode(): v.decode() for k, v in v2_schema.metadata.items()}
    except Exception as e:
        print(f"[warn] could not read v2 schema metadata: {e}")

    new_meta = dict(existing_meta)
    new_meta.update(
        {
            "phase": "regime_v0_2026_05_11",
            "regime_axes": "vol_level,trajectory,trend",
            "bucket_a_gate": "enabled",
            "regime_warmup_days": str(252),
            "parent_phase": existing_meta.get("phase", "phase_2_5_2026_05_11"),
            "regime_module": "optionsr_research.features.regime_tuple",
        }
    )

    # pyarrow wants bytes for metadata.
    meta_bytes = {k.encode(): v.encode() for k, v in new_meta.items()}
    table = table.replace_schema_metadata(meta_bytes)

    print(f"[write] {V3_PATH}")
    pq.write_table(table, V3_PATH)

    # Quick post-write sanity.
    back = pd.read_parquet(V3_PATH)
    print(f"[verify] rows={len(back)} cols={len(back.columns)}")
    new_cols = [c for c in back.columns if c.startswith("regime_") or c.startswith("vix_pctile") or c.startswith("spx_rv") or c.startswith("spx_ema_trend")]
    print(f"[verify] new cols ({len(new_cols)}): {new_cols}")
    schema_meta = pq.read_schema(V3_PATH).metadata
    if schema_meta:
        readable = {k.decode(): v.decode() for k, v in schema_meta.items()}
        keys_of_interest = ["phase", "regime_axes", "bucket_a_gate", "regime_warmup_days"]
        print("[verify] regime metadata:", json.dumps({k: readable.get(k) for k in keys_of_interest}, indent=2))


if __name__ == "__main__":
    main()
