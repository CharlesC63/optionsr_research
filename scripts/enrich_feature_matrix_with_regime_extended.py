"""Enrich feature_matrix_v2_extended with the deterministic Regime Tuple v0.

Mirror of enrich_feature_matrix_with_regime.py but reads the extended panel
and writes feature_matrix_v3_regime_extended.parquet. Metadata stamp:
phase=regime_v0_extended_2026_05_11, parent_phase=regime_v0_2026_05_11,
extended_back_to=2023-01-03.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path("/home/user/workspace/optionsr_research")
sys.path.insert(0, str(REPO_ROOT / "src"))

from optionsr_research.features.regime_tuple import (  # noqa: E402
    broadcast_to_panel,
    compute_regime_tuple,
)

V2_PATH = REPO_ROOT / "feature_matrix_v2_extended.parquet"
V3_PATH = REPO_ROOT / "feature_matrix_v3_regime_extended.parquet"


def reconstruct_close_from_ema5(ema5: pd.Series) -> pd.Series:
    alpha = 2.0 / (5 + 1)
    return (ema5 - (1.0 - alpha) * ema5.shift(1)) / alpha


def main() -> int:
    print(f"[load] {V2_PATH}")
    df = pd.read_parquet(V2_PATH)
    print(f"[load] shape={df.shape} tickers={df['ticker'].nunique()}")

    vix_rows = df[df["ticker"] == "VIX"].sort_values("date").set_index("date")
    spx_rows = df[df["ticker"] == "SPX"].sort_values("date").set_index("date")

    vix_close = reconstruct_close_from_ema5(vix_rows["b3__ema_5"]).rename("vix_close")
    spx_close = reconstruct_close_from_ema5(spx_rows["b3__ema_5"]).rename("spx_close")

    vix_close = vix_close.sort_index()
    spx_close = spx_close.sort_index()
    print(f"[close] vix_close n={len(vix_close)} range=[{vix_close.min():.2f}, {vix_close.max():.2f}]")
    print(f"[close] spx_close n={len(spx_close)} range=[{spx_close.min():.2f}, {spx_close.max():.2f}]")

    print("[regime] computing tuple")
    regime = compute_regime_tuple(vix_close=vix_close, spx_close=spx_close)
    print(f"[regime] rows={len(regime)} columns={list(regime.columns)}")

    enriched = broadcast_to_panel(regime, df)
    print(f"[regime] enriched shape={enriched.shape}")

    for c in ("regime_vol_level", "regime_trajectory", "regime_trend"):
        enriched[c] = enriched[c].astype(str)

    table = pa.Table.from_pandas(enriched, preserve_index=False)

    existing_meta = {}
    try:
        v2_schema = pq.read_schema(V2_PATH)
        if v2_schema.metadata:
            existing_meta = {k.decode(): v.decode() for k, v in v2_schema.metadata.items()}
    except Exception as e:
        print(f"[warn] could not read v2 schema metadata: {e}")

    new_meta = dict(existing_meta)
    new_meta.update({
        "phase": "regime_v0_extended_2026_05_11",
        "regime_axes": "vol_level,trajectory,trend",
        "bucket_a_gate": "enabled",
        "regime_warmup_days": str(252),
        "parent_phase": "regime_v0_2026_05_11",
        "extended_back_to": "2023-01-03",
        "regime_module": "optionsr_research.features.regime_tuple",
    })
    meta_bytes = {k.encode(): v.encode() for k, v in new_meta.items()}
    table = table.replace_schema_metadata(meta_bytes)

    print(f"[write] {V3_PATH}")
    pq.write_table(table, V3_PATH)

    back = pd.read_parquet(V3_PATH)
    print(f"[verify] rows={len(back)} cols={len(back.columns)}")
    new_cols = [c for c in back.columns
                if c.startswith("regime_") or c.startswith("vix_pctile")
                or c.startswith("spx_rv") or c.startswith("spx_ema_trend")]
    print(f"[verify] new cols ({len(new_cols)}): {new_cols}")

    schema_meta = pq.read_schema(V3_PATH).metadata
    if schema_meta:
        readable = {k.decode(): v.decode() for k, v in schema_meta.items()}
        keys = ["phase", "parent_phase", "extended_back_to", "regime_axes",
                "bucket_a_gate", "regime_warmup_days"]
        print("[verify] metadata:",
              json.dumps({k: readable.get(k) for k in keys}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
