"""Task 4 — Assemble feature_matrix_v2_clean.parquet.

Composition:
  - 23 well-covered tickers from feature_matrix_v3_regime_extended.parquet
    (drop SPX/VIX rows from this set; drop the 8 regime columns)
  - 6 freshly-backfilled tickers from _phase_2_5_per_symbol_2023/{TLT,TSLA,UNH,V,XLF,XOM}.parquet
  - SPX/VIX rows freshly built from yfinance-sourced underlying panels
    via _phase_2_5_per_symbol_2023_yf/{SPX,VIX}.parquet

Schema: exact match to feature_matrix_v2.parquet (371 cols).

Output: /home/user/workspace/optionsr_research/feature_matrix_v2_clean.parquet
Metadata: phase=integrity_rebuild_2026_05_12,
          parent_phase=regime_v0_extended_2026_05_11,
          source_spx_vix=yfinance_unified
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path("/home/user/workspace/optionsr_research")
V2_PATH = REPO / "feature_matrix_v2.parquet"
V3_EXT_PATH = REPO / "feature_matrix_v3_regime_extended.parquet"
BACKFILL_DIR = Path("/home/user/workspace/orats_adapter/_phase_2_5_per_symbol_2023")
SPX_VIX_YF_DIR = Path("/home/user/workspace/orats_adapter/_phase_2_5_per_symbol_2023_yf")
OUT_PATH = REPO / "feature_matrix_v2_clean.parquet"

# 6 freshly-backfilled tickers
FRESH_FALLBACK = ["TLT", "TSLA", "UNH", "V", "XLF", "XOM"]
# Index symbols rebuilt from yfinance
YF_SYMBOLS = ["SPX", "VIX"]

# Regime columns added in v3 — we strip these to recover the v2 schema before
# re-enriching in Task 6.
REGIME_COLS = [
    "regime_bucket_a_gate", "regime_trend", "regime_vol_level",
    "spx_rv_20d", "vix_pctile_252", "spx_rv_traj_10d",
    "spx_ema_trend_signal", "regime_trajectory",
]


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    print("[load] v2 schema reference")
    v2 = pd.read_parquet(V2_PATH)
    v2_cols = list(v2.columns)
    v2_dtypes = {c: v2[c].dtype for c in v2.columns}
    print(f"  v2 cols={len(v2_cols)}")

    print("[load] v3_extended")
    v3 = pd.read_parquet(V3_EXT_PATH)
    v3["date"] = pd.to_datetime(v3["date"])
    print(f"  v3_ext shape={v3.shape}")

    # ---- Block A: 23 well-covered tickers (drop SPX/VIX rows + 6 fallback + drop regime cols)
    drop_from_v3 = set(FRESH_FALLBACK) | set(YF_SYMBOLS)
    block_a = v3[~v3["ticker"].isin(drop_from_v3)].copy()
    # Drop regime columns to recover v2 schema
    block_a = block_a[[c for c in v2_cols if c in block_a.columns]]
    # Re-add any missing v2 cols as NaN (none expected since v3 is superset)
    for c in v2_cols:
        if c not in block_a.columns:
            block_a[c] = pd.NA
    block_a = block_a[v2_cols]
    print(f"[block_a] rows={len(block_a)} tickers={sorted(block_a['ticker'].unique())}")

    # ---- Block B: 6 freshly-backfilled tickers
    block_b_frames = []
    for t in FRESH_FALLBACK:
        path = BACKFILL_DIR / f"{t}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Backfill missing: {path}")
        df = pd.read_parquet(path)
        df["date"] = pd.to_datetime(df["date"])
        # Filter to since 2023-01-03
        df = df[df["date"] >= pd.Timestamp("2023-01-03")]
        # Order columns to match v2
        for c in v2_cols:
            if c not in df.columns:
                df[c] = pd.NA
        df = df[v2_cols]
        block_b_frames.append(df)
        print(f"[block_b/{t}] rows={len(df)} date_min={df['date'].min()} date_max={df['date'].max()}")
    block_b = pd.concat(block_b_frames, axis=0, ignore_index=True)

    # ---- Block C: SPX/VIX from yfinance-sourced panel run
    block_c_frames = []
    for t in YF_SYMBOLS:
        path = SPX_VIX_YF_DIR / f"{t}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"yfinance-sourced SPX/VIX rebuild missing: {path}")
        df = pd.read_parquet(path)
        df["date"] = pd.to_datetime(df["date"])
        df = df[df["date"] >= pd.Timestamp("2023-01-03")]
        for c in v2_cols:
            if c not in df.columns:
                df[c] = pd.NA
        df = df[v2_cols]
        block_c_frames.append(df)
        print(f"[block_c/{t}] rows={len(df)} date_min={df['date'].min()} date_max={df['date'].max()}")
    block_c = pd.concat(block_c_frames, axis=0, ignore_index=True)

    # ---- Concatenate
    panel = pd.concat([block_a, block_b, block_c], axis=0, ignore_index=True)
    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)

    # ---- Dtype enforcement to match v2
    dtype_fixes = []
    for c in v2_cols:
        if c == "date":
            panel[c] = pd.to_datetime(panel[c])
            continue
        target = v2_dtypes[c]
        cur = panel[c].dtype
        if str(cur) == str(target):
            continue
        try:
            panel[c] = panel[c].astype(target)
            dtype_fixes.append((c, str(cur), str(target), "ok"))
        except Exception as e:
            dtype_fixes.append((c, str(cur), str(target), f"fail: {e}"))
    print(f"[dtype] {len(dtype_fixes)} fixes attempted; failures: {sum(1 for x in dtype_fixes if 'fail' in x[3])}")

    print(f"[panel] shape={panel.shape}")
    print(f"[panel] per-ticker rows:")
    print(panel.groupby('ticker').size().sort_values().to_string())

    # ---- Write
    table = pa.Table.from_pandas(panel, preserve_index=False)
    meta = {
        "phase": "integrity_rebuild_2026_05_12",
        "parent_phase": "regime_v0_extended_2026_05_11",
        "source_spx_vix": "yfinance_unified",
        "source_equities": "massive_daily_rolled_via_adapter_v2",
        "source_options": "orats_strikes_via_adapter_v2",
        "block_a_tickers": sorted(set(block_a["ticker"].unique())),
        "block_b_tickers": FRESH_FALLBACK,
        "block_c_tickers": YF_SYMBOLS,
        "v2_schema_cols": str(len(v2_cols)),
        "built_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta_bytes = {k.encode(): str(v).encode() for k, v in meta.items()}
    table = table.replace_schema_metadata(meta_bytes)
    pq.write_table(table, OUT_PATH)
    checksum = md5_file(OUT_PATH)
    print(f"[write] {OUT_PATH} md5={checksum}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
