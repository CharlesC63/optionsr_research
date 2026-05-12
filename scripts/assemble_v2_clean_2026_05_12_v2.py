"""Task 4 v2 — Assemble feature_matrix_v2_clean.parquet.

Composition:
  Block A: 21 equity tickers from feature_matrix_v3_regime_extended.parquet
           (29 universe minus 6 backfill minus SPX/VIX), filtered to v2's
           371-col schema (drop the 8 regime columns).
  Block B: 6 freshly-backfilled tickers from
           _phase_2_5_per_symbol_2023_backfill/{TLT,TSLA,UNH,V,XLF,XOM}.parquet
  Block C: SPX rows built from yfinance OHLC panel via adapter_v2
           (options disabled in the rebuild for memory safety); option-derived
           columns and 'massive_volume', 'vpoc_daily' are merged in from the
           existing v3_extended SPX rows.
  Block D: VIX rows built from yfinance OHLC panel via adapter_v2;
           the lone missing column ('massive_volume') is filled with the
           existing v3_extended VIX value (0 on all dates).

The Massive-derived SPX/VIX values currently in v3_extended for the equity-
indicator columns are discarded and replaced with the yfinance-derived ones.
Option-derived columns are preserved (same ORATS source as before).

Output: /home/user/workspace/optionsr_research/feature_matrix_v2_clean.parquet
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
BACKFILL_DIR = Path("/home/user/workspace/orats_adapter/_phase_2_5_per_symbol_2023_backfill")
YF_DIR = Path("/home/user/workspace/orats_adapter/_phase_2_5_per_symbol_2023_yf")
OUT_PATH = REPO / "feature_matrix_v2_clean.parquet"
META_OUT = REPO / "data" / "feature_matrix_v2_clean.meta.json"

FRESH_FALLBACK = ["TLT", "TSLA", "UNH", "V", "XLF", "XOM"]
YF_SYMBOLS = ["SPX", "VIX"]

REGIME_COLS = [
    "regime_bucket_a_gate", "regime_trend", "regime_vol_level",
    "spx_rv_20d", "vix_pctile_252", "spx_rv_traj_10d",
    "spx_ema_trend_signal", "regime_trajectory",
]


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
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

    # ---- Block A: 21 equity tickers from v3_extended (drop 6 fallback + SPX/VIX) -----
    drop_from_v3 = set(FRESH_FALLBACK) | set(YF_SYMBOLS)
    block_a = v3[~v3["ticker"].isin(drop_from_v3)].copy()
    # Drop regime columns to recover v2 schema
    block_a = block_a[[c for c in v2_cols if c in block_a.columns]]
    # Re-add any missing v2 cols as NaN (none expected)
    for c in v2_cols:
        if c not in block_a.columns:
            block_a[c] = pd.NA
    block_a = block_a[v2_cols]
    block_a_tickers = sorted(block_a["ticker"].unique())
    print(f"[block_a] rows={len(block_a)} tickers={block_a_tickers}")

    # ---- Block B: 6 freshly-backfilled tickers -----
    block_b_frames = []
    for t in FRESH_FALLBACK:
        path = BACKFILL_DIR / f"{t}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Backfill missing: {path}")
        df = pd.read_parquet(path)
        df["date"] = pd.to_datetime(df["date"])
        df = df[df["date"] >= pd.Timestamp("2023-01-03")]
        for c in v2_cols:
            if c not in df.columns:
                df[c] = pd.NA
        df = df[v2_cols]
        block_b_frames.append(df)
        print(f"[block_b/{t}] rows={len(df)} date_min={df['date'].min()} date_max={df['date'].max()}")
    block_b = pd.concat(block_b_frames, axis=0, ignore_index=True)

    # ---- Block C: SPX rebuilt from yfinance OHLC + options merged from v3_extended -----
    spx_yf_path = YF_DIR / "SPX_no_options.parquet"
    if not spx_yf_path.exists():
        raise FileNotFoundError(f"SPX yf rebuild missing: {spx_yf_path}")
    spx_new = pd.read_parquet(spx_yf_path)
    spx_new["date"] = pd.to_datetime(spx_new["date"])
    spx_new = spx_new[spx_new["date"] >= pd.Timestamp("2023-01-03")].copy()

    # v3_extended SPX rows for option columns
    v3_spx = v3[v3["ticker"] == "SPX"].copy()
    v3_spx["date"] = pd.to_datetime(v3_spx["date"])

    # Identify columns in v2 missing from spx_new -> these must come from v3_spx
    missing_from_spx_new = [c for c in v2_cols if c not in spx_new.columns]
    print(f"[block_c/SPX] columns missing from yf rebuild (will merge from v3): {len(missing_from_spx_new)}")
    # Merge on (ticker, date)
    spx_merge = spx_new.merge(
        v3_spx[["ticker", "date"] + [c for c in missing_from_spx_new if c in v3_spx.columns]],
        on=["ticker", "date"], how="left",
    )
    # For any still-missing v2 columns, fill NaN
    for c in v2_cols:
        if c not in spx_merge.columns:
            spx_merge[c] = pd.NA
    block_c_spx = spx_merge[v2_cols]
    print(f"[block_c/SPX] rows={len(block_c_spx)} date_min={block_c_spx['date'].min()} date_max={block_c_spx['date'].max()}")

    # ---- Block D: VIX rebuilt from yfinance OHLC; massive_volume from v3_extended VIX -----
    vix_yf_path = YF_DIR / "VIX.parquet"
    if not vix_yf_path.exists():
        raise FileNotFoundError(f"VIX yf rebuild missing: {vix_yf_path}")
    vix_new = pd.read_parquet(vix_yf_path)
    vix_new["date"] = pd.to_datetime(vix_new["date"])
    vix_new = vix_new[vix_new["date"] >= pd.Timestamp("2023-01-03")].copy()

    v3_vix = v3[v3["ticker"] == "VIX"].copy()
    v3_vix["date"] = pd.to_datetime(v3_vix["date"])

    missing_from_vix_new = [c for c in v2_cols if c not in vix_new.columns]
    print(f"[block_d/VIX] columns missing from yf rebuild (will merge from v3): {len(missing_from_vix_new)}")
    vix_merge = vix_new.merge(
        v3_vix[["ticker", "date"] + [c for c in missing_from_vix_new if c in v3_vix.columns]],
        on=["ticker", "date"], how="left",
    )
    for c in v2_cols:
        if c not in vix_merge.columns:
            vix_merge[c] = pd.NA
    block_d_vix = vix_merge[v2_cols]
    print(f"[block_d/VIX] rows={len(block_d_vix)} date_min={block_d_vix['date'].min()} date_max={block_d_vix['date'].max()}")

    # ---- Concatenate -----
    panel = pd.concat([block_a, block_b, block_c_spx, block_d_vix], axis=0, ignore_index=True)
    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)

    # ---- Dtype enforcement -----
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
    print(f"[dtype] {len(dtype_fixes)} fixes attempted; "
          f"failures: {sum(1 for x in dtype_fixes if 'fail' in x[3])}")

    print(f"[panel] shape={panel.shape}")
    print(f"[panel] per-ticker rows:")
    print(panel.groupby("ticker").size().sort_values().to_string())

    # ---- Write -----
    table = pa.Table.from_pandas(panel, preserve_index=False)
    meta = {
        "phase": "integrity_rebuild_2026_05_12",
        "parent_phase": "regime_v0_extended_2026_05_11",
        "source_spx_vix": "yfinance_unified",
        "source_equities": "massive_daily_rolled_via_adapter_v2",
        "source_options": "orats_strikes_via_adapter_v2",
        "block_a_tickers": ",".join(sorted(block_a["ticker"].unique())),
        "block_b_tickers": ",".join(FRESH_FALLBACK),
        "block_c_d_tickers": ",".join(YF_SYMBOLS),
        "spx_option_cols_from_v3_ext": str(len(missing_from_spx_new)),
        "vix_option_cols_from_v3_ext": str(len(missing_from_vix_new)),
        "v2_schema_cols": str(len(v2_cols)),
        "built_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta_bytes = {k.encode(): str(v).encode() for k, v in meta.items()}
    table = table.replace_schema_metadata(meta_bytes)
    pq.write_table(table, OUT_PATH)
    checksum = md5_file(OUT_PATH)
    sidecar = {
        **meta,
        "out_path": str(OUT_PATH),
        "md5": checksum,
        "row_count": int(len(panel)),
        "col_count": int(panel.shape[1]),
        "per_ticker_rows": panel.groupby("ticker").size().to_dict(),
        "date_min": str(panel["date"].min()),
        "date_max": str(panel["date"].max()),
    }
    META_OUT.write_text(json.dumps(sidecar, indent=2, default=str))
    print(f"[write] {OUT_PATH} md5={checksum}")
    print(f"[meta] {META_OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
