"""Assemble feature_matrix_v2_extended.parquet from per-symbol 2023 parquets.

Reads /home/user/workspace/orats_adapter/_phase_2_5_per_symbol_2023/*.parquet
(produced by phase_2_5_batch_runner_2023.py with --since 2023-01-01) and
writes a unified panel matching the feature_matrix_v2 schema with extended
date coverage (2023-01-03 -> 2026-05-08).

Schema metadata is stamped phase=phase_2_5_extended_2026_05_11 with all
provenance flags carried forward.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PER_SYM_DIR = Path("/home/user/workspace/orats_adapter/_phase_2_5_per_symbol_2023")
PER_SYM_FALLBACK_DIR = Path("/home/user/workspace/orats_adapter/_phase_2_5_per_symbol")
V2_PATH = Path("/home/user/workspace/optionsr_research/feature_matrix_v2.parquet")
OUT_PATH = Path("/home/user/workspace/optionsr_research/feature_matrix_v2_extended.parquet")

# 29 PIT tickers (from brief)
PIT_29 = [
    "AAPL", "ABBV", "AMZN", "AVGO", "BRK_B", "COST", "DIA", "GLD", "GOOGL",
    "HD", "IWM", "JNJ", "JPM", "LLY", "MA", "META", "MSFT", "NVDA", "PG",
    "QQQ", "SPX", "SPY", "TLT", "TSLA", "UNH", "V", "VIX", "XLF", "XOM",
]


def main() -> int:
    paths = sorted(PER_SYM_DIR.glob("*.parquet"))
    print(f"[load] found {len(paths)} per-symbol parquets in {PER_SYM_DIR}")
    missing_2023 = [s for s in PIT_29 if not (PER_SYM_DIR / f"{s}.parquet").exists()]
    if missing_2023:
        print(f"[INFO] missing 2023-extended parquets, falling back to 2024 baseline for: {missing_2023}")

    frames = []
    sources = {}
    for sym in PIT_29:
        ext_p = PER_SYM_DIR / f"{sym}.parquet"
        fb_p = PER_SYM_FALLBACK_DIR / f"{sym}.parquet"
        if ext_p.exists():
            df = pd.read_parquet(ext_p)
            sources[sym] = "extended_2023"
        elif fb_p.exists():
            df = pd.read_parquet(fb_p)
            sources[sym] = "baseline_2024_fallback"
        else:
            print(f"[WARN] {sym}: no per-symbol parquet found anywhere; skipping")
            continue
        frames.append(df)
        print(f"  {sym} [{sources[sym]}]: rows={len(df)} cols={len(df.columns)} "
              f"{pd.to_datetime(df['date']).min().date()} -> {pd.to_datetime(df['date']).max().date()}")

    if not frames:
        print("[FATAL] no per-symbol parquets to assemble")
        return 1

    # Reindex columns to v2 schema so the union has the exact same column list.
    v2 = pd.read_parquet(V2_PATH, columns=None)
    v2_cols = list(v2.columns)
    print(f"[ref] v2 columns: {len(v2_cols)}")

    all_cols = list({c for f in frames for c in f.columns})
    extra = [c for c in all_cols if c not in v2_cols]
    missing_cols = [c for c in v2_cols if c not in all_cols]
    print(f"[schema] extra cols in per-sym not in v2: {extra}")
    print(f"[schema] missing cols in per-sym vs v2: {missing_cols}")

    aligned = [f.reindex(columns=v2_cols) for f in frames]
    mart = pd.concat(aligned, axis=0, ignore_index=True)
    mart = mart.sort_values(["ticker", "date"]).reset_index(drop=True)

    print(f"[assemble] mart rows={len(mart)} cols={len(mart.columns)} tickers={mart['ticker'].nunique()}")
    print(f"[assemble] date range {mart['date'].min()} -> {mart['date'].max()}")

    # Stamp metadata
    table = pa.Table.from_pandas(mart, preserve_index=False)
    started = datetime.now(timezone.utc)
    meta = {
        b"adapter_version": b"adapter_v2",
        b"phase": b"phase_2_5_extended_2026_05_11",
        b"parent_phase": b"phase_2_5_2026_05_11",
        b"extended_back_to": b"2023-01-03",
        b"symbols": b",".join(s.encode() for s in sorted(mart["ticker"].unique())),
        b"built_at": started.isoformat().encode(),
        b"options_enabled": b"true",
        b"massive_join_enabled": b"true",
        b"since": b"2023-01-01",
        b"source_per_sym_dir": str(PER_SYM_DIR).encode(),
        b"per_symbol_sources": json.dumps(sources).encode(),
    }
    table = table.replace_schema_metadata(meta)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, OUT_PATH, compression="snappy")
    print(f"[write] {OUT_PATH} size_bytes={OUT_PATH.stat().st_size}")

    # Verify
    back = pd.read_parquet(OUT_PATH)
    print(f"[verify] rows={len(back)} cols={len(back.columns)} tickers={back['ticker'].nunique()}")
    per_ticker = back.groupby("ticker").size()
    print(f"[verify] rows-per-ticker: min={per_ticker.min()} max={per_ticker.max()} mean={per_ticker.mean():.1f}")
    print(per_ticker.sort_values())
    return 0


if __name__ == "__main__":
    sys.exit(main())
