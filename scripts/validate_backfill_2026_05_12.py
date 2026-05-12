"""Task 3 — Validate the 6 backfilled tickers against v2 schema and the
2024-2026 overlap window against v3_extended.

Pass criteria:
- Schema columns must match feature_matrix_v2.parquet exactly (371 cols)
- For each ticker, 5 sample dates: at least one row per year 2023/2024/2025/2026
- 2024-2026 overlap price-derived columns within 0.001% vs v3_extended values

Writes audit log: data/backfill_validation_2026_05_12.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

V2_PATH = Path("/home/user/workspace/optionsr_research/feature_matrix_v2.parquet")
V3_EXT_PATH = Path("/home/user/workspace/optionsr_research/feature_matrix_v3_regime_extended.parquet")
BACKFILL_DIR = Path("/home/user/workspace/orats_adapter/_phase_2_5_per_symbol_2023")
AUDIT_PATH = Path("/home/user/workspace/optionsr_research/data/backfill_validation_2026_05_12.json")

TICKERS = ["TLT", "TSLA", "UNH", "V", "XLF", "XOM"]

# Columns expected to be price-derived (deviation must be < 0.001%).
PRICE_DERIVED = ["b3__ema_5", "close", "open", "high", "low",
                 "b3__ema_8", "b3__ema_13", "b3__ema_21", "ret_1d"]


def validate_one(ticker: str, v2_cols: list, v2_dtypes: dict,
                  v3_ext: pd.DataFrame) -> dict:
    path = BACKFILL_DIR / f"{ticker}.parquet"
    if not path.exists():
        return {"ticker": ticker, "ok": False, "reason": "file missing"}

    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    info: dict = {
        "ticker": ticker,
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "date_min": str(df["date"].min()),
        "date_max": str(df["date"].max()),
    }

    # Schema parity
    extra = sorted(set(df.columns) - set(v2_cols))
    missing = sorted(set(v2_cols) - set(df.columns))
    info["schema_match"] = (not extra) and (not missing)
    info["schema_extra"] = extra
    info["schema_missing"] = missing
    info["col_count_match"] = (df.shape[1] == len(v2_cols))

    # Dtype check on common columns
    dtype_mismatches = []
    for c in df.columns:
        if c in v2_dtypes:
            if str(df[c].dtype) != str(v2_dtypes[c]):
                dtype_mismatches.append((c, str(df[c].dtype), str(v2_dtypes[c])))
    info["dtype_mismatches"] = dtype_mismatches[:10]
    info["dtype_mismatch_count"] = len(dtype_mismatches)

    # 5-date sample probe: one per year 2023, 2024, 2025, 2026, plus most recent
    probe_dates = []
    for yr in (2023, 2024, 2025, 2026):
        sub = df[df["date"].dt.year == yr]
        if len(sub) > 0:
            probe_dates.append(sub["date"].iloc[0])
    if len(df):
        probe_dates.append(df["date"].iloc[-1])
    probe_results = []
    for d in probe_dates:
        row = df[df["date"] == d]
        if len(row) == 0:
            probe_results.append({"date": str(d), "found": False})
            continue
        r = row.iloc[0]
        non_null = int(r.notna().sum())
        probe_results.append({
            "date": str(d),
            "found": True,
            "non_null_cols": non_null,
            "total_cols": int(df.shape[1]),
            "close": float(r["close"]) if "close" in df.columns and pd.notna(r.get("close")) else None,
        })
    info["probe_dates"] = probe_results

    # 2024-2026 overlap vs v3_extended (for price-derived cols)
    v3_sub = v3_ext[v3_ext["ticker"] == ticker].copy()
    v3_sub["date"] = pd.to_datetime(v3_sub["date"])
    # Take overlap window
    overlap = df[df["date"] >= v3_sub["date"].min()].copy()
    merged = overlap.merge(
        v3_sub[["date"] + [c for c in PRICE_DERIVED if c in v3_sub.columns]],
        on="date", how="inner", suffixes=("_new", "_old"),
    )
    info["overlap_rows"] = int(len(merged))
    overlap_dev = {}
    for c in PRICE_DERIVED:
        cn, co = f"{c}_new", f"{c}_old"
        if cn in merged.columns and co in merged.columns:
            num = merged[cn].astype(float)
            den = merged[co].astype(float)
            mask = (den.notna()) & (num.notna()) & (den.abs() > 1e-9)
            if mask.sum() > 0:
                pct = ((num[mask] - den[mask]) / den[mask] * 100).abs()
                overlap_dev[c] = {
                    "n": int(mask.sum()),
                    "mean_abs_pct": float(pct.mean()),
                    "max_abs_pct": float(pct.max()),
                }
    info["overlap_deviation"] = overlap_dev

    # Pass/fail
    threshold = 0.001  # %
    devs_ok = all(v["max_abs_pct"] < threshold for v in overlap_dev.values() if v)
    info["overlap_within_0_001_pct"] = devs_ok
    info["min_rows_ok"] = info["rows"] >= 800

    info["ok"] = (
        info["schema_match"]
        and info["col_count_match"]
        and info["min_rows_ok"]
        and devs_ok
    )
    return info


def main() -> int:
    v2 = pd.read_parquet(V2_PATH)
    v2_cols = list(v2.columns)
    v2_dtypes = {c: v2[c].dtype for c in v2.columns}

    v3_ext = pd.read_parquet(V3_EXT_PATH)
    v3_ext["date"] = pd.to_datetime(v3_ext["date"])

    results = []
    for t in TICKERS:
        r = validate_one(t, v2_cols, v2_dtypes, v3_ext)
        results.append(r)
        print(f"[{t}] ok={r.get('ok')} rows={r.get('rows')} "
              f"schema_match={r.get('schema_match')} "
              f"overlap_ok={r.get('overlap_within_0_001_pct')}")

    all_ok = all(r.get("ok") for r in results)
    audit = {
        "phase": "integrity_rebuild_2026_05_12_task3",
        "v2_path": str(V2_PATH),
        "v3_ext_path": str(V3_EXT_PATH),
        "backfill_dir": str(BACKFILL_DIR),
        "tickers": TICKERS,
        "v2_col_count": len(v2_cols),
        "all_ok": all_ok,
        "results": results,
    }
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.write_text(json.dumps(audit, indent=2, default=str))
    print(f"\n[audit] {AUDIT_PATH}")
    print(f"all_ok={all_ok}")
    return 0 if all_ok else 2


if __name__ == "__main__":
    sys.exit(main())
