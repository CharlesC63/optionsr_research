"""Assemble feature_matrix_v3_regime_expanded.parquet.

Steps:
1. Start from feature_matrix_v3_regime_clean.parquet (29 tickers, 379 cols).
2. Drop VIX and DIA rows -> 27 retained tickers.
3. Load per-symbol parquets from _phase_2_5_per_symbol_expanded/ (80 new
   tickers, 334 equity-only cols each), trim to 2023-01-03..2026-05-08.
4. For each new ticker row, fill missing columns (37 ORATS option cols +
   8 regime columns) with NaN to match the existing column ordering.
5. Concatenate; recompute regime columns over the full panel using the same
   regime module as the clean matrix (VIX/SPX from the retained matrix).
6. Sanity check: same regime cell on 2024-06-15 for old and new tickers.
7. Persist to feature_matrix_v3_regime_expanded.parquet.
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

CLEAN_PATH = REPO_ROOT / "feature_matrix_v3_regime_clean.parquet"
OUT_PATH = REPO_ROOT / "feature_matrix_v3_regime_expanded.parquet"
ADD_LIST = REPO_ROOT / "data" / "expanded_universe_2026_05_12.txt"
NEW_DIR = Path("/home/user/workspace/orats_adapter/_phase_2_5_per_symbol_expanded")

DROP = {"VIX", "DIA"}
WINDOW_START = pd.Timestamp("2023-01-03")
WINDOW_END = pd.Timestamp("2026-05-08")


def reconstruct_close_from_ema5(ema5: pd.Series) -> pd.Series:
    alpha = 2.0 / (5 + 1)
    return (ema5 - (1.0 - alpha) * ema5.shift(1)) / alpha


def main() -> int:
    print(f"[load] clean matrix: {CLEAN_PATH}")
    clean = pd.read_parquet(CLEAN_PATH)
    print(f"[load] shape={clean.shape} tickers={clean['ticker'].nunique()}")

    # Step 1+2: drop VIX, DIA from the retained matrix (keep their data
    # for regime reconstruction first — we need VIX close for the regime
    # module before dropping)
    vix_rows = clean[clean["ticker"] == "VIX"].sort_values("date").set_index("date")
    spx_rows = clean[clean["ticker"] == "SPX"].sort_values("date").set_index("date")
    vix_close = reconstruct_close_from_ema5(vix_rows["b3__ema_5"]).rename("vix_close")
    spx_close = reconstruct_close_from_ema5(spx_rows["b3__ema_5"]).rename("spx_close")
    vix_close = vix_close.sort_index()
    spx_close = spx_close.sort_index()

    retained = clean[~clean["ticker"].isin(DROP)].copy()
    print(
        f"[drop] removed {DROP}: {len(clean) - len(retained)} rows "
        f"({clean['ticker'].nunique()} -> {retained['ticker'].nunique()} tickers)"
    )

    # Step 3: load new tickers
    add_tickers = sorted([
        line.strip() for line in ADD_LIST.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ])
    print(f"[new] loading {len(add_tickers)} new per-symbol parquets")

    target_cols = clean.columns.tolist()  # canonical column order
    new_frames = []
    for t in add_tickers:
        path = NEW_DIR / f"{t}.parquet"
        df = pd.read_parquet(path)
        # Trim to window
        df = df[(df["date"] >= WINDOW_START) & (df["date"] <= WINDOW_END)].copy()
        df["ticker"] = t
        # Add NaN columns for any missing in target_cols
        missing = [c for c in target_cols if c not in df.columns]
        for c in missing:
            df[c] = np.nan
        # Reorder
        df = df[target_cols]
        new_frames.append(df)

    new_all = pd.concat(new_frames, ignore_index=True)
    print(f"[new] concatenated {len(new_all)} rows across {new_all['ticker'].nunique()} new tickers")

    # Step 4: union retained + new
    union = pd.concat([retained, new_all], ignore_index=True)
    print(f"[union] {len(union)} rows, {union['ticker'].nunique()} tickers, {len(union.columns)} cols")

    # Step 5: recompute regime over the full panel.
    # The regime is panel-wide (driven by VIX/SPX), so per-date cells are
    # the same for all tickers on a given date. We strip the existing regime
    # cols (which came from the clean-matrix enrichment) and re-broadcast.
    regime_cols = [
        "regime_vol_level", "regime_trajectory", "regime_trend",
        "regime_bucket_a_gate", "vix_pctile_252",
        "spx_rv_20d", "spx_rv_traj_10d", "spx_ema_trend_signal",
    ]
    union_stripped = union.drop(columns=[c for c in regime_cols if c in union.columns])
    regime = compute_regime_tuple(vix_close=vix_close, spx_close=spx_close)
    print(f"[regime] rows={len(regime)} cols={list(regime.columns)}")
    enriched = broadcast_to_panel(regime, union_stripped)
    print(f"[regime] enriched shape={enriched.shape}")

    # Coerce categorical regime cols to str (matches clean matrix dtype)
    for c in ("regime_vol_level", "regime_trajectory", "regime_trend"):
        if c in enriched.columns:
            enriched[c] = enriched[c].astype(str)

    # Sanity: regime cell on 2024-06-15
    sample_date = pd.Timestamp("2024-06-14")  # closest trading day to 2024-06-15 (a Saturday)
    aapl_row = enriched[(enriched["ticker"] == "AAPL") & (enriched["date"] == sample_date)].iloc[0]
    amd_row = enriched[(enriched["ticker"] == "AMD") & (enriched["date"] == sample_date)].iloc[0]
    for c in regime_cols:
        a, b = aapl_row[c], amd_row[c]
        match = (pd.isna(a) and pd.isna(b)) or a == b
        print(f"[regime-sanity] {c} on {sample_date.date()}: AAPL={a} AMD={b} match={match}")
        if not match:
            raise RuntimeError(f"Regime mismatch on {sample_date.date()} for col {c}: {a} vs {b}")

    # Reorder columns to match target_cols exactly
    enriched = enriched[target_cols]

    # Persist with metadata
    table = pa.Table.from_pandas(enriched, preserve_index=False)
    existing_meta = {}
    try:
        v3_schema = pq.read_schema(CLEAN_PATH)
        if v3_schema.metadata:
            existing_meta = {k.decode(): v.decode() for k, v in v3_schema.metadata.items()}
    except Exception as e:
        print(f"[warn] could not read schema metadata: {e}")
    new_meta = dict(existing_meta)
    new_meta.update({
        "phase": "universe_expansion_2026_05_12",
        "parent_phase": "regime_v0_clean_2026_05_12",
        "universe_expanded_from": "29",
        "universe_expanded_to": str(union["ticker"].nunique()),
        "tickers_dropped": "VIX,DIA",
        "tickers_added": ",".join(add_tickers),
        "add_list_source": "hand_curated_top_options_liquidity_fallback",
        "add_list_anchor_date": "2026-05-08",
    })
    table = table.replace_schema_metadata({k.encode(): v.encode() for k, v in new_meta.items()})

    print(f"[write] {OUT_PATH}")
    pq.write_table(table, OUT_PATH)

    back = pd.read_parquet(OUT_PATH)
    print(f"[verify] shape={back.shape} tickers={back['ticker'].nunique()}")
    print(f"[verify] rows per partition (old/new):")
    old_n = len(back[~back["ticker"].isin(add_tickers)])
    new_n = len(back[back["ticker"].isin(add_tickers)])
    print(f"  retained 27: {old_n} rows")
    print(f"  new 80: {new_n} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
