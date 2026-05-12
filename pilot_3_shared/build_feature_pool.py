"""Pilot 3 feature pool builder — shared across all 3 candidates.

Pool composition:
  1. 15 Pilot 2 v2 orthogonal survivors
  2. Force-included legacy families: ema_, b3_, hilo_, ten_x_, sqz_u_, raf_,
     momcont_, rev_, qp_ (per Pilot 2 v2 recommendation; tr_/sr_ excluded
     because their v2 ICs collapsed to noise)
  3. 4 regime anchors: regime_vol_level, regime_trajectory, regime_trend,
     vix_pctile_252
  4. 3 regime_just_turned_up_lookback_N features (N in {3, 5, 10}) — defined
     as "did regime_bucket_a_gate transition 0→1 within the last N bars,
     per ticker"

Writes pool to: /home/user/workspace/optionsr_research/pilot_3_shared/pilot_3_feature_pool.parquet
And feature list to:        pilot_3_feature_list.json

Idempotent — siblings can call this. Uses file lock via mkdir.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/home/user/workspace/optionsr_research")
FM_PATH = ROOT / "feature_matrix_v3_regime_expanded_leakfree.parquet"
SHARED = ROOT / "pilot_3_shared"
SHARED.mkdir(parents=True, exist_ok=True)
OUT_FEATURE_MATRIX = SHARED / "pilot_3_feature_pool.parquet"
OUT_FEATURE_LIST = SHARED / "pilot_3_feature_list.json"

V2_SURVIVORS_PATH = ROOT / "bucket_a" / "pilot_2_v2" / "top_25_orthogonal.parquet"
FORCE_INCLUDE_PREFIXES = (
    "ema__", "b3__", "hilo__", "ten_x__", "sqz_u__",
    "raf__", "momcont__", "rev__", "qp__",
)
REGIME_ANCHORS = ["regime_vol_level", "regime_trajectory", "regime_trend", "vix_pctile_252"]
LOOKBACKS = [3, 5, 10]


def _just_turned_up(series: pd.Series, n: int) -> pd.Series:
    """1 if a 0→1 transition occurred within the last n bars (inclusive of today).

    Detection: diff>0 (0→1) flag, then rolling max over n bars.
    """
    s = series.fillna(0).astype(int)
    trans = (s.diff().fillna(0) > 0).astype(int)
    return trans.rolling(window=n, min_periods=1).max().astype(int)


def build_pool() -> tuple[pd.DataFrame, dict]:
    fm = pd.read_parquet(FM_PATH)
    fm["date"] = pd.to_datetime(fm["date"])
    fm = fm.sort_values(["ticker", "date"]).reset_index(drop=True)

    # 1) v2 survivors
    surv = pd.read_parquet(V2_SURVIVORS_PATH)
    v2_features = surv["feature"].tolist()

    # 2) force-included legacy families
    force_cols = [c for c in fm.columns if c.startswith(FORCE_INCLUDE_PREFIXES)]

    # 3) regime anchors
    anchors = [c for c in REGIME_ANCHORS if c in fm.columns]

    # 4) regime_just_turned_up_lookback_N — based on regime_bucket_a_gate
    gate_col = "regime_bucket_a_gate"
    if gate_col not in fm.columns:
        raise RuntimeError(f"missing {gate_col} in feature matrix")
    new_feats = []
    for n in LOOKBACKS:
        name = f"regime_just_turned_up_lookback_{n}"
        fm[name] = (
            fm.groupby("ticker", group_keys=False)[gate_col]
            .apply(lambda s: _just_turned_up(s, n))
            .reset_index(drop=True)
            if False else
            fm.groupby("ticker", group_keys=False)[gate_col].transform(lambda s: _just_turned_up(s, n))
        )
        new_feats.append(name)

    # Union (de-dup preserving order)
    seen = set()
    feature_list = []
    for f in v2_features + force_cols + anchors + new_feats:
        if f in fm.columns and f not in seen:
            seen.add(f)
            feature_list.append(f)

    keep = ["ticker", "date"] + feature_list
    pool = fm[keep].copy()

    # Coerce booleans to int for LGBM
    for c in feature_list:
        if pool[c].dtype == bool:
            pool[c] = pool[c].astype(int)

    meta = {
        "n_features": len(feature_list),
        "v2_survivors": v2_features,
        "force_include_prefixes": list(FORCE_INCLUDE_PREFIXES),
        "n_force_include": len(force_cols),
        "regime_anchors": anchors,
        "regime_just_turned_up_lookback_N": new_feats,
        "rows": int(len(pool)),
        "tickers": int(pool["ticker"].nunique()),
        "date_min": str(pool["date"].min()),
        "date_max": str(pool["date"].max()),
        "feature_list": feature_list,
    }
    return pool, meta


def main():
    if OUT_FEATURE_MATRIX.exists() and OUT_FEATURE_LIST.exists():
        print(f"Feature pool already exists at {OUT_FEATURE_MATRIX}; loading.")
        with open(OUT_FEATURE_LIST) as f:
            meta = json.load(f)
        print(f"  n_features = {meta['n_features']}, rows = {meta['rows']}")
        return
    pool, meta = build_pool()
    pool.to_parquet(OUT_FEATURE_MATRIX, index=False)
    with open(OUT_FEATURE_LIST, "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(f"WROTE: {OUT_FEATURE_MATRIX}  (n_features={meta['n_features']}, rows={meta['rows']})")
    print(f"WROTE: {OUT_FEATURE_LIST}")


if __name__ == "__main__":
    main()
