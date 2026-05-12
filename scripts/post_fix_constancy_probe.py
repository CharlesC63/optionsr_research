"""Post-fix constancy probe.

Replicates the Pilot 2.5 constancy diagnostic against the leak-free matrix:
for each of the 25 audited features, compute the average number of distinct
values per (ticker, calendar month) and per (ticker, calendar week). Pre-fix
values that were ~1.0 (single value per month = pure monthly broadcast leak)
should now be > 1.5 because the broadcast is a backward-lagged step function
whose monthly transitions normally bisect at least one calendar month per
quarter.

Outputs
-------
  bucket_a/leak_audit/post_fix_constancy_probe.parquet
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/user/workspace/optionsr_research")
MATRIX_LEAKFREE = REPO_ROOT / "feature_matrix_v3_regime_expanded_leakfree.parquet"
MATRIX_ORIG = REPO_ROOT / "feature_matrix_v3_regime_expanded.parquet"
PILOT_25_AUDIT = REPO_ROOT / "bucket_a/pilot_2_5/audit_results.parquet"
OUT = REPO_ROOT / "bucket_a/leak_audit/post_fix_constancy_probe.parquet"


def _avg_distinct(df: pd.DataFrame, feature: str, period: str) -> float:
    """Avg number of distinct (non-NaN) feature values per (ticker, period)."""
    key = df["date"].dt.to_period(period)
    s = df[feature]
    grp = pd.DataFrame({"ticker": df["ticker"], "k": key, "v": s}).dropna(subset=["v"])
    if grp.empty:
        return np.nan
    return grp.groupby(["ticker", "k"])["v"].nunique().mean()


def main() -> None:
    print("=== Post-fix constancy probe ===", flush=True)
    audit = pd.read_parquet(PILOT_25_AUDIT)
    features = audit["feature"].tolist()
    print(f"Loaded {len(features)} audited features", flush=True)

    print(f"Reading leak-free matrix...", flush=True)
    m_lf = pd.read_parquet(
        MATRIX_LEAKFREE, columns=["ticker", "date"] + features
    )
    m_lf["date"] = pd.to_datetime(m_lf["date"])
    print(f"  shape: {m_lf.shape}", flush=True)

    print(f"Reading original matrix...", flush=True)
    m_or = pd.read_parquet(
        MATRIX_ORIG, columns=["ticker", "date"] + features
    )
    m_or["date"] = pd.to_datetime(m_or["date"])

    rows = []
    for f in features:
        pre_mo = audit.loc[audit["feature"] == f, "avg_unique_per_month"].iloc[0]
        pre_wk = audit.loc[audit["feature"] == f, "avg_unique_per_week"].iloc[0]
        post_mo = _avg_distinct(m_lf, f, "M")
        post_wk = _avg_distinct(m_lf, f, "W")
        pre_mo_reproduce = _avg_distinct(m_or, f, "M")
        rows.append(
            {
                "feature": f,
                "pre_fix_avg_unique_per_month_audit": float(pre_mo),
                "pre_fix_avg_unique_per_month_reproduced": float(pre_mo_reproduce),
                "post_fix_avg_unique_per_month": float(post_mo) if not np.isnan(post_mo) else None,
                "pre_fix_avg_unique_per_week_audit": float(pre_wk),
                "post_fix_avg_unique_per_week": float(post_wk) if not np.isnan(post_wk) else None,
                "pre_fix_constancy_fail": bool(audit.loc[audit["feature"] == f, "constancy_fail"].iloc[0]),
                "post_fix_constancy_fail": bool(post_mo <= 1.05 if not np.isnan(post_mo) else False),
                "improvement_factor_month": float(post_mo / pre_mo) if pre_mo and pre_mo > 0 else None,
            }
        )

    out = pd.DataFrame(rows)
    out.to_parquet(OUT, index=False)
    print(f"Saved to {OUT}", flush=True)

    # Console summary
    print("\nPer-feature month-grain constancy (pre vs post):", flush=True)
    print(
        out[
            [
                "feature",
                "pre_fix_avg_unique_per_month_audit",
                "post_fix_avg_unique_per_month",
                "pre_fix_constancy_fail",
                "post_fix_constancy_fail",
            ]
        ].to_string(index=False),
        flush=True,
    )

    pre_fails = int(out["pre_fix_constancy_fail"].sum())
    post_fails = int(out["post_fix_constancy_fail"].sum())
    print(f"\nConstancy failures: pre-fix={pre_fails}/25, post-fix={post_fails}/25", flush=True)


if __name__ == "__main__":
    main()
