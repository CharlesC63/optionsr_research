"""Run Bucket A Pilot 1 baseline IC measurement on the expanded 106-ticker universe.

Drops the collapsed N-maturity axis (N=5 only) and partitions the winning-cell
metrics by cohort (ORATS-27 vs equity-only-79).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Ensure src/ is importable when running directly from the repo root
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from optionsr_research.buckets.bucket_a.pilot_1_baseline import (  # noqa: E402
    DEFAULT_PANEL_DIR,
    DEFAULT_PANEL_DIR_EXTRA,
    run_pilot_1,
)


EXPANDED_MATRIX = "/home/user/workspace/optionsr_research/feature_matrix_v3_regime_expanded.parquet"
OUT_DIR = "/home/user/workspace/optionsr_research/bucket_a/pilot_1_expanded/"


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    log = logging.getLogger("bucket_a_pilot_1_expanded")

    log.info("Starting Bucket A Pilot 1 rerun (expanded universe)")
    log.info("Matrix: feature_matrix_v3_regime_expanded.parquet")
    log.info("Variants: A, B (N=5 only), C, D | Horizons: 5, 10, 20")
    log.info("Cohort partition: enabled")

    summary = run_pilot_1(
        matrix_path=EXPANDED_MATRIX,
        panel_dir=DEFAULT_PANEL_DIR,
        panel_dir_extra=DEFAULT_PANEL_DIR_EXTRA,
        horizons=[5, 10, 20],
        variants=["A", "B", "C", "D"],
        n_maturity_bars=[5],
        out_dir=OUT_DIR,
        cohort_partition=True,
    )

    res = summary["results_df"]
    log.info("Completed %d variant-horizon cells", len(res))
    log.info("Results written to %s/results.parquet", summary["out_dir"])

    winner = summary.get("winner") or {}
    if winner:
        log.info(
            "Winner by Sharpe (min 10 trades): variant=%s N=%s h=%s sharpe=%.3f "
            "trades=%s win_rate=%.3f path_ic=%.5f",
            winner.get("variant"),
            winner.get("n_maturity"),
            winner.get("horizon"),
            winner.get("sharpe", float("nan")),
            winner.get("trade_count"),
            winner.get("win_rate", float("nan")),
            winner.get("path_ic", float("nan")),
        )
    else:
        log.info("No valid winner cell.")

    cohort = summary.get("cohort_breakdown")
    if cohort is not None and len(cohort) > 0:
        log.info("Cohort breakdown (winning cell):")
        for _, row in cohort.iterrows():
            log.info(
                "  %s: trades=%d win_rate=%.3f path_ic=%.5f sharpe=%.3f",
                row["cohort"], int(row["trade_count"]),
                float(row["win_rate"]) if row["win_rate"] == row["win_rate"] else float("nan"),
                float(row["path_ic"]) if row["path_ic"] == row["path_ic"] else float("nan"),
                float(row["sharpe"]) if row["sharpe"] == row["sharpe"] else float("nan"),
            )


if __name__ == "__main__":
    main()
