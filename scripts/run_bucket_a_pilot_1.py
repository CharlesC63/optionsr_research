"""Run Bucket A Pilot 1 baseline IC measurement.

Executes the locked Bucket A setup across the four entry-trigger variants and
three forward-return horizons on the regime-enriched feature matrix.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Ensure src/ is importable when running directly from the repo root
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from optionsr_research.buckets.bucket_a.pilot_1_baseline import run_pilot_1


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    log = logging.getLogger("bucket_a_pilot_1")

    log.info("Starting Bucket A Pilot 1 baseline run")
    log.info("Matrix: feature_matrix_v3_regime_clean.parquet")
    log.info("Variants: A, B (N in 3,5,8), C, D | Horizons: 5, 10, 20")

    summary = run_pilot_1()

    res = summary["results_df"]
    log.info("Completed %d variant-N-horizon cells", len(res))
    log.info("Results written to %s/results.parquet", summary["out_dir"])

    winner = summary.get("winner") or {}
    if winner:
        log.info(
            "Winner by Sharpe: variant=%s N=%s h=%s sharpe=%.3f trades=%s win_rate=%.3f path_ic=%.4f",
            winner.get("variant"),
            winner.get("n_maturity"),
            winner.get("horizon"),
            winner.get("sharpe", float("nan")),
            winner.get("trade_count"),
            winner.get("win_rate", float("nan")),
            winner.get("path_ic", float("nan")),
        )
    else:
        log.info("No valid winner cell (all NaN Sharpe).")


if __name__ == "__main__":
    main()
