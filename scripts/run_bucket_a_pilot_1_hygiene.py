"""Bucket A Pilot 1 HYGIENE run on the LEAK-FREE matrix.

Mirrors `run_bucket_a_pilot_1_expanded.py` but points at the regenerated
`feature_matrix_v3_regime_expanded_leakfree.parquet` and writes outputs into
`bucket_a/pilot_1_hygiene/` for clean separation.

Expected (pre-leak removal): variant=B N=5 h=5 sharpe ~1.30, ~558 trades.
Hygiene Sharpe SHOULD collapse if Bucket A's signal was leak-driven.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from optionsr_research.buckets.bucket_a.pilot_1_baseline import (  # noqa: E402
    DEFAULT_PANEL_DIR,
    DEFAULT_PANEL_DIR_EXTRA,
    run_pilot_1,
)


LEAKFREE_MATRIX = "/home/user/workspace/optionsr_research/feature_matrix_v3_regime_expanded_leakfree.parquet"
OUT_DIR = "/home/user/workspace/optionsr_research/bucket_a/pilot_1_hygiene/"


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    log = logging.getLogger("bucket_a_pilot_1_hygiene")

    log.info("Starting Bucket A Pilot 1 HYGIENE (leak-free matrix)")
    log.info("Matrix: feature_matrix_v3_regime_expanded_leakfree.parquet")
    log.info("Variants: A, B (N=5 only), C, D | Horizons: 5, 10, 20")
    log.info("Cohort partition: enabled")

    summary = run_pilot_1(
        matrix_path=LEAKFREE_MATRIX,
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

    # Highlight B/N=5/h=5 specifically (pre-fix sharpe ~1.30)
    bh5 = res[(res["variant"] == "B") & (res["horizon"] == 5)]
    if len(bh5) > 0:
        for _, row in bh5.iterrows():
            log.info(
                "B-h=5 cell: trades=%s sharpe=%.3f win_rate=%.3f path_ic=%.5f",
                row.get("trade_count"),
                float(row.get("sharpe", float("nan"))),
                float(row.get("win_rate", float("nan")))
                if row.get("win_rate") == row.get("win_rate")
                else float("nan"),
                float(row.get("path_ic", float("nan")))
                if row.get("path_ic") == row.get("path_ic")
                else float("nan"),
            )

    winner = summary.get("winner") or {}
    if winner:
        log.info(
            "Winner cell: variant=%s N=%s h=%s sharpe=%.3f trades=%s",
            winner.get("variant"),
            winner.get("n_maturity"),
            winner.get("horizon"),
            winner.get("sharpe", float("nan")),
            winner.get("trade_count"),
        )


if __name__ == "__main__":
    main()
