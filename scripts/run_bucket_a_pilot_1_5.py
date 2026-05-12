"""Run Bucket A Pilot 1.5 — gamma-wall Tier 0 univariate IC scoring."""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from optionsr_research.buckets.bucket_a.pilot_1_5_gamma_walls import (
    DEFAULT_MATRIX,
    DEFAULT_OUT_DIR,
    HORIZON,
    run_pilot_1_5,
)


def main() -> int:
    out = run_pilot_1_5(matrix_path=DEFAULT_MATRIX, horizon=HORIZON, out_dir=DEFAULT_OUT_DIR)
    res = out["results"]
    diag = out["diagnostics"]
    print("=== Pilot 1.5 diagnostics ===")
    for k, v in diag.items():
        print(f"  {k}: {v}")
    print()
    print("=== Per-feature IC (Sample A: regime-gate-on panel) ===")
    cols = [
        "feature", "sample_a_ic", "sample_a_ci_low", "sample_a_ci_high",
        "sample_a_n", "ic_lift_over_baseline", "verdict",
    ]
    with pd.option_context("display.max_columns", None, "display.width", 200, "display.precision", 5):
        print(res[cols].to_string(index=False))
    print()
    print("=== Per-feature IC (Sample B: D-h=5 trade sample) ===")
    cols_b = ["feature", "sample_b_ic", "sample_b_ci_low", "sample_b_ci_high", "sample_b_n"]
    with pd.option_context("display.max_columns", None, "display.width", 200, "display.precision", 5):
        print(res[cols_b].to_string(index=False))
    print()
    print("=== Orthogonality matrix (Sample A Spearman) ===")
    with pd.option_context("display.max_columns", None, "display.width", 200, "display.precision", 3):
        print(out["orthogonality"].to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
