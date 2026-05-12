"""Experiment 4 — Triple-barrier recalibration grid (AFML Ch 3).

Sweep pt ∈ {1.0, 1.25, 1.5, 2.0, 2.5} × sl ∈ {0.75, 1.0, 1.25} on
holding-period EWMA (locked span=100, vertical=20). Run on momentum +
reversion only (best two from Exp1; trend dropped per low signed-IC and
small sample). All cells use add_direction_as_feature=True (Exp1 setup).

Trial accounting: 5×3×2 = 30 cells appended.

Note: this is *calibration of the locked triple-barrier specification*,
not a methodology amendment. Per master plan §6.6, calibration grids
within a locked methodology family are permitted as long as DSR accounts
for the multiple-testing penalty (which we do via cumulative n_trials).
"""
from __future__ import annotations

import json
import sys
import time
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from m_a4_lib import (  # noqa: E402
    OUT_ROOT,
    SIDES,
    TRIAL_MANIFEST,
    append_manifest,
    get_logger,
    run_side_experiment,
)
from optionsr_research.ml.metrics import get_cumulative_n_trials  # noqa: E402


PT_GRID = [1.0, 1.25, 1.5, 2.0, 2.5]
SL_GRID = [0.75, 1.0, 1.25]
SIDES_TO_RUN = ("momentum", "reversion")


def main() -> dict:
    exp_dir = OUT_ROOT / "exp4_triple_barrier"
    exp_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger("exp4", exp_dir / "run.log")
    t0 = time.time()
    log.info("=== M-A4 Experiment 4: triple-barrier pt×sl grid ===")

    n_trials_before = get_cumulative_n_trials(str(TRIAL_MANIFEST))
    log.info(f"cumulative_n_trials before = {n_trials_before}")
    n_cells_planned = len(PT_GRID) * len(SL_GRID) * len(SIDES_TO_RUN)  # 30
    n_trials_for_dsr = n_trials_before + n_cells_planned
    log.info(f"planned cells = {n_cells_planned}, n_trials_for_dsr = {n_trials_for_dsr}")

    rows = []
    per_cell: dict[str, dict] = {}

    for side_name in SIDES_TO_RUN:
        for pt, sl in product(PT_GRID, SL_GRID):
            cell_id = f"{side_name}_pt{pt}_sl{sl}"
            cell_dir = exp_dir / side_name / f"pt{pt}_sl{sl}"
            log.info(f"--- cell {cell_id} ---")
            try:
                m = run_side_experiment(
                    side_name=side_name,
                    side_module=SIDES[side_name],
                    out_dir=cell_dir,
                    log=log,
                    n_trials_for_dsr=n_trials_for_dsr,
                    pt=pt,
                    sl=sl,
                    add_direction_as_feature=True,
                    save_predictions=False,  # save space; predictions reproducible
                )
            except Exception as e:
                log.exception(f"[{cell_id}] failed: {e}")
                m = {"side": side_name, "pt": pt, "sl": sl, "error": str(e)}
            per_cell[cell_id] = m
            if "error" not in m:
                rows.append({
                    "side": side_name,
                    "pt": pt,
                    "sl": sl,
                    "n_rows": m.get("n_rows"),
                    "pos_frac": m.get("pos_frac"),
                    "auc_paths_mean": m.get("auc_paths_mean"),
                    "ic_signed_paths_mean": m.get("ic_signed_paths_mean"),
                    "ic_costed_paths_mean": m.get("ic_costed_paths_mean"),
                    "dsr_signed": m.get("dsr_signed"),
                    "post_cost_sharpe_meta_gated": m.get("post_cost_sharpe_meta_gated"),
                    "post_cost_sharpe_always_take": m.get("post_cost_sharpe_always_take"),
                    "verdict": m.get("verdict"),
                })

    # Append manifest cells (one row per successful cell)
    cum = n_trials_before
    for cell_id, m in per_cell.items():
        if "error" in m:
            continue
        cum = append_manifest(
            milestone="M-A4-exp4",
            run_id=f"run_exp4_triple_barrier_{cell_id}",
            n_trials=1,
            note=(
                f"M-A4 Exp4 triple-barrier recalibration: side={m['side']} "
                f"pt={m['pt']} sl={m['sl']} vert=20 ewma_span=100, "
                "Exp1 features + side_direction, locked LGBM cell"
            ),
        )
    log.info(f"cumulative_n_trials after = {cum}")

    summary = {
        "experiment": "exp4_triple_barrier_recalibration",
        "pt_grid": PT_GRID,
        "sl_grid": SL_GRID,
        "sides": list(SIDES_TO_RUN),
        "n_cells_planned": n_cells_planned,
        "n_cells_succeeded": len(rows),
        "n_trials_before": n_trials_before,
        "n_trials_after": cum,
        "n_trials_for_dsr": n_trials_for_dsr,
        "rows": rows,
        "any_ship": any(r.get("verdict") == "SHIP" for r in rows),
        "wall_time_s": float(time.time() - t0),
    }
    with open(exp_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # Print compact table
    if rows:
        log.info("=== Exp4 grid results ===")
        log.info(f"{'side':<10} {'pt':>5} {'sl':>5} {'n':>5} {'AUC':>7} {'IC_s':>8} {'DSR':>7} {'Sh_meta':>8} {'Sh_alw':>8} verdict")
        for r in sorted(rows, key=lambda x: (x['side'], x['pt'], x['sl'])):
            log.info(
                f"{r['side']:<10} {r['pt']:>5} {r['sl']:>5} "
                f"{r['n_rows']:>5} {r['auc_paths_mean']:>7.4f} {r['ic_signed_paths_mean']:>8.4f} "
                f"{r['dsr_signed']:>7.4f} {r['post_cost_sharpe_meta_gated']:>8.4f} "
                f"{r['post_cost_sharpe_always_take']:>8.4f} {r['verdict']}"
            )

    log.info(f"=== Experiment 4 done in {summary['wall_time_s']:.1f}s; any_ship={summary['any_ship']} ===")
    return summary


if __name__ == "__main__":
    main()
