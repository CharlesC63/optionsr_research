"""Experiment 1 — Proper AFML 3.6/3.7 meta-labeling with side direction as a feature.

Per task spec: "The side model output becomes a feature, not the label."

The existing M-A4 baseline (m_a4_out/) already implements the AFML 3.6 binary
meta-label (was_trade_profitable). This experiment ADDS the side's direction (the
trigger sign, ±1) as an explicit meta-feature. Driver columns of the side
indicator family remain excluded (anti-leakage). 33-feature universe (16 base + 17
indicators), per-side excludes applied, plus `side_direction`.

Path-IC primary target switched to SIGNED return = direction × fwd_logret_5d (the
trade-frame realized 5-bar PnL). The unsigned IC is also reported for backward
comparability with M_A4_results.md.

Cumulative trial manifest: appends 3 new entries (one per side).
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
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
    ship_verdict,
)
from optionsr_research.ml.metrics import get_cumulative_n_trials  # noqa: E402


def main() -> dict:
    exp_dir = OUT_ROOT / "exp1_meta_label"
    exp_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger("exp1", exp_dir / "run.log")
    t0 = time.time()
    log.info("=== M-A4 Experiment 1: meta-label + side-direction-as-feature ===")

    n_trials_before = get_cumulative_n_trials(str(TRIAL_MANIFEST))
    log.info(f"cumulative_n_trials before = {n_trials_before}")
    n_trials_for_dsr = n_trials_before + 3  # this experiment adds 3 cells (one per side)

    summary = {"experiment": "exp1_meta_label", "started_at": datetime.now(timezone.utc).isoformat()}
    per_side = {}
    for side_name, side_module in SIDES.items():
        side_dir = exp_dir / side_name
        m = run_side_experiment(
            side_name=side_name,
            side_module=side_module,
            out_dir=side_dir,
            log=log,
            n_trials_for_dsr=n_trials_for_dsr,
            add_direction_as_feature=True,
        )
        per_side[side_name] = m

    # Append manifest after all sides complete (one row per side cell that produced metrics).
    cum = n_trials_before
    for side_name in SIDES:
        if "error" in per_side[side_name]:
            log.info(f"skipping manifest for {side_name} (error)")
            continue
        cum = append_manifest(
            milestone="M-A4-exp1",
            run_id=f"run_exp1_meta_label_{side_name}",
            n_trials=1,
            note=(
                f"M-A4 Exp1 meta-label + side_direction-as-feature, side={side_name}, "
                "locked cell, locked CPCV, signed-IC primary"
            ),
        )
    log.info(f"cumulative_n_trials after = {cum}")

    summary["n_trials_before"] = n_trials_before
    summary["n_trials_after"] = cum
    summary["n_trials_for_dsr"] = n_trials_for_dsr
    summary["per_side"] = per_side
    summary["wall_time_s"] = float(time.time() - t0)
    summary["any_ship"] = any(per_side[s].get("verdict") == "SHIP" for s in per_side)
    with open(exp_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    log.info(f"=== Experiment 1 done in {summary['wall_time_s']:.1f}s; any_ship={summary['any_ship']} ===")
    return summary


if __name__ == "__main__":
    main()
