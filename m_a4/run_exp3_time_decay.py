"""Experiment 3 — Time decay on the best (side, meta) pair (AFML Ch 4).

`linear_decay_constant = 0.75` per task spec. Sample weights become:
    weight = uniqueness × |return_attribution| × linear_time_decay(0.75)

`linear_time_decay(0.75)` is AFML eq. 4.12: linearly increasing from 0.75
(oldest sample) to 1.0 (newest sample), per ticker. This is calibration
of the locked sample-weight formula, not a methodology amendment.

Per Exp1+2 best (side, meta) pair: momentum + Exp1 full 30-feature set
(side_direction included, per-side excludes applied). We also re-run
reversion under time decay because reversion has the only positive
post-cost Sharpe ("always-take" +0.614).

Trial accounting: 2 cells appended (momentum, reversion).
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
)
from optionsr_research.ml.metrics import get_cumulative_n_trials  # noqa: E402


def main() -> dict:
    exp_dir = OUT_ROOT / "exp3_time_decay"
    exp_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger("exp3", exp_dir / "run.log")
    t0 = time.time()
    log.info("=== M-A4 Experiment 3: time decay (c=0.75) on best (side, meta) ===")

    n_trials_before = get_cumulative_n_trials(str(TRIAL_MANIFEST))
    log.info(f"cumulative_n_trials before = {n_trials_before}")
    n_trials_for_dsr = n_trials_before + 2  # add 2 cells

    summary = {"experiment": "exp3_time_decay", "decay_c": 0.75}
    per_side = {}
    for side_name in ("momentum", "reversion"):  # best two from Exp1
        side_dir = exp_dir / side_name
        m = run_side_experiment(
            side_name=side_name,
            side_module=SIDES[side_name],
            out_dir=side_dir,
            log=log,
            n_trials_for_dsr=n_trials_for_dsr,
            add_direction_as_feature=True,
            time_decay_c=0.75,
        )
        per_side[side_name] = m

    cum = n_trials_before
    for side_name in ("momentum", "reversion"):
        if "error" in per_side[side_name]:
            continue
        cum = append_manifest(
            milestone="M-A4-exp3",
            run_id=f"run_exp3_time_decay_{side_name}",
            n_trials=1,
            note=(
                f"M-A4 Exp3 time-decay (linear_decay_constant=0.75), side={side_name}, "
                "Exp1 30-feature set + side_direction, locked cell"
            ),
        )
    log.info(f"cumulative_n_trials after = {cum}")

    summary["n_trials_before"] = n_trials_before
    summary["n_trials_after"] = cum
    summary["n_trials_for_dsr"] = n_trials_for_dsr
    summary["per_side"] = per_side
    summary["wall_time_s"] = float(time.time() - t0)
    summary["any_ship"] = any(m.get("verdict") == "SHIP" for m in per_side.values())
    with open(exp_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    log.info(f"=== Experiment 3 done in {summary['wall_time_s']:.1f}s; any_ship={summary['any_ship']} ===")
    return summary


if __name__ == "__main__":
    main()
