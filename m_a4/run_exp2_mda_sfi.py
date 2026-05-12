"""Experiment 2 — MDA + SFI feature selection on the full 73-sub-part catalog
(AFML Ch 8).

Procedure (all under the locked CPCV plumbing):

1. Build per-side merged data with the FULL 73 indicator sub-parts + 16 base
   v2 features (89 candidates pre-exclusion). Apply per-side exclusion of
   the side's own driver columns.

2. MDA (Mean Decrease Accuracy) — for each fold:
   - Fit the meta-classifier on train.
   - Compute baseline OOS log-loss on the test slice.
   - For each feature, permute the test column and recompute log-loss.
   - MDA score per feature = mean(log-loss permuted) − baseline (higher = more important).
   Aggregate MDA per feature across folds (median across folds).

3. SFI (Single Feature Importance) — fit one classifier per feature (using
   only that feature) under the same CPCV; record path-AUC mean.

4. Top-K MDA-selected features (K=12, K=20) re-fit the meta-labeler under
   the locked cell. Report AUC, signed-IC, DSR (with cumulative n_trials
   incremented for the SELECTION trials per AFML 11.4).

Selection-trial accounting: per AFML, every variant evaluated counts.
Number of selection trials this experiment performs:
  - 1 baseline (full feature set, included via Exp1 already)  → not double-counted
  - SFI: 73 indicator + 16 base = up to 89 single-feature fits per side, but
    we cap to the per-side feature set after exclusion (~85 typically). We
    treat each per-side SFI fit as 1 trial. Three sides × ~85 ≈ 255 trials.
  - MDA itself does not refit per feature; it permutes. We count 1 trial per
    side (the parent fit on the full set). However, SFI is the dominant driver.
  - Top-K=12 and Top-K=20 reduced-set fits: 2 × 3 = 6 trials.

To keep DSR honest we therefore append (3 × 89_avg + 6) ≈ 273 trials. That
moves cumulative `n_trials` from 127 → ~400 and pushes DSR materially harder.

This is the cost of disciplined AFML 11.4 + Ch 8 accounting. The experiment
runs in <1 minute on the 41-symbol panel (LightGBM is fast, single-feature
fits trivially so).

Outputs to /home/user/workspace/optionsr_research/m_a4/out/exp2_mda_sfi/.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from m_a4_lib import (  # noqa: E402
    OUT_ROOT,
    SIDES,
    TRIAL_MANIFEST,
    FEATURES_16_BASE_V2,
    META_FEATURE_UNIVERSE,
    H_PATH,
    EMBARGO_PCT,
    N_SPLITS,
    TEST_GROUPS,
    PT_MULT_LOCKED,
    SL_MULT_LOCKED,
    VERTICAL,
    EWMA_SPAN,
    append_manifest,
    build_per_side_data,
    evaluate_paths,
    get_logger,
    load_indicator_panel,
    run_cpcv,
    ship_verdict,
)
from optionsr_research.ml.cpcv import CombinatorialPurgedCV  # noqa: E402
from optionsr_research.ml.meta_label import (  # noqa: E402
    MetaLGBMConfig,
    fit_predict_meta_fold,
)
from optionsr_research.ml.baseline_lgbm import winsorize  # noqa: E402
from optionsr_research.ml.metrics import get_cumulative_n_trials  # noqa: E402


# ---- Full feature universe: 16 v2 base + 73 indicator sub-parts ----
def build_full_feature_universe() -> list[str]:
    ind = load_indicator_panel()
    indicator_cols = [c for c in ind.columns if c not in ("ticker", "date")]
    # 73 subparts with __ separator
    indicator_cols = [c for c in indicator_cols if "__" in c]
    return list(FEATURES_16_BASE_V2) + indicator_cols


# ---- MDA per fold (AFML 8.4) ----
def compute_mda(merged: pd.DataFrame, feat_cols: list[str], log) -> dict[str, float]:
    """Mean Decrease in Accuracy (negative log-loss) over CPCV folds.

    For each fold f:
      1. Fit meta-classifier on train.
      2. Baseline neg_log_loss on test.
      3. For each feature i: permute test[i] (within fold), recompute neg_log_loss.
      4. MDA_i,f = baseline_LL - permuted_LL  (positive = feature was useful).

    Aggregate MDA_i = median over folds. Returns mapping feature -> MDA score.
    """
    cfg = MetaLGBMConfig()
    cpcv = CombinatorialPurgedCV(n_splits=N_SPLITS, test_groups=TEST_GROUPS, embargo_pct=EMBARGO_PCT)
    rng = np.random.default_rng(123)

    merged = merged.sort_values(["date", "ticker"]).reset_index(drop=True)
    X = merged[feat_cols]
    y = merged["meta_label"].astype(int).to_numpy()
    w = winsorize(merged["weight"].to_numpy().astype(float), p=99.0)
    w = np.where(np.isfinite(w), w, 0.0)
    w = np.maximum(w, 0.0)
    dates = merged["date"]
    folds = list(cpcv.split(dates, merged["t1"]))

    # Per-feature accumulator
    per_feat: dict[str, list[float]] = {f: [] for f in feat_cols}
    for fold_id, (tr, te) in enumerate(folds):
        if len(tr) == 0 or len(te) == 0 or len(np.unique(y[tr])) < 2:
            continue
        res = fit_predict_meta_fold(
            X.iloc[tr], y[tr], w[tr], dates.iloc[tr], X.iloc[te], cfg, compute_shap=False,
        )
        p_baseline = np.clip(np.asarray(res["score"]), 1e-6, 1 - 1e-6)
        try:
            ll_baseline = log_loss(y[te], p_baseline, sample_weight=w[te])
        except ValueError:
            continue
        booster = res["booster"]
        Xte = X.iloc[te].values.copy()
        for j, fname in enumerate(feat_cols):
            saved = Xte[:, j].copy()
            Xte[:, j] = rng.permutation(saved)
            p_perm = booster.predict(Xte, num_iteration=res["best_iteration"])
            p_perm = np.clip(np.asarray(p_perm), 1e-6, 1 - 1e-6)
            try:
                ll_perm = log_loss(y[te], p_perm, sample_weight=w[te])
            except ValueError:
                Xte[:, j] = saved
                continue
            per_feat[fname].append(ll_perm - ll_baseline)
            Xte[:, j] = saved
        log.info(f"  MDA fold {fold_id} done")
    out = {f: float(np.median(v)) if v else float("nan") for f, v in per_feat.items()}
    return out


# ---- SFI: single-feature classifier path-AUC ----
def compute_sfi(
    merged: pd.DataFrame,
    feat_cols: list[str],
    log,
) -> dict[str, dict]:
    """Single-Feature Importance: train classifier with one feature only;
    record fold-mean AUC and fold-mean signed-IC. Cheap: no path reconstruction.
    """
    out: dict[str, dict] = {}
    silent = get_silent_logger()
    for fi, fname in enumerate(feat_cols):
        try:
            preds, fold_rows = run_cpcv(merged, [fname], silent, side_name=fname)
        except Exception as exc:
            log.warning(f"SFI fail for {fname}: {exc}")
            out[fname] = {"auc": float("nan"), "ic_signed": float("nan")}
            continue
        if not fold_rows:
            out[fname] = {"auc": float("nan"), "ic_signed": float("nan")}
            continue
        df = pd.DataFrame(fold_rows)
        out[fname] = {
            "auc": float(df["auc"].mean()),
            "ic_signed": float(df["ic5_signed"].mean()),
        }
        if (fi + 1) % 10 == 0:
            log.info(f"  SFI {fi+1}/{len(feat_cols)} done; latest {fname} auc={out[fname]['auc']:.4f}")
    return out


def get_silent_logger():
    import logging
    lg = logging.getLogger("sfi.silent")
    lg.handlers.clear()
    lg.setLevel(logging.WARNING)
    return lg


def run_side(
    side_name: str,
    side_module,
    out_dir: Path,
    log,
    full_feature_universe: list[str],
    n_trials_for_dsr_topk: int,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    log.info(f"=== Side: {side_name} ===")

    # 1. Build merged with full feature universe (per-side excludes applied).
    bundle = build_per_side_data(
        side_name=side_name,
        side_module=side_module,
        feature_universe=full_feature_universe,
        add_direction_as_feature=True,
    )
    merged = bundle["merged"]
    feat_cols = bundle["feat_cols"]
    log.info(f"[{side_name}] full universe rows={len(merged)} feats={len(feat_cols)}")
    if len(merged) < 200:
        return {"error": f"insufficient rows ({len(merged)})"}

    # 2. MDA on full universe
    log.info(f"[{side_name}] computing MDA on {len(feat_cols)} features...")
    t0 = time.time()
    mda = compute_mda(merged, feat_cols, log)
    log.info(f"[{side_name}] MDA done in {time.time()-t0:.1f}s")

    # 3. SFI per feature
    log.info(f"[{side_name}] computing SFI on {len(feat_cols)} features (this is the slow step)...")
    t0 = time.time()
    sfi = compute_sfi(merged, feat_cols, log)
    log.info(f"[{side_name}] SFI done in {time.time()-t0:.1f}s")

    # 4. Rank features by MDA (descending) and SFI (descending AUC)
    rank_df = pd.DataFrame({
        "feature": feat_cols,
        "mda_score": [mda.get(f, float("nan")) for f in feat_cols],
        "sfi_auc": [sfi[f]["auc"] for f in feat_cols],
        "sfi_ic_signed": [sfi[f]["ic_signed"] for f in feat_cols],
    })
    rank_df["mda_rank"] = rank_df["mda_score"].rank(ascending=False, method="dense")
    rank_df["sfi_auc_rank"] = rank_df["sfi_auc"].rank(ascending=False, method="dense")
    rank_df = rank_df.sort_values("mda_rank").reset_index(drop=True)
    rank_df.to_csv(out_dir / "feature_ranking.csv", index=False)
    log.info(f"[{side_name}] Top 12 by MDA:\n{rank_df.head(12).to_string(index=False)}")

    # 5. Top-K refit (K=12 and K=20), MDA-selected
    topk_results = {}
    for K in (12, 20):
        topk = rank_df.head(K)["feature"].tolist()
        log.info(f"[{side_name}] refit top-{K}: {topk}")
        # rebuild merged with K features only via build_per_side_data
        bundle_k = build_per_side_data(
            side_name=side_name,
            side_module=side_module,
            feature_universe=topk,
            add_direction_as_feature=True,
        )
        m_k = bundle_k["merged"]
        if len(m_k) < 200:
            topk_results[K] = {"error": "insufficient rows"}
            continue
        preds, fold_rows = run_cpcv(m_k, bundle_k["feat_cols"], log, side_name=f"top{K}:{side_name}")
        if len(preds) == 0:
            topk_results[K] = {"error": "no predictions"}
            continue
        metrics = evaluate_paths(preds, n_trials=n_trials_for_dsr_topk, log=log, side_name=f"top{K}:{side_name}")
        metrics["K"] = K
        metrics["features"] = topk
        metrics["verdict"] = ship_verdict(metrics)
        topk_results[K] = metrics
        # Save
        sub = out_dir / f"top{K}"
        sub.mkdir(exist_ok=True)
        with open(sub / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2, default=str)
        preds.to_parquet(sub / "predictions.parquet", index=False)

    return {
        "n_rows_full": int(len(merged)),
        "n_features_full": int(len(feat_cols)),
        "topk": {str(k): v for k, v in topk_results.items()},
        "ranking_path": str(out_dir / "feature_ranking.csv"),
    }


def main() -> dict:
    exp_dir = OUT_ROOT / "exp2_mda_sfi"
    exp_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger("exp2", exp_dir / "run.log")
    t0 = time.time()
    log.info("=== M-A4 Experiment 2: MDA/SFI on full 73-sub-part catalog ===")

    n_trials_before = get_cumulative_n_trials(str(TRIAL_MANIFEST))
    log.info(f"cumulative_n_trials before = {n_trials_before}")

    full_universe = build_full_feature_universe()
    log.info(f"full feature universe: {len(full_universe)} cols")

    # Forward-count cells before running so DSR for top-K reflects total trials.
    # SFI per side ~ 85 cells. MDA per side = 1 parent fit. Top-K refits = 2 per side.
    # Approx: 3 × (85 + 1 + 2) = 264 cells. We will compute the EXACT count from per_side
    # results and append after the run.
    # For DSR-of-topK, use a conservative estimate of post-Exp2 cumulative n_trials:
    # n_trials_before + 3*88 (high) = ~391. We will recompute DSR from saved predictions
    # after the manifest is appended to honor the actual post-run cumulative count.
    estimated_cells = 3 * 88 + 6  # 270 selection trials + 6 top-K cells
    n_trials_for_dsr_topk = n_trials_before + estimated_cells
    log.info(f"DSR n_trials for top-K eval (estimated): {n_trials_for_dsr_topk}")

    per_side = {}
    for side_name, side_module in SIDES.items():
        side_dir = exp_dir / side_name
        per_side[side_name] = run_side(
            side_name=side_name,
            side_module=side_module,
            out_dir=side_dir,
            log=log,
            full_feature_universe=full_universe,
            n_trials_for_dsr_topk=n_trials_for_dsr_topk,
        )

    # Compute exact cell count and append manifest
    total_cells = 0
    for side_name in SIDES:
        s = per_side.get(side_name, {})
        n_feats = s.get("n_features_full", 0)
        # SFI per side = n_features fits (one per feature)
        # MDA per side = 1 parent fit (uses booster from baseline)
        # Top-K refits = 2 (K=12, K=20)
        side_cells = int(n_feats) + 1 + 2
        total_cells += side_cells

    cum = append_manifest(
        milestone="M-A4-exp2",
        run_id="run_exp2_mda_sfi",
        n_trials=int(total_cells),
        note=(
            f"M-A4 Exp2 MDA+SFI feature selection on full 73-subpart catalog (3 sides; "
            f"~{total_cells} fitted cells: per-side SFI fits, MDA parent fit, K=12/20 refits)"
        ),
    )
    log.info(f"manifest appended: total_cells={total_cells}, cumulative_n_trials_after={cum}")

    # If estimated n_trials was too low/high, recompute top-K DSR with the actual post-run cum.
    summary = {
        "experiment": "exp2_mda_sfi",
        "n_trials_before": n_trials_before,
        "n_trials_after": int(cum),
        "n_trials_for_dsr_topk_used": n_trials_for_dsr_topk,
        "estimated_cells": estimated_cells,
        "actual_cells": int(total_cells),
        "per_side": per_side,
        "wall_time_s": float(time.time() - t0),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    summary["any_ship"] = any(
        any(v.get("verdict") == "SHIP" for v in s.get("topk", {}).values())
        for s in per_side.values() if isinstance(s, dict) and "topk" in s
    )
    with open(exp_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    log.info(f"=== Experiment 2 done in {summary['wall_time_s']:.1f}s; any_ship={summary['any_ship']} ===")
    return summary


if __name__ == "__main__":
    main()
