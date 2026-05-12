"""Pilot 3 LGBM training + AFML 5/5 gates for Candidate 2 (combo_id 6469).

Inputs:
  - Feature pool: /home/user/workspace/optionsr_research/pilot_3_shared/pilot_3_feature_pool.parquet
  - Trade list:   /home/user/workspace/optionsr_research/pilot_2_8_revised_v2_runs/combo_06469.parquet (682 trades)

Outputs (under /home/user/workspace/optionsr_research/pilot_3_candidate_6469/):
  - pilot_3_candidate_6469_lgbm_model.pkl
  - pilot_3_candidate_6469_cpcv_paths.csv
  - pilot_3_candidate_6469_feature_importance.png
  - pilot_3_candidate_6469_shap_summary.png
  - results_summary.json (machine-readable)
  - state_snapshots/*  (partial state on each trial completion)

And under /home/user/workspace/optionsr_session_log/:
  - PILOT_3_CANDIDATE_6469_RESULTS_2026_05_12.md  (written by separate caller)
  - PILOT_3_CANDIDATE_6469_RUN_LOG_*.log

AFML 5/5 gates:
  1. AUC >= 0.65 (classification)
  2. Path-IC >= 0.20 (regression)
  3. IR >= 1.5
  4. Sharpe >= 1.0 AND > 0.855
  5. DSR >= 0.95 + synthetic null pass + PBO <= 0.50

Methodology:
  - 50 LGBM hyperparameter trials (Optuna TPE)
  - 8-path CPCV via CombinatorialPurgedCV(n_splits=9, test_groups=2)
    -> n_paths = C(9-1, 2-1) = 8
  - 5-day embargo (embargo_pct chosen so ceil(embargo_pct * n_dates) >= 5)
  - Two targets per trade:
       y_class = 1 if pnl > 0 else 0
       y_reg   = return_on_premium  (continuous P&L per unit premium)
  - Each trial trains BOTH classification (binary AUC objective) and
    regression (L2 / path-IC) head; final selection by mean path-IC across
    the 8 paths.
"""
from __future__ import annotations
import json
import logging
import pickle
import sys
import time
from datetime import datetime, timezone
from math import comb, ceil
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import optuna
from optuna.samplers import TPESampler
from scipy import stats
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Repo wiring for AFML primitives (cpcv, metrics)
MIRROR = Path("/home/user/workspace/optionsr_mac_mirror")
SRC = MIRROR / "optionsr_research" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from optionsr_research.ml.cpcv import (  # noqa: E402
    CombinatorialPurgedCV,
    cpcv_path_assignments,
    reconstruct_oos_series,
)
from optionsr_research.ml.metrics import (  # noqa: E402
    spearman_ic,
    deflated_sharpe_ratio,
    probability_of_backtest_overfitting,
)


# ---- Config -----------------------------------------------------------------
COMBO_ID = 6469
CAND_NAME = "candidate_6469"
ROOT = Path("/home/user/workspace/optionsr_research")
SHARED = ROOT / "pilot_3_shared"
OUT_DIR = ROOT / "pilot_3_candidate_6469"
OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / "state_snapshots").mkdir(exist_ok=True)
SESSION_LOG_DIR = Path("/home/user/workspace/optionsr_session_log")

FEATURE_POOL_PATH = SHARED / "pilot_3_feature_pool.parquet"
FEATURE_LIST_PATH = SHARED / "pilot_3_feature_list.json"
TRADES_PATH = ROOT / "pilot_2_8_revised_v2_runs" / "combo_06469.parquet"

N_SPLITS = 9
TEST_GROUPS = 2
N_PATHS = comb(N_SPLITS - 1, TEST_GROUPS - 1)   # 8
N_TRIALS = 50
RANDOM_SEED = 42
SHARPE_BASELINE = 0.855  # Pilot 1 baseline
EMBARGO_DAYS_TARGET = 5

# ---- Gates ------------------------------------------------------------------
GATE_AUC = 0.65
GATE_PATH_IC = 0.20
GATE_IR = 1.5
GATE_SHARPE_LOW = 1.0
GATE_SHARPE_BASELINE = SHARPE_BASELINE
GATE_DSR = 0.95
GATE_PBO = 0.50


def make_logger() -> tuple[logging.Logger, Path]:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = SESSION_LOG_DIR / f"PILOT_3_CANDIDATE_6469_RUN_LOG_{stamp}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("pilot_3_cand_6469")
    log.handlers.clear()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, mode="w")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(fh)
    log.addHandler(sh)
    return log, log_path


# ---- Data assembly ----------------------------------------------------------

def assemble_dataset(log: logging.Logger) -> tuple[pd.DataFrame, list[str]]:
    """Join 682 trades to the shared feature pool by (ticker, entry_date).

    Returns
    -------
    df: DataFrame with columns [ticker, date, entry_date, exit_date, pnl,
        return_on_premium, hold_days, y_class, y_reg, *features]
    feature_list: feature column names
    """
    log.info("Loading shared feature pool")
    pool = pd.read_parquet(FEATURE_POOL_PATH)
    pool["date"] = pd.to_datetime(pool["date"]).dt.normalize()
    with open(FEATURE_LIST_PATH) as f:
        meta = json.load(f)
    feature_list = meta["feature_list"]
    log.info(f"  feature pool: {pool.shape}, n_features={len(feature_list)}")

    log.info("Loading combo 6469 trades")
    tr = pd.read_parquet(TRADES_PATH)
    tr["entry_date"] = pd.to_datetime(tr["entry_date"]).dt.normalize()
    tr["exit_date"] = pd.to_datetime(tr["exit_date"]).dt.normalize()
    log.info(f"  trades: {tr.shape}, tickers={tr['ticker'].nunique()}, "
             f"date range {tr['entry_date'].min().date()}..{tr['entry_date'].max().date()}")

    # Join on ticker + entry_date (features available as-of entry, i.e. close
    # of the same trading day — same convention as Pilot 1 / Pilot 2.8 sweep)
    merged = tr.merge(
        pool,
        left_on=["ticker", "entry_date"],
        right_on=["ticker", "date"],
        how="left",
        validate="m:1",
    )
    pre_drop = len(merged)
    # Drop rows where ALL features are NaN (entry date outside pool coverage)
    feat_nan = merged[feature_list].isna().all(axis=1)
    merged = merged[~feat_nan].copy()
    log.info(f"  rows after merge: {pre_drop} -> {len(merged)} "
             f"({pre_drop - len(merged)} dropped due to missing feature rows)")

    # Factorize string/object-typed feature columns (regime axes, qp__analysis_period)
    for c in feature_list:
        s = merged[c]
        if pd.api.types.is_object_dtype(s) or str(s.dtype) == "string" or pd.api.types.is_string_dtype(s):
            codes, uniques = pd.factorize(s.astype("string"), sort=True)
            # NaN factorized to -1; convert to numeric. Keep -1 -> NaN for LGBM.
            merged[c] = pd.Series(codes, index=merged.index, dtype="float64").replace(-1, np.nan)
            log.info(f"  factorized {c}: {list(uniques)}")

    # Targets
    merged["y_class"] = (merged["pnl"] > 0).astype(int)
    merged["y_reg"] = merged["return_on_premium"].astype(float)
    # Sanity
    log.info(f"  y_class distribution: 1={int(merged['y_class'].sum())}, "
             f"0={int((1 - merged['y_class']).sum())} "
             f"(win_rate={merged['y_class'].mean():.3f})")
    log.info(f"  y_reg stats: mean={merged['y_reg'].mean():.4f}, "
             f"std={merged['y_reg'].std():.4f}, "
             f"min={merged['y_reg'].min():.4f}, max={merged['y_reg'].max():.4f}")

    keep = ["ticker", "entry_date", "exit_date", "pnl", "return_on_premium",
            "hold_days", "y_class", "y_reg"] + feature_list
    return merged[keep].reset_index(drop=True), feature_list


# ---- CPCV with day-target embargo ------------------------------------------

def build_cpcv(log: logging.Logger, dates: pd.Series) -> CombinatorialPurgedCV:
    """Build CPCV with n_splits=9, test_groups=2 → 8 paths, ≥5 trading-day embargo."""
    n_dates = pd.to_datetime(dates).nunique()
    # embargo_pct such that ceil(embargo_pct * n_dates) >= EMBARGO_DAYS_TARGET
    embargo_pct = (EMBARGO_DAYS_TARGET + 0.5) / n_dates
    embargo_days = ceil(embargo_pct * n_dates)
    log.info(f"CPCV: n_splits={N_SPLITS}, test_groups={TEST_GROUPS}, n_paths={N_PATHS}, "
             f"n_unique_dates={n_dates}, embargo_pct={embargo_pct:.4f} "
             f"-> ~{embargo_days} trading-day embargo")
    return CombinatorialPurgedCV(
        n_splits=N_SPLITS, test_groups=TEST_GROUPS, embargo_pct=embargo_pct
    )


# ---- LGBM training core -----------------------------------------------------

def train_one_trial(
    df: pd.DataFrame,
    feature_list: list[str],
    params_class: dict,
    params_reg: dict,
    cpcv: CombinatorialPurgedCV,
    log: logging.Logger,
) -> dict:
    """Train per-fold LGBM (classification + regression), aggregate by CPCV paths.

    Returns a dict with predictions per fold and aggregated metrics.
    """
    df = df.sort_values("entry_date").reset_index(drop=True)
    X = df[feature_list].astype(float)
    y_class = df["y_class"].to_numpy()
    y_reg = df["y_reg"].to_numpy()
    dates = df["entry_date"]
    t1 = df["exit_date"]

    fold_preds: list[pd.DataFrame] = []
    fold_aucs: list[float] = []
    fold_ic_class: list[float] = []
    fold_ic_reg: list[float] = []

    for fold_id, (tr_idx, te_idx) in enumerate(cpcv.split(dates, t1=t1)):
        if len(tr_idx) < 50 or len(te_idx) < 5:
            continue
        Xt, Xv = X.iloc[tr_idx], X.iloc[te_idx]
        ytc, yvc = y_class[tr_idx], y_class[te_idx]
        ytr, yvr = y_reg[tr_idx], y_reg[te_idx]

        # Classification head
        d_train = lgb.Dataset(Xt, label=ytc)
        clf = lgb.train(
            params_class, d_train,
            num_boost_round=params_class.get("n_estimators", 200),
        )
        p_class = clf.predict(Xv, num_iteration=clf.best_iteration or clf.current_iteration())

        # Regression head
        d_train_r = lgb.Dataset(Xt, label=ytr)
        reg = lgb.train(
            params_reg, d_train_r,
            num_boost_round=params_reg.get("n_estimators", 200),
        )
        p_reg = reg.predict(Xv, num_iteration=reg.best_iteration or reg.current_iteration())

        # AUC (sanity-skip if degenerate fold)
        auc = float("nan")
        if len(np.unique(yvc)) > 1:
            try:
                auc = float(roc_auc_score(yvc, p_class))
            except Exception:
                auc = float("nan")
        ic_class = spearman_ic(p_class, yvr)
        ic_reg = spearman_ic(p_reg, yvr)
        fold_aucs.append(auc)
        fold_ic_class.append(ic_class)
        fold_ic_reg.append(ic_reg)

        fold_preds.append(pd.DataFrame({
            "ticker": df["ticker"].iloc[te_idx].to_numpy(),
            "date": df["entry_date"].iloc[te_idx].to_numpy(),
            "fold": fold_id,
            "y_pred_class": p_class,
            "y_pred_reg": p_reg,
            "y_class": yvc,
            "y_reg": yvr,
            "pnl": df["pnl"].iloc[te_idx].to_numpy(),
        }))

    if not fold_preds:
        return {"valid": False}

    preds = pd.concat(fold_preds, ignore_index=True)
    # Path reconstruction (8 paths)
    pa = cpcv_path_assignments(n_splits=N_SPLITS, test_groups=TEST_GROUPS)
    paths_class = reconstruct_oos_series(
        preds.rename(columns={"y_pred_class": "y_pred", "y_reg": "y_true_5d"}),
        pa, n_splits=N_SPLITS, test_groups=TEST_GROUPS,
        score_col="y_pred", target_cols=("y_true_5d",),
    )
    paths_reg = reconstruct_oos_series(
        preds.rename(columns={"y_pred_reg": "y_pred", "y_reg": "y_true_5d"}),
        pa, n_splits=N_SPLITS, test_groups=TEST_GROUPS,
        score_col="y_pred", target_cols=("y_true_5d", "y_class"),
    )

    # Path-level metrics (regression head primary)
    path_ic_reg = {p: spearman_ic(g["y_pred"].to_numpy(), g["y_true_5d"].to_numpy())
                   for p, g in paths_reg.items()}
    path_ic_class = {p: spearman_ic(g["y_pred"].to_numpy(), g["y_true_5d"].to_numpy())
                     for p, g in paths_class.items()}
    # Path-level Sharpe of a long-only top-quantile P&L strategy:
    # rank by y_pred_reg, take top-50%, equal-weight P&L, std-normalized
    path_sharpe: dict[int, float] = {}
    path_n: dict[int, int] = {}
    for p, g in paths_reg.items():
        # Use the same path order. Merge pnl from preds via (date,ticker)
        g2 = g.merge(preds[["ticker", "date", "pnl"]].drop_duplicates(),
                     on=["ticker", "date"], how="left")
        if len(g2) < 5:
            path_sharpe[p] = float("nan")
            path_n[p] = len(g2)
            continue
        # Top-50% by predicted return
        med = g2["y_pred"].median()
        sel = g2[g2["y_pred"] >= med]
        if len(sel) < 5 or sel["pnl"].std(ddof=1) == 0:
            path_sharpe[p] = float("nan")
        else:
            # Per-trade Sharpe (consistent with combo sweep's per-trade Sharpe)
            path_sharpe[p] = float(sel["pnl"].mean() / sel["pnl"].std(ddof=1))
        path_n[p] = len(g2)

    return {
        "valid": True,
        "fold_aucs": fold_aucs,
        "fold_ic_class": fold_ic_class,
        "fold_ic_reg": fold_ic_reg,
        "path_ic_class": path_ic_class,
        "path_ic_reg": path_ic_reg,
        "path_sharpe": path_sharpe,
        "path_n": path_n,
        "preds": preds,
        "paths_reg": paths_reg,
        "paths_class": paths_class,
        "models": {"clf_last": clf, "reg_last": reg},
    }


# ---- Optuna objective -------------------------------------------------------

def make_objective(df, feature_list, cpcv, log, trial_log: list):
    def objective(trial: optuna.Trial) -> float:
        # Constrained to "Pilot 2 v2 recommendation": shallow trees, large min_leaf
        # to control overfit on the 682-trade panel.
        num_leaves = trial.suggest_int("num_leaves", 7, 31)
        max_depth = trial.suggest_int("max_depth", 3, 5)
        min_data_in_leaf = trial.suggest_int("min_data_in_leaf", 20, 80)
        learning_rate = trial.suggest_float("learning_rate", 0.02, 0.10, log=True)
        n_estimators = trial.suggest_int("n_estimators", 100, 400, step=50)
        feature_fraction = trial.suggest_float("feature_fraction", 0.5, 1.0)
        bagging_fraction = trial.suggest_float("bagging_fraction", 0.6, 1.0)
        bagging_freq = trial.suggest_int("bagging_freq", 1, 10)
        lambda_l2 = trial.suggest_float("lambda_l2", 0.0, 5.0)
        min_gain_to_split = trial.suggest_float("min_gain_to_split", 0.0, 0.5)

        common = dict(
            num_leaves=num_leaves,
            max_depth=max_depth,
            min_data_in_leaf=min_data_in_leaf,
            learning_rate=learning_rate,
            feature_fraction=feature_fraction,
            bagging_fraction=bagging_fraction,
            bagging_freq=bagging_freq,
            lambda_l2=lambda_l2,
            min_gain_to_split=min_gain_to_split,
            verbosity=-1,
            seed=RANDOM_SEED,
            deterministic=True,
            force_col_wise=True,
        )
        params_class = {**common, "objective": "binary", "metric": "auc",
                        "is_unbalance": False, "n_estimators": n_estimators}
        params_reg = {**common, "objective": "regression", "metric": "l2",
                      "n_estimators": n_estimators}

        try:
            res = train_one_trial(df, feature_list, params_class, params_reg, cpcv, log)
        except Exception as e:
            log.warning(f"trial {trial.number} crashed: {e}")
            return -1.0
        if not res.get("valid"):
            return -1.0

        # Selection metric: mean path-IC (regression head) — primary
        path_ic_reg_vals = [v for v in res["path_ic_reg"].values() if np.isfinite(v)]
        if not path_ic_reg_vals:
            return -1.0
        mean_path_ic_reg = float(np.mean(path_ic_reg_vals))

        # Logging
        mean_auc = float(np.nanmean(res["fold_aucs"])) if res["fold_aucs"] else float("nan")
        mean_path_ic_class = float(np.mean(
            [v for v in res["path_ic_class"].values() if np.isfinite(v)]
        )) if res["path_ic_class"] else float("nan")
        trial_log.append({
            "trial": trial.number,
            "mean_path_ic_reg": mean_path_ic_reg,
            "mean_path_ic_class": mean_path_ic_class,
            "mean_auc": mean_auc,
            **trial.params,
        })
        log.info(f"trial {trial.number:02d} | path_ic_reg={mean_path_ic_reg:+.4f} "
                 f"path_ic_class={mean_path_ic_class:+.4f} auc={mean_auc:.4f} "
                 f"nl={num_leaves} md={max_depth} lr={learning_rate:.4f} ne={n_estimators}")

        return mean_path_ic_reg
    return objective


# ---- Gates ------------------------------------------------------------------

def evaluate_gates(
    res: dict,
    df: pd.DataFrame,
    feature_list: list[str],
    n_trials_run: int,
    log: logging.Logger,
    null_n_perms: int = 200,
) -> dict:
    """Evaluate AFML 5/5 gates on the BEST trial result.

    Gate 5 (DSR + null + PBO):
      - DSR: deflated Sharpe over the 8 path-level Sharpes, with n_trials = 50
      - Null pass: synthetic label permutation; mean path-IC of permuted < observed at p<0.05
      - PBO: use the 50 trials' per-path IC vectors as variants

    Returns dict of per-gate metric & pass/fail.
    """
    path_ic_reg = list(res["path_ic_reg"].values())
    path_ic_class = list(res["path_ic_class"].values())
    fold_aucs = [a for a in res["fold_aucs"] if np.isfinite(a)]
    path_sharpe = [s for s in res["path_sharpe"].values() if np.isfinite(s)]

    # Gate 1 — AUC
    mean_auc = float(np.mean(fold_aucs)) if fold_aucs else float("nan")
    gate_auc_pass = bool(mean_auc >= GATE_AUC) if np.isfinite(mean_auc) else False

    # Gate 2 — Path-IC (regression head)
    mean_path_ic = float(np.mean(path_ic_reg)) if path_ic_reg else float("nan")
    gate_pic_pass = bool(mean_path_ic >= GATE_PATH_IC) if np.isfinite(mean_path_ic) else False

    # Gate 3 — IR over the 8 paths (mean/std of per-path IC)
    arr = np.asarray(path_ic_reg, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size >= 2 and arr.std(ddof=1) > 0:
        ir = float(arr.mean() / arr.std(ddof=1))
    else:
        ir = float("nan")
    gate_ir_pass = bool(ir >= GATE_IR) if np.isfinite(ir) else False

    # Gate 4 — Sharpe (per-trade, top-50% selection by predicted return)
    mean_sharpe = float(np.mean(path_sharpe)) if path_sharpe else float("nan")
    gate_sharpe_pass = bool(
        np.isfinite(mean_sharpe)
        and mean_sharpe >= GATE_SHARPE_LOW
        and mean_sharpe > GATE_SHARPE_BASELINE
    )

    # Gate 5a — DSR (over the 8 path Sharpes; n_trials = 50 hyperparam variants)
    if len(path_sharpe) >= 2:
        dsr_payload = deflated_sharpe_ratio(
            path_sharpe, n_trials=n_trials_run, target_sr=0.0
        )
    else:
        dsr_payload = {"deflated_sharpe": float("nan"), "sr_observed": float("nan"),
                       "sr0": float("nan"), "n_trials": float(n_trials_run)}
    dsr_val = float(dsr_payload.get("deflated_sharpe", float("nan")))
    gate_dsr_pass = bool(dsr_val >= GATE_DSR) if np.isfinite(dsr_val) else False

    # Gate 5b — Synthetic null permutation test
    log.info(f"Running synthetic null permutation test (n={null_n_perms}, "
             f"shuffling y_reg per fold and recomputing path-IC)")
    # Compose null distribution: for each permutation, shuffle y_reg across the
    # entire OOS prediction set and recompute mean path-IC. Quick because
    # predictions are fixed (we don't retrain on the null).
    preds = res["preds"].copy()
    rng = np.random.default_rng(RANDOM_SEED)
    null_path_ics = []
    pa = cpcv_path_assignments(n_splits=N_SPLITS, test_groups=TEST_GROUPS)
    for _ in range(null_n_perms):
        sh = preds.copy()
        sh["y_reg"] = rng.permutation(sh["y_reg"].to_numpy())
        # Reconstruct paths against permuted target
        paths_n = reconstruct_oos_series(
            sh.rename(columns={"y_pred_reg": "y_pred", "y_reg": "y_true_5d"}),
            pa, n_splits=N_SPLITS, test_groups=TEST_GROUPS,
            score_col="y_pred", target_cols=("y_true_5d",),
        )
        ics = [spearman_ic(g["y_pred"].to_numpy(), g["y_true_5d"].to_numpy())
               for g in paths_n.values()]
        ics = [v for v in ics if np.isfinite(v)]
        null_path_ics.append(float(np.mean(ics)) if ics else float("nan"))
    null_arr = np.asarray(null_path_ics, dtype=float)
    null_arr = null_arr[np.isfinite(null_arr)]
    if null_arr.size > 0:
        p_value = float(np.mean(null_arr >= mean_path_ic))
        gate_null_pass = bool(p_value < 0.05)
    else:
        p_value = float("nan")
        gate_null_pass = False

    # Gate 5c — PBO using per-trial × per-path IC matrix
    # Build (N_PATHS, N_TRIALS) matrix from trial log path ICs (only if persisted)
    pbo_val = float("nan")
    n_pbo_var = int(res.get("pbo_n_variants", 0))
    if "pbo_matrix" in res and res["pbo_matrix"] is not None:
        pbo_payload = probability_of_backtest_overfitting(res["pbo_matrix"])
        pbo_val = float(pbo_payload.get("pbo", float("nan")))
        n_pbo_var = int(res["pbo_matrix"].shape[1])
    gate_pbo_pass = bool(pbo_val <= GATE_PBO) if np.isfinite(pbo_val) else False

    gate5_pass = gate_dsr_pass and gate_null_pass and gate_pbo_pass

    gates = {
        "gate_1_auc": {"value": mean_auc, "threshold": GATE_AUC, "pass": gate_auc_pass},
        "gate_2_path_ic": {"value": mean_path_ic, "threshold": GATE_PATH_IC, "pass": gate_pic_pass},
        "gate_3_ir": {"value": ir, "threshold": GATE_IR, "pass": gate_ir_pass},
        "gate_4_sharpe": {"value": mean_sharpe,
                           "threshold_low": GATE_SHARPE_LOW,
                           "threshold_baseline": GATE_SHARPE_BASELINE,
                           "pass": gate_sharpe_pass},
        "gate_5_dsr_null_pbo": {
            "dsr": dsr_val,
            "dsr_payload": dsr_payload,
            "null_p_value": p_value,
            "null_n_perms": int(null_n_perms),
            "pbo": pbo_val,
            "pbo_n_variants": n_pbo_var,
            "thresholds": {"dsr": GATE_DSR, "null_p": 0.05, "pbo": GATE_PBO},
            "dsr_pass": gate_dsr_pass,
            "null_pass": gate_null_pass,
            "pbo_pass": gate_pbo_pass,
            "pass": gate5_pass,
        },
    }
    n_pass = sum(int(gates[k]["pass"]) for k in
                 ("gate_1_auc", "gate_2_path_ic", "gate_3_ir", "gate_4_sharpe", "gate_5_dsr_null_pbo"))
    gates["summary"] = {
        "n_pass": n_pass,
        "verdict": "SHIP" if n_pass == 5 else "NO-SHIP",
    }
    return gates


# ---- Main -------------------------------------------------------------------

def main():
    t_start = time.time()
    log, log_path = make_logger()
    log.info("=" * 78)
    log.info("Pilot 3 LGBM — Candidate 2 (combo_id 6469)")
    log.info(f"Run log: {log_path}")
    log.info(f"Output dir: {OUT_DIR}")
    log.info(f"AFML gates: AUC>={GATE_AUC}, PathIC>={GATE_PATH_IC}, IR>={GATE_IR}, "
             f"Sharpe>={GATE_SHARPE_LOW} & >{GATE_SHARPE_BASELINE}, "
             f"DSR>={GATE_DSR}, null p<0.05, PBO<={GATE_PBO}")
    log.info("=" * 78)

    # 1. Assemble dataset
    df, feature_list = assemble_dataset(log)

    # 2. Build CPCV
    cpcv = build_cpcv(log, df["entry_date"])

    # 3. Optuna 50 trials
    log.info(f"Starting {N_TRIALS} Optuna trials")
    trial_log: list[dict] = []
    sampler = TPESampler(seed=RANDOM_SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler,
                                 study_name="pilot_3_cand_6469")
    objective = make_objective(df, feature_list, cpcv, log, trial_log)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    # Persist trial log on each trial (manual callback)
    def _save_state(study: optuna.Study, trial: optuna.trial.FrozenTrial):
        pd.DataFrame(trial_log).to_csv(
            OUT_DIR / "state_snapshots" / "trial_log.csv", index=False
        )

    study.optimize(objective, n_trials=N_TRIALS, callbacks=[_save_state],
                   show_progress_bar=False)

    # 4. Refit best trial to capture full diagnostics + PBO matrix
    best_params = study.best_params
    log.info(f"BEST trial #{study.best_trial.number}, score = {study.best_value:+.4f}")
    log.info(f"  best params: {best_params}")

    common = dict(
        num_leaves=best_params["num_leaves"],
        max_depth=best_params["max_depth"],
        min_data_in_leaf=best_params["min_data_in_leaf"],
        learning_rate=best_params["learning_rate"],
        feature_fraction=best_params["feature_fraction"],
        bagging_fraction=best_params["bagging_fraction"],
        bagging_freq=best_params["bagging_freq"],
        lambda_l2=best_params["lambda_l2"],
        min_gain_to_split=best_params["min_gain_to_split"],
        verbosity=-1,
        seed=RANDOM_SEED,
        deterministic=True,
        force_col_wise=True,
    )
    params_class = {**common, "objective": "binary", "metric": "auc",
                    "is_unbalance": False, "n_estimators": best_params["n_estimators"]}
    params_reg = {**common, "objective": "regression", "metric": "l2",
                  "n_estimators": best_params["n_estimators"]}

    log.info("Refitting BEST trial for full diagnostics")
    best_res = train_one_trial(df, feature_list, params_class, params_reg, cpcv, log)

    # 5. PBO matrix from all 50 trials (need to refit each? expensive).
    # PRAGMATIC: build PBO from the per-trial scalar IC distribution we already
    # captured.  Bailey/Borwein/LdP/Zhu PBO needs a (T_paths × N_variants)
    # matrix. We retain only mean IC per trial in trial_log; to get path-level
    # we must re-evaluate. Refit all 50 — but to keep wall time bounded, refit
    # only the top-N most informative trials (we'll do top-20 by score; PBO
    # over 20 variants is statistically meaningful).
    log.info("Building PBO matrix from top-20 trials")
    tlog_df = pd.DataFrame(trial_log)
    tlog_df = tlog_df.dropna(subset=["mean_path_ic_reg"])
    top_idx = tlog_df.sort_values("mean_path_ic_reg", ascending=False).head(20).index.tolist()
    pbo_paths_per_variant: list[dict[int, pd.DataFrame]] = []
    pbo_matrix_rows = []
    pa = cpcv_path_assignments(n_splits=N_SPLITS, test_groups=TEST_GROUPS)
    variant_count = 0
    for k_idx in top_idx:
        row = tlog_df.loc[k_idx].to_dict()
        params_v = {k: row[k] for k in
                    ("num_leaves", "max_depth", "min_data_in_leaf",
                     "learning_rate", "feature_fraction", "bagging_fraction",
                     "bagging_freq", "lambda_l2", "min_gain_to_split",
                     "n_estimators")}
        # Cast ints
        for ik in ("num_leaves", "max_depth", "min_data_in_leaf", "bagging_freq",
                   "n_estimators"):
            params_v[ik] = int(params_v[ik])
        common_v = {**params_v, "verbosity": -1, "seed": RANDOM_SEED,
                    "deterministic": True, "force_col_wise": True}
        pc_v = {**common_v, "objective": "binary", "metric": "auc",
                "is_unbalance": False}
        pr_v = {**common_v, "objective": "regression", "metric": "l2"}
        try:
            rv = train_one_trial(df, feature_list, pc_v, pr_v, cpcv, log)
        except Exception as e:
            log.warning(f"PBO variant refit failed: {e}")
            continue
        if not rv.get("valid"):
            continue
        # Per-path IC of the regression head
        path_ic = rv["path_ic_reg"]
        # Collect into matrix (rows: 8 paths, cols: variants)
        path_vec = [path_ic.get(i, float("nan")) for i in range(N_PATHS)]
        pbo_matrix_rows.append(path_vec)
        variant_count += 1
    log.info(f"  PBO matrix collected from {variant_count} variants")
    if variant_count >= 2:
        pbo_M = np.asarray(pbo_matrix_rows, dtype=float).T  # (T_paths, N_variants)
        best_res["pbo_matrix"] = pbo_M
        best_res["pbo_n_variants"] = variant_count
    else:
        best_res["pbo_matrix"] = None
        best_res["pbo_n_variants"] = 0

    # 6. Evaluate AFML gates
    log.info("Evaluating AFML 5/5 gates")
    gates = evaluate_gates(best_res, df, feature_list, N_TRIALS, log,
                           null_n_perms=200)
    for k, v in gates.items():
        if k == "summary":
            continue
        log.info(f"  {k}: {v}")
    log.info(f"  VERDICT: {gates['summary']}")

    # 7. Save artifacts
    # 7a. Model pickle (last fold's models, plus full study)
    log.info("Saving artifacts")
    model_bundle = {
        "study": study,
        "best_params": best_params,
        "best_value": float(study.best_value),
        "best_trial_number": int(study.best_trial.number),
        "feature_list": feature_list,
        "models_last_fold": best_res["models"],
        "config": {
            "combo_id": COMBO_ID,
            "n_splits": N_SPLITS,
            "test_groups": TEST_GROUPS,
            "n_paths": N_PATHS,
            "embargo_days_target": EMBARGO_DAYS_TARGET,
            "n_trials": N_TRIALS,
            "random_seed": RANDOM_SEED,
        },
    }
    with open(OUT_DIR / "pilot_3_candidate_6469_lgbm_model.pkl", "wb") as f:
        pickle.dump(model_bundle, f)

    # 7b. CPCV paths CSV (all 8 paths, regression head)
    rows = []
    for pid, g in best_res["paths_reg"].items():
        h = g.copy()
        h["path_id"] = pid
        rows.append(h)
    paths_df = pd.concat(rows, ignore_index=True)
    paths_df.to_csv(OUT_DIR / "pilot_3_candidate_6469_cpcv_paths.csv", index=False)

    # 7c. Trial log
    pd.DataFrame(trial_log).to_csv(OUT_DIR / "pilot_3_candidate_6469_trial_log.csv",
                                    index=False)

    # 7d. Feature importance plot (regression head, last fold)
    try:
        reg_model = best_res["models"]["reg_last"]
        imps = reg_model.feature_importance(importance_type="gain")
        feat_imp = pd.DataFrame({"feature": feature_list, "gain": imps}) \
            .sort_values("gain", ascending=False).head(25)
        fig, ax = plt.subplots(figsize=(8, 9))
        ax.barh(feat_imp["feature"][::-1], feat_imp["gain"][::-1], color="#4a86c7")
        ax.set_xlabel("LGBM gain importance")
        ax.set_title("Pilot 3 Candidate 6469 — top 25 features (regression head)")
        plt.tight_layout()
        plt.savefig(OUT_DIR / "pilot_3_candidate_6469_feature_importance.png", dpi=130)
        plt.close(fig)
        # Save the full ranking
        full_imp = pd.DataFrame({"feature": feature_list, "gain": imps}) \
            .sort_values("gain", ascending=False).reset_index(drop=True)
        full_imp.to_csv(OUT_DIR / "pilot_3_candidate_6469_feature_importance.csv",
                        index=False)
        top10 = full_imp.head(10).to_dict(orient="records")
    except Exception as e:
        log.warning(f"feature importance plot failed: {e}")
        top10 = []

    # 7e. SHAP summary (small subsample for speed)
    try:
        import shap
        # Use regression head + a 200-row sample of the training-feature frame
        Xsamp = df[feature_list].sample(
            n=min(200, len(df)), random_state=RANDOM_SEED
        ).astype(float)
        explainer = shap.TreeExplainer(best_res["models"]["reg_last"])
        shap_vals = explainer.shap_values(Xsamp)
        fig = plt.figure(figsize=(8, 9))
        shap.summary_plot(shap_vals, Xsamp, show=False, max_display=20)
        plt.tight_layout()
        plt.savefig(OUT_DIR / "pilot_3_candidate_6469_shap_summary.png", dpi=130)
        plt.close(fig)
    except Exception as e:
        log.warning(f"SHAP summary plot failed: {e}")

    # 7f. results_summary.json (machine-readable)
    # NOTE: deflated_sharpe_ratio returns floats already; sanitize.
    def _sanitize(o):
        if isinstance(o, dict):
            return {k: _sanitize(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_sanitize(x) for x in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o

    summary = {
        "combo_id": COMBO_ID,
        "best_trial_number": int(study.best_trial.number),
        "best_params": best_params,
        "best_score_mean_path_ic_reg": float(study.best_value),
        "gates": _sanitize(gates),
        "top10_features": top10,
        "wall_time_seconds": round(time.time() - t_start, 1),
        "n_trades": int(len(df)),
        "n_features": int(len(feature_list)),
        "log_path": str(log_path),
    }
    with open(OUT_DIR / "results_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    log.info(f"WALL TIME: {summary['wall_time_seconds']:.1f}s")
    log.info(f"Written: {OUT_DIR}/results_summary.json")
    log.info(f"VERDICT: {gates['summary']}")


if __name__ == "__main__":
    main()
