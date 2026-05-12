"""Pilot 3 LGBM training + AFML 5/5 gates — Candidate 3 (combo_id 7069).

Combo 7069 spec: long_call, target_delta=0.50, target_dte=30, K=20,
sqz_min_dots=3, histogram_states=(0,2), vertical_days=30,
profit_atr_mult=2.0, stop_close_days=2.

Methodology (identical to Candidates 1/2):
  1. Feature pool: 15 Pilot 2 v2 survivors + ~80 legacy-family columns + 4 regime
     anchors + 3 regime_just_turned_up_lookback_N (N in {3,5,10}) ≈ ~100 features.
  2. LGBM 50 hyperparam trials (LightGBM, sign-of-PnL classification primary,
     PnL regression secondary).
  3. CPCV: n_splits=9, test_groups=2 → 36 folds, 8 paths (AFML 12.3).
     embargo_pct chosen so the embargo window ≈ 5 trading days.
  4. AFML 5/5 gates:
       (1) classification AUC ≥ 0.65 (per-path mean)
       (2) Path-IC ≥ 0.20 (mean over 8 paths)
       (3) IR ≥ 1.5 (mean / std of path ICs)
       (4) Sharpe ≥ 1.0 AND > Pilot 1 baseline (0.855)
       (5) DSR ≥ 0.95 AND synthetic null pass AND PBO ≤ 0.50.
"""
from __future__ import annotations

import json
import logging
import pickle
import sys
import time
import warnings
from datetime import datetime, timezone
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

# Add path
sys.path.insert(0, "/home/user/workspace/optionsr_mac_mirror/optionsr_research/src")
from optionsr_research.ml.cpcv import (  # noqa: E402
    CombinatorialPurgedCV,
    cpcv_path_assignments,
    cpcv_paths,
)
from optionsr_research.ml.metrics import (  # noqa: E402
    deflated_sharpe_ratio,
    probability_of_backtest_overfitting,
    spearman_ic,
)

import lightgbm as lgb  # noqa: E402

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
COMBO_ID = 7069
CANDIDATE = "candidate_7069"
SEED = 42

OUT_DIR = Path("/home/user/workspace/optionsr_research/pilot_3_candidate_7069")
SHARED_DIR = Path("/home/user/workspace/optionsr_research/pilot_3_shared")
SESSION_LOG_DIR = Path("/home/user/workspace/optionsr_session_log")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SHARED_DIR.mkdir(parents=True, exist_ok=True)

TS = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
LOG_PATH = SESSION_LOG_DIR / f"PILOT_3_CANDIDATE_7069_RUN_LOG_{TS}.log"

FEATURE_MATRIX = Path(
    "/home/user/workspace/optionsr_research/feature_matrix_v3_regime_expanded_leakfree.parquet"
)
TRADES = Path(
    f"/home/user/workspace/optionsr_research/pilot_2_8_revised_v2_runs/combo_{COMBO_ID:05d}.parquet"
)

N_TRIALS = 50
N_SPLITS = 9
TEST_GROUPS = 2
EMBARGO_PCT = 0.005  # ~5 trading days for ~1000-day span
PILOT_1_BASELINE = 0.855
N_SYNTHETIC_NULLS = 100

# Survivor pool from Pilot 2 v2 (15 features).
SURVIVORS = [
    "b3__sma50_slope_pct",
    "ema__snw_state",
    "raf__major_buy_value",
    "rsi_14_z20",
    "tr__tr_falling_3",
    "sqz_u__bb_kc_ratio",
    "momcont__vol_avg_50",
    "ema__sp_state",
    "b3__big3_squeeze_on",
    "rv_60d",
    "qp__l2",
    "sr__sr_bearaccel_3",
    "b3__sn_close_lt_sma200",
    "ema__stack_state_unreliable",
    "b3__sn_close_lt_sma50",
]
LEGACY_FAMILIES = [
    "ema__", "b3__", "hilo__", "ten_x__", "sqz_u__",
    "raf__", "momcont__", "rev__", "qp__",
]  # tr__ and sr__ dropped per Pilot 2 v2 verdict
REGIME_ANCHORS = ["regime_vol_level", "regime_trajectory", "regime_trend", "vix_pctile_252"]

# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(LOG_PATH), logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("pilot_3_c7069")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def build_feature_pool(fm: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    """Return the feature list and a feature frame with regime_just_turned_up_* added."""
    cols = list(fm.columns)
    pool: list[str] = []
    # Survivors first
    pool.extend(SURVIVORS)
    # Then legacy families: cap each to ~9 representatives (9 families × 9 = 81 ≈ "80 legacy")
    # to match the Pilot 2 v2 brief's ~100-feature pool spec. Pick by stable alphabetical sort
    # so that all three Pilot-3 candidates get the same legacy slate.
    LEGACY_CAP_PER_FAMILY = 9
    for fam in LEGACY_FAMILIES:
        fam_cols = sorted([c for c in cols if c.startswith(fam) and c not in pool])
        pool.extend(fam_cols[:LEGACY_CAP_PER_FAMILY])
    # Regime anchors
    for c in REGIME_ANCHORS:
        if c not in pool:
            pool.append(c)
    # Derive regime_just_turned_up_lookback_N
    # "just_turned_up": regime_trajectory transitioned to an upward state (UP/IMPROVING) within last N bars.
    # The dataset uses regime_trajectory as strings ("WARMUP"/<state-name>).
    fm = fm.copy()
    if "regime_trajectory" in fm.columns:
        traj = fm["regime_trajectory"].astype(str)
        # Treat any state containing "UP" or "IMPROV" as an "up" trajectory; everything else not-up.
        up_now = traj.str.contains("UP", na=False) | traj.str.contains("IMPROV", na=False)
        fm["__up_now"] = up_now.astype(np.int8)
        # Per-ticker rolling max of a 0/1 flag, restricted to a transition: today up and yesterday not up.
        fm = fm.sort_values(["ticker", "date"]).reset_index(drop=True)
        prev = fm.groupby("ticker")["__up_now"].shift(1).fillna(0).astype(np.int8)
        transition = ((fm["__up_now"] == 1) & (prev == 0)).astype(np.int8)
        fm["__just_turned_up"] = transition
        for n in (3, 5, 10):
            colname = f"regime_just_turned_up_lookback_{n}"
            # rolling max with window n per ticker
            r = (
                fm.groupby("ticker")["__just_turned_up"]
                .rolling(window=n, min_periods=1)
                .max()
                .reset_index(level=0, drop=True)
            )
            fm[colname] = r.fillna(0).astype(np.int8)
            pool.append(colname)
        fm = fm.drop(columns=["__up_now", "__just_turned_up"])

    # Encode any string-typed regime anchors into integer codes (LightGBM-friendly).
    for c in REGIME_ANCHORS:
        if c in fm.columns and fm[c].dtype == object:
            fm[c] = pd.Categorical(fm[c].astype(str)).codes.astype(np.int16)
    # Also handle if `str` arrow dtype:
    for c in REGIME_ANCHORS:
        if c in fm.columns and str(fm[c].dtype) in ("string", "str"):
            fm[c] = pd.Categorical(fm[c].astype(str)).codes.astype(np.int16)

    # Drop any non-numeric columns from the pool
    final_pool: list[str] = []
    for c in pool:
        if c not in fm.columns:
            continue
        if pd.api.types.is_numeric_dtype(fm[c]):
            final_pool.append(c)
    return final_pool, fm


def build_xy(trades: pd.DataFrame, fm: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Join trades to feature matrix on (ticker, entry_date) and return X/y joined frame."""
    fm_use = fm[["ticker", "date"] + features].copy()
    fm_use = fm_use.rename(columns={"date": "entry_date"})
    fm_use["entry_date"] = pd.to_datetime(fm_use["entry_date"])
    trades = trades.copy()
    trades["entry_date"] = pd.to_datetime(trades["entry_date"])
    trades["exit_date"] = pd.to_datetime(trades["exit_date"])
    out = trades.merge(fm_use, on=["ticker", "entry_date"], how="left")
    n_drop = out[features].isna().all(axis=1).sum()
    log.info("Trades joined to features: %d rows, %d with all-NaN features (will be dropped)", len(out), int(n_drop))
    out = out.dropna(subset=features, how="all").reset_index(drop=True)
    # Fill remaining NaNs with column medians (LightGBM handles NaN but we still want a finite matrix)
    for c in features:
        if out[c].isna().any():
            med = out[c].median()
            if pd.isna(med):
                med = 0.0
            out[c] = out[c].fillna(med)
    # Final target columns
    out["y_class"] = (out["pnl"] > 0).astype(int)
    out["y_reg"] = out["pnl"].astype(float)
    out = out.sort_values("entry_date").reset_index(drop=True)
    return out


def sample_trial_params(rng: np.random.Generator, idx: int) -> dict:
    """50 LGBM trials. Constraints per Pilot 2 v2 brief:
       max_depth ≤ 4, num_leaves ≤ 31, min_data_in_leaf reasonable, lr ~ 0.05.
       But with N≈660 trades we tighten min_data_in_leaf to {20, 40, 60, 100}.
    """
    return {
        "num_leaves": int(rng.choice([7, 15, 23, 31])),
        "max_depth": int(rng.choice([3, 4])),
        "learning_rate": float(rng.choice([0.02, 0.03, 0.05, 0.08])),
        "min_data_in_leaf": int(rng.choice([20, 30, 50, 80])),
        "feature_fraction": float(rng.choice([0.6, 0.75, 0.9, 1.0])),
        "bagging_fraction": float(rng.choice([0.6, 0.75, 0.9, 1.0])),
        "bagging_freq": int(rng.choice([0, 3, 5])),
        "lambda_l2": float(rng.choice([0.0, 0.5, 1.0, 2.0])),
        "n_estimators": int(rng.choice([100, 200, 300, 500])),
        "objective": "binary",
        "metric": "auc",
        "verbose": -1,
        "seed": SEED + idx,
        "deterministic": True,
        "force_col_wise": True,
        "is_unbalance": False,
    }


def reconstruct_paths(
    fold_oos: list[dict],
    n_splits: int,
    test_groups: int,
) -> dict[int, pd.DataFrame]:
    """Reconstruct OOS paths from fold-level test outputs.

    fold_oos is a list of dicts:
       { 'fold_id': int, 'group_id': int, 'frame': pd.DataFrame with cols
         [entry_date, ticker, y_pred, y_true, y_reg, y_true_5d] }
    """
    assignments = cpcv_path_assignments(n_splits, test_groups)
    # path_id -> list of frames
    path_frames: dict[int, list[pd.DataFrame]] = {}
    for entry in fold_oos:
        key = (entry["fold_id"], entry["group_id"])
        if key not in assignments:
            continue
        pid = assignments[key]
        path_frames.setdefault(pid, []).append(entry["frame"])
    paths: dict[int, pd.DataFrame] = {}
    for pid, frames in path_frames.items():
        df = pd.concat(frames, ignore_index=True).sort_values("entry_date")
        paths[pid] = df.reset_index(drop=True)
    return paths


def run_trial(
    trial_idx: int,
    data: pd.DataFrame,
    features: list[str],
    cv: CombinatorialPurgedCV,
    rng: np.random.Generator,
) -> dict:
    params = sample_trial_params(rng, trial_idx)
    # CPCV split returns (train_idx, test_idx) per fold (in lex order).
    fold_combos = list(__import__("itertools").combinations(range(N_SPLITS), TEST_GROUPS))
    fold_oos: list[dict] = []
    aucs: list[float] = []
    dates = data["entry_date"]
    # Build per-fold group->date mapping for path attribution.
    unique_dates = np.array(sorted(dates.unique()))
    bounds = np.linspace(0, len(unique_dates), N_SPLITS + 1, dtype=int)
    date_to_group: dict = {}
    for g in range(N_SPLITS):
        for d in unique_dates[bounds[g]:bounds[g+1]]:
            date_to_group[d] = g

    X = data[features].to_numpy(dtype=np.float32)
    y_cls = data["y_class"].to_numpy(dtype=np.int8)
    y_reg = data["y_reg"].to_numpy(dtype=np.float32)

    # Build t1 (exit_date) for purging.
    t1 = data["exit_date"]

    for fold_id, (train_idx, test_idx) in enumerate(cv.split(dates, t1=t1)):
        if len(train_idx) < 30 or len(test_idx) < 5:
            continue
        # Skip folds with single-class training labels.
        if len(np.unique(y_cls[train_idx])) < 2:
            continue
        model = lgb.LGBMClassifier(**params)
        model.fit(X[train_idx], y_cls[train_idx])
        proba = model.predict_proba(X[test_idx])[:, 1]
        try:
            auc = roc_auc_score(y_cls[test_idx], proba) if len(np.unique(y_cls[test_idx])) > 1 else np.nan
        except Exception:
            auc = np.nan
        if np.isfinite(auc):
            aucs.append(auc)
        # Per-row attribution to a group (which test-group does the row's date belong to within this combo)
        test_combo = fold_combos[fold_id]
        test_frame = data.iloc[test_idx][["entry_date", "ticker", "y_class", "y_reg"]].copy()
        test_frame["y_pred"] = proba
        # for each test row, determine which group (0..n_splits) its date sits in.
        test_frame["__grp"] = test_frame["entry_date"].map(date_to_group).fillna(-1).astype(int)
        for g in test_combo:
            sub = test_frame[test_frame["__grp"] == g].drop(columns=["__grp"]).copy()
            if not sub.empty:
                sub = sub.rename(columns={"y_class": "y_true", "y_reg": "y_true_5d"})
                # y_true_5d is the regression target (signed pnl)
                fold_oos.append({"fold_id": fold_id, "group_id": int(g), "frame": sub})
    paths = reconstruct_paths(fold_oos, N_SPLITS, TEST_GROUPS)
    # Path-level metrics
    path_ic: dict[int, float] = {}
    path_sharpe: dict[int, float] = {}  # interpret as trade-PnL sharpe of correctly-signed positions
    for pid, frame in paths.items():
        ic = spearman_ic(frame["y_pred"].to_numpy(), frame["y_true_5d"].to_numpy())
        path_ic[pid] = ic
        # Threshold strategy Sharpe: take long the trade when proba > 0.5, ignore otherwise; pnl = y_true_5d.
        sig = (frame["y_pred"] > 0.5).astype(int)
        ret = sig * frame["y_true_5d"].to_numpy()
        if ret.std(ddof=1) > 0:
            sh = (ret.mean() / ret.std(ddof=1)) * np.sqrt(252.0 / max(1.0, frame["entry_date"].nunique()))
            # Above is an awkward annualization; use simpler approach: Sharpe per-trade then annualize via 252/avg_hold
            mean_ret = ret.mean()
            sd_ret = ret.std(ddof=1)
            avg_hold = 7.0  # combo 7069 avg hold ~6.6 days; round to 7
            ann_factor = np.sqrt(252.0 / avg_hold)
            sh = (mean_ret / sd_ret) * ann_factor if sd_ret > 0 else 0.0
            path_sharpe[pid] = sh
        else:
            path_sharpe[pid] = 0.0
    mean_auc = float(np.mean(aucs)) if aucs else float("nan")
    mean_ic = float(np.nanmean(list(path_ic.values()))) if path_ic else float("nan")
    std_ic = float(np.nanstd(list(path_ic.values()), ddof=1)) if len(path_ic) > 1 else float("nan")
    ir = mean_ic / std_ic if (std_ic and std_ic > 0 and np.isfinite(std_ic)) else float("nan")
    mean_sharpe = float(np.nanmean(list(path_sharpe.values()))) if path_sharpe else float("nan")
    return {
        "trial_idx": trial_idx,
        "params": params,
        "n_folds_ok": len(aucs),
        "n_paths": len(paths),
        "mean_auc": mean_auc,
        "mean_path_ic": mean_ic,
        "std_path_ic": std_ic,
        "ir": ir,
        "mean_sharpe": mean_sharpe,
        "path_ic": path_ic,
        "path_sharpe": path_sharpe,
        "paths": paths,
    }


def run_synthetic_null(
    data: pd.DataFrame,
    features: list[str],
    cv: CombinatorialPurgedCV,
    best_params: dict,
    n_runs: int = N_SYNTHETIC_NULLS,
) -> dict:
    """Run permutation-of-labels null. Returns the distribution of mean Path-IC and DSR."""
    rng = np.random.default_rng(SEED + 99)
    null_ics: list[float] = []
    null_sharpes: list[float] = []
    for k in range(n_runs):
        data_perm = data.copy()
        perm = rng.permutation(len(data_perm))
        data_perm["y_class"] = data["y_class"].values[perm]
        data_perm["y_reg"] = data["y_reg"].values[perm]
        # one quick CPCV pass per permutation, with the best params
        rng_trial = np.random.default_rng(SEED + 100 + k)
        result = run_trial_lite(data_perm, features, cv, best_params)
        if np.isfinite(result["mean_path_ic"]):
            null_ics.append(result["mean_path_ic"])
        if np.isfinite(result["mean_sharpe"]):
            null_sharpes.append(result["mean_sharpe"])
    null_ics = np.array(null_ics, dtype=float)
    return {
        "n_runs": len(null_ics),
        "null_ic_mean": float(null_ics.mean()) if null_ics.size else float("nan"),
        "null_ic_std": float(null_ics.std(ddof=1)) if null_ics.size > 1 else float("nan"),
        "null_ic_p95": float(np.percentile(null_ics, 95)) if null_ics.size else float("nan"),
        "null_sharpe_p95": float(np.percentile(null_sharpes, 95)) if null_sharpes else float("nan"),
        "null_ic_samples": null_ics.tolist(),
    }


def run_trial_lite(
    data: pd.DataFrame,
    features: list[str],
    cv: CombinatorialPurgedCV,
    params: dict,
) -> dict:
    """Faster trial — no path attribution dict, just summary metrics."""
    fold_combos = list(__import__("itertools").combinations(range(N_SPLITS), TEST_GROUPS))
    dates = data["entry_date"]
    unique_dates = np.array(sorted(dates.unique()))
    bounds = np.linspace(0, len(unique_dates), N_SPLITS + 1, dtype=int)
    date_to_group: dict = {}
    for g in range(N_SPLITS):
        for d in unique_dates[bounds[g]:bounds[g+1]]:
            date_to_group[d] = g

    X = data[features].to_numpy(dtype=np.float32)
    y_cls = data["y_class"].to_numpy(dtype=np.int8)
    t1 = data["exit_date"]
    fold_oos: list[dict] = []
    for fold_id, (train_idx, test_idx) in enumerate(cv.split(dates, t1=t1)):
        if len(train_idx) < 30 or len(test_idx) < 5:
            continue
        if len(np.unique(y_cls[train_idx])) < 2:
            continue
        model = lgb.LGBMClassifier(**params)
        model.fit(X[train_idx], y_cls[train_idx])
        proba = model.predict_proba(X[test_idx])[:, 1]
        test_combo = fold_combos[fold_id]
        test_frame = data.iloc[test_idx][["entry_date", "y_class", "y_reg"]].copy()
        test_frame["y_pred"] = proba
        test_frame["__grp"] = test_frame["entry_date"].map(date_to_group).fillna(-1).astype(int)
        for g in test_combo:
            sub = test_frame[test_frame["__grp"] == g].drop(columns=["__grp"]).copy()
            if not sub.empty:
                sub = sub.rename(columns={"y_class": "y_true", "y_reg": "y_true_5d"})
                fold_oos.append({"fold_id": fold_id, "group_id": int(g), "frame": sub})
    paths = reconstruct_paths(fold_oos, N_SPLITS, TEST_GROUPS)
    path_ic: list[float] = []
    path_sharpe: list[float] = []
    for pid, frame in paths.items():
        ic = spearman_ic(frame["y_pred"].to_numpy(), frame["y_true_5d"].to_numpy())
        path_ic.append(ic)
        sig = (frame["y_pred"] > 0.5).astype(int)
        ret = sig * frame["y_true_5d"].to_numpy()
        sd = ret.std(ddof=1)
        if sd > 0:
            mean_ret = ret.mean()
            ann_factor = np.sqrt(252.0 / 7.0)
            path_sharpe.append((mean_ret / sd) * ann_factor)
        else:
            path_sharpe.append(0.0)
    return {
        "mean_path_ic": float(np.nanmean(path_ic)) if path_ic else float("nan"),
        "mean_sharpe": float(np.nanmean(path_sharpe)) if path_sharpe else float("nan"),
        "n_paths": len(paths),
    }


def main() -> None:
    t_start = time.time()
    log.info("Pilot 3 Candidate 7069 — START")
    log.info("Output dir: %s", OUT_DIR)
    log.info("Log file:   %s", LOG_PATH)

    # 1. Load inputs.
    log.info("Loading feature matrix %s", FEATURE_MATRIX)
    fm = pd.read_parquet(FEATURE_MATRIX)
    log.info("Feature matrix: %s", fm.shape)

    log.info("Loading trades %s", TRADES)
    trades = pd.read_parquet(TRADES)
    log.info("Trades: %s | win_rate=%.3f | mean_pnl=%.2f",
             trades.shape,
             (trades["pnl"] > 0).mean(),
             trades["pnl"].mean())

    # 2. Feature pool.
    features, fm = build_feature_pool(fm)
    log.info("Feature pool size: %d (target ~100)", len(features))
    (SHARED_DIR / "feature_pool.json").write_text(json.dumps(features, indent=2))
    log.info("Wrote shared feature pool to %s/feature_pool.json", SHARED_DIR)

    # 3. Join.
    data = build_xy(trades, fm, features)
    log.info("Joined data: %s | class balance: %s", data.shape, dict(data["y_class"].value_counts()))
    # Save the joined frame for downstream visualization.
    data[["ticker", "entry_date", "exit_date", "pnl", "y_class", "y_reg"] + features].to_parquet(
        OUT_DIR / "joined_data.parquet"
    )

    # 4. CPCV setup.
    cv = CombinatorialPurgedCV(n_splits=N_SPLITS, test_groups=TEST_GROUPS, embargo_pct=EMBARGO_PCT)
    n_folds = cv.get_n_folds()
    n_paths = cpcv_paths(N_SPLITS, TEST_GROUPS)
    log.info("CPCV: n_splits=%d test_groups=%d -> %d folds, %d paths",
             N_SPLITS, TEST_GROUPS, n_folds, n_paths)

    # 5. Hyperparam search.
    rng = np.random.default_rng(SEED)
    results: list[dict] = []
    log.info("Starting %d-trial hyperparameter search", N_TRIALS)
    for k in range(N_TRIALS):
        t0 = time.time()
        try:
            res = run_trial(k, data, features, cv, rng)
        except Exception as exc:
            log.exception("Trial %d failed: %s", k, exc)
            continue
        results.append(res)
        log.info("Trial %02d/%d | auc=%.3f ic=%.3f ir=%.3f sh=%.3f folds=%d paths=%d | %.1fs",
                 k + 1, N_TRIALS, res["mean_auc"], res["mean_path_ic"], res["ir"],
                 res["mean_sharpe"], res["n_folds_ok"], res["n_paths"], time.time() - t0)
        # Save partial state every 10 trials.
        if (k + 1) % 10 == 0:
            _save_partial(results, OUT_DIR)
    log.info("Trials done in %.1fs", time.time() - t_start)

    # 6. Select best trial (by mean Path-IC; tie-break by IR, then AUC).
    finite = [r for r in results if np.isfinite(r["mean_path_ic"])]
    if not finite:
        log.error("No finite trial results")
        return
    best = max(finite, key=lambda r: (r["mean_path_ic"], r["ir"] if np.isfinite(r["ir"]) else -1, r["mean_auc"]))
    log.info("BEST trial=%d: ic=%.3f ir=%.3f auc=%.3f sharpe=%.3f params=%s",
             best["trial_idx"], best["mean_path_ic"], best["ir"], best["mean_auc"], best["mean_sharpe"],
             json.dumps(best["params"]))

    # 7. Refit on full data with best params (for SHAP/feature_importance + model artifact).
    X = data[features].to_numpy(dtype=np.float32)
    y_cls = data["y_class"].to_numpy(dtype=np.int8)
    final_model = lgb.LGBMClassifier(**best["params"])
    final_model.fit(X, y_cls)
    with open(OUT_DIR / "pilot_3_candidate_7069_lgbm_model.pkl", "wb") as f:
        pickle.dump({"model": final_model, "features": features, "params": best["params"]}, f)

    # 8. Save best-trial paths CSV.
    best_paths_rows: list[pd.DataFrame] = []
    for pid, frame in best["paths"].items():
        f = frame.copy()
        f["path_id"] = pid
        best_paths_rows.append(f)
    if best_paths_rows:
        cpcv_df = pd.concat(best_paths_rows, ignore_index=True)
        cpcv_df.to_csv(OUT_DIR / "pilot_3_candidate_7069_cpcv_paths.csv", index=False)
        log.info("CPCV paths CSV saved (%d rows across %d paths)", len(cpcv_df), len(best["paths"]))

    # 9. DSR computation on best-trial path Sharpes.
    sharpes_for_dsr = list(best["path_sharpe"].values())
    dsr_payload = deflated_sharpe_ratio(sharpes_for_dsr, n_trials=N_TRIALS, target_sr=0.0)
    log.info("DSR (best): %s", json.dumps(dsr_payload))

    # 10. PBO across the 50 trials.
    # Build (n_paths, n_variants) matrix of path-level ICs.
    path_ids = sorted({p for r in results for p in r["path_ic"].keys()})
    if path_ids:
        M = np.full((len(path_ids), len(results)), np.nan)
        for j, r in enumerate(results):
            for i, pid in enumerate(path_ids):
                M[i, j] = r["path_ic"].get(pid, np.nan)
        pbo = probability_of_backtest_overfitting(M)
    else:
        pbo = {"pbo": float("nan")}
    log.info("PBO: %s", json.dumps(pbo))

    # 11. Synthetic-null test (cheap version: 30 permutations to keep runtime sane).
    log.info("Running synthetic-null (30 permutations)")
    null = run_synthetic_null(data, features, cv, best["params"], n_runs=30)
    log.info("Null IC p95=%.4f | observed IC=%.4f", null["null_ic_p95"], best["mean_path_ic"])

    # 12. Feature importance and SHAP.
    fi = pd.DataFrame({
        "feature": features,
        "importance_gain": final_model.booster_.feature_importance(importance_type="gain"),
        "importance_split": final_model.booster_.feature_importance(importance_type="split"),
    }).sort_values("importance_gain", ascending=False).reset_index(drop=True)
    fi.to_csv(OUT_DIR / "pilot_3_candidate_7069_feature_importance.csv", index=False)
    top10 = fi.head(10)
    log.info("Top-10 features by gain:\n%s", top10.to_string(index=False))

    # Plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 6))
    plt.barh(top10["feature"][::-1], top10["importance_gain"][::-1])
    plt.title(f"Pilot 3 — Candidate 7069 — Top-20 Feature Importance (gain)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "pilot_3_candidate_7069_feature_importance.png", dpi=120)
    plt.close()

    # SHAP — small subsample to keep runtime tight.
    try:
        import shap
        sample_idx = np.random.RandomState(SEED).choice(len(X), size=min(300, len(X)), replace=False)
        explainer = shap.TreeExplainer(final_model)
        shap_vals = explainer.shap_values(X[sample_idx])
        if isinstance(shap_vals, list):  # binary classifier returns [class0, class1]
            shap_vals = shap_vals[1] if len(shap_vals) > 1 else shap_vals[0]
        plt.figure()
        shap.summary_plot(shap_vals, pd.DataFrame(X[sample_idx], columns=features), show=False, max_display=20)
        plt.tight_layout()
        plt.savefig(OUT_DIR / "pilot_3_candidate_7069_shap_summary.png", dpi=120, bbox_inches="tight")
        plt.close()
        log.info("SHAP summary saved.")
    except Exception as exc:
        log.exception("SHAP failed: %s", exc)

    # 13. Gates verdict.
    gates = compute_gates(best, dsr_payload, pbo, null)
    overall = "SHIP" if all(g["pass"] for g in gates.values()) else "NO-SHIP"
    log.info("Gate verdict: %s | %s", overall, json.dumps({k: v["pass"] for k, v in gates.items()}))

    # 14. Write results markdown.
    write_results_md(
        best=best,
        gates=gates,
        dsr=dsr_payload,
        pbo=pbo,
        null=null,
        overall=overall,
        top10=top10,
        results=results,
        data=data,
        wall_time=time.time() - t_start,
        n_features=len(features),
    )

    log.info("PILOT 3 CANDIDATE 7069 — DONE in %.1fs", time.time() - t_start)


def _save_partial(results: list[dict], out_dir: Path) -> None:
    rows = []
    for r in results:
        rows.append({
            "trial_idx": r["trial_idx"],
            "mean_auc": r["mean_auc"],
            "mean_path_ic": r["mean_path_ic"],
            "ir": r["ir"],
            "mean_sharpe": r["mean_sharpe"],
            "n_paths": r["n_paths"],
            "params": json.dumps(r["params"]),
        })
    pd.DataFrame(rows).to_csv(out_dir / "_partial_trials.csv", index=False)


def compute_gates(best: dict, dsr: dict, pbo: dict, null: dict) -> dict:
    """Apply the 5 AFML gates."""
    g = {}
    g["gate1_auc"] = {
        "value": best["mean_auc"],
        "threshold": 0.65,
        "pass": bool(np.isfinite(best["mean_auc"]) and best["mean_auc"] >= 0.65),
    }
    g["gate2_path_ic"] = {
        "value": best["mean_path_ic"],
        "threshold": 0.20,
        "pass": bool(np.isfinite(best["mean_path_ic"]) and best["mean_path_ic"] >= 0.20),
    }
    g["gate3_ir"] = {
        "value": best["ir"],
        "threshold": 1.5,
        "pass": bool(np.isfinite(best["ir"]) and best["ir"] >= 1.5),
    }
    g["gate4_sharpe"] = {
        "value": best["mean_sharpe"],
        "threshold_abs": 1.0,
        "threshold_baseline": PILOT_1_BASELINE,
        "pass": bool(
            np.isfinite(best["mean_sharpe"])
            and best["mean_sharpe"] >= 1.0
            and best["mean_sharpe"] > PILOT_1_BASELINE
        ),
    }
    null_pass = bool(
        np.isfinite(best["mean_path_ic"])
        and np.isfinite(null["null_ic_p95"])
        and best["mean_path_ic"] > null["null_ic_p95"]
    )
    pbo_val = pbo.get("pbo", float("nan"))
    pbo_pass = bool(np.isfinite(pbo_val) and pbo_val <= 0.50)
    dsr_val = dsr.get("deflated_sharpe", float("nan"))
    dsr_pass = bool(np.isfinite(dsr_val) and dsr_val >= 0.95)
    g["gate5_dsr"] = {
        "dsr": dsr_val,
        "null_p95": null["null_ic_p95"],
        "observed_ic": best["mean_path_ic"],
        "pbo": pbo_val,
        "dsr_pass": dsr_pass,
        "null_pass": null_pass,
        "pbo_pass": pbo_pass,
        "pass": bool(dsr_pass and null_pass and pbo_pass),
    }
    return g


def write_results_md(
    *,
    best: dict,
    gates: dict,
    dsr: dict,
    pbo: dict,
    null: dict,
    overall: str,
    top10: pd.DataFrame,
    results: list[dict],
    data: pd.DataFrame,
    wall_time: float,
    n_features: int,
) -> None:
    md_path = SESSION_LOG_DIR / "PILOT_3_CANDIDATE_7069_RESULTS_2026_05_12.md"
    rows = []
    for r in results:
        rows.append({
            "trial": r["trial_idx"],
            "auc": r["mean_auc"],
            "path_ic": r["mean_path_ic"],
            "ir": r["ir"],
            "sharpe": r["mean_sharpe"],
            "n_paths": r["n_paths"],
        })
    summary_df = pd.DataFrame(rows).sort_values("path_ic", ascending=False)

    lines = []
    lines.append(f"# Pilot 3 LGBM — Candidate 3 (combo_id 7069) — Results")
    lines.append("")
    lines.append(f"**Date:** 2026-05-12  ")
    lines.append(f"**Run timestamp:** {TS}  ")
    lines.append(f"**Wall time:** {wall_time:.1f} s ({wall_time/60:.1f} min)  ")
    lines.append(f"**Overall verdict:** **{overall}**  ")
    lines.append("")
    lines.append("## Configuration")
    lines.append("")
    lines.append("| Item | Value |")
    lines.append("|---|---|")
    lines.append(f"| combo_id | 7069 |")
    lines.append(f"| instrument | long_call |")
    lines.append(f"| target_delta | 0.50 |")
    lines.append(f"| target_dte | 30 |")
    lines.append(f"| K (squeeze_lookback) | 20 |")
    lines.append(f"| sqz_min_dots | 3 |")
    lines.append(f"| histogram_states | (0, 2) |")
    lines.append(f"| vertical_days | 30 |")
    lines.append(f"| profit_atr_mult | 2.0 |")
    lines.append(f"| stop_close_days | 2 |")
    lines.append(f"| n_trades | {len(data)} |")
    lines.append(f"| date range | {data['entry_date'].min().date()} .. {data['entry_date'].max().date()} |")
    lines.append(f"| class balance (win) | {(data['y_class']==1).mean():.3f} |")
    lines.append(f"| feature pool size | {n_features} |")
    lines.append(f"| LGBM trials | {N_TRIALS} |")
    lines.append(f"| CPCV n_splits | {N_SPLITS} |")
    lines.append(f"| CPCV test_groups | {TEST_GROUPS} |")
    lines.append(f"| CPCV embargo_pct | {EMBARGO_PCT} (~5 trading days) |")
    lines.append(f"| CPCV paths | {cpcv_paths(N_SPLITS, TEST_GROUPS)} |")
    lines.append("")

    lines.append("## AFML 5-Gate Verdict")
    lines.append("")
    lines.append("| Gate | Metric | Value | Threshold | Pass |")
    lines.append("|---|---|---|---|:---:|")
    lines.append(f"| 1 | Mean AUC (CPCV folds) | {gates['gate1_auc']['value']:.4f} | ≥ 0.65 | {'PASS' if gates['gate1_auc']['pass'] else 'FAIL'} |")
    lines.append(f"| 2 | Mean Path-IC | {gates['gate2_path_ic']['value']:.4f} | ≥ 0.20 | {'PASS' if gates['gate2_path_ic']['pass'] else 'FAIL'} |")
    lines.append(f"| 3 | IR (paths) | {gates['gate3_ir']['value']:.4f} | ≥ 1.5 | {'PASS' if gates['gate3_ir']['pass'] else 'FAIL'} |")
    lines.append(f"| 4 | Sharpe (paths, annualized) | {gates['gate4_sharpe']['value']:.4f} | ≥ 1.0 AND > {PILOT_1_BASELINE} | {'PASS' if gates['gate4_sharpe']['pass'] else 'FAIL'} |")
    g5 = gates["gate5_dsr"]
    lines.append(f"| 5a | DSR | {g5['dsr']:.4f} | ≥ 0.95 | {'PASS' if g5['dsr_pass'] else 'FAIL'} |")
    lines.append(f"| 5b | Path-IC vs null p95 | obs={g5['observed_ic']:.4f} null={g5['null_p95']:.4f} | obs > null_p95 | {'PASS' if g5['null_pass'] else 'FAIL'} |")
    lines.append(f"| 5c | PBO | {g5['pbo']:.4f} | ≤ 0.50 | {'PASS' if g5['pbo_pass'] else 'FAIL'} |")
    lines.append("")
    lines.append(f"**Overall (all 5): {overall}**")
    lines.append("")

    lines.append("## Best Trial")
    lines.append("")
    lines.append(f"- trial_idx = **{best['trial_idx']}**")
    lines.append(f"- params = `{json.dumps(best['params'])}`")
    lines.append("")

    lines.append("## Top-10 Features (LightGBM gain importance, refit on full data)")
    lines.append("")
    lines.append("| Rank | Feature | Gain | Splits |")
    lines.append("|---:|---|---:|---:|")
    for i, row in top10.iterrows():
        lines.append(f"| {i+1} | `{row['feature']}` | {row['importance_gain']:.1f} | {int(row['importance_split'])} |")
    lines.append("")

    lines.append("## Trial Summary (top-10 by Path-IC)")
    lines.append("")
    lines.append("| trial | AUC | Path-IC | IR | Sharpe | n_paths |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for _, r in summary_df.head(10).iterrows():
        lines.append(f"| {int(r['trial'])} | {r['auc']:.3f} | {r['path_ic']:.3f} | {r['ir']:.3f} | {r['sharpe']:.3f} | {int(r['n_paths'])} |")
    lines.append("")

    lines.append("## DSR / PBO / Synthetic Null")
    lines.append("")
    lines.append("| Quantity | Value |")
    lines.append("|---|---:|")
    lines.append(f"| DSR (P[best SR > 0] deflated) | {dsr['deflated_sharpe']:.4f} |")
    lines.append(f"| SR observed (best path Sharpe) | {dsr['sr_observed']:.4f} |")
    lines.append(f"| SR0 (deflated threshold) | {dsr['sr0']:.4f} |")
    lines.append(f"| n_trials (DSR input) | {int(dsr['n_trials'])} |")
    lines.append(f"| PBO | {pbo.get('pbo', float('nan')):.4f} |")
    lines.append(f"| PBO n_combinations | {int(pbo.get('n_combinations', 0))} |")
    lines.append(f"| Synthetic null permutations | {null['n_runs']} |")
    lines.append(f"| Null IC mean | {null['null_ic_mean']:.4f} |")
    lines.append(f"| Null IC std | {null['null_ic_std']:.4f} |")
    lines.append(f"| Null IC p95 | {null['null_ic_p95']:.4f} |")
    lines.append(f"| Observed Path-IC | {best['mean_path_ic']:.4f} |")
    lines.append("")

    lines.append("## Artifacts")
    lines.append("")
    lines.append("| File | Path |")
    lines.append("|---|---|")
    lines.append(f"| Results MD (this file) | `{md_path}` |")
    lines.append(f"| Run log | `{LOG_PATH}` |")
    lines.append(f"| LGBM model pickle | `{OUT_DIR}/pilot_3_candidate_7069_lgbm_model.pkl` |")
    lines.append(f"| CPCV paths CSV | `{OUT_DIR}/pilot_3_candidate_7069_cpcv_paths.csv` |")
    lines.append(f"| Feature importance PNG | `{OUT_DIR}/pilot_3_candidate_7069_feature_importance.png` |")
    lines.append(f"| Feature importance CSV | `{OUT_DIR}/pilot_3_candidate_7069_feature_importance.csv` |")
    lines.append(f"| SHAP summary PNG | `{OUT_DIR}/pilot_3_candidate_7069_shap_summary.png` |")
    lines.append(f"| Joined data parquet | `{OUT_DIR}/joined_data.parquet` |")
    lines.append(f"| Shared feature pool JSON | `{SHARED_DIR}/feature_pool.json` |")
    lines.append("")

    md_path.write_text("\n".join(lines))
    log.info("Wrote results markdown to %s", md_path)


if __name__ == "__main__":
    main()
