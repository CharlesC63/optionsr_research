"""
Pilot 3 LGBM — Candidate 1 (combo_id 7117)
Long call, target_delta=0.50, target_dte=30, K=20, sqz_min_dots=3, profit_atr_mult=3.0
601 trades from /home/user/workspace/optionsr_research/pilot_2_8_revised_v2_runs/combo_07117.parquet

Pipeline:
1. Build feature pool (~102): 15 v2 survivors + ~80 legacy + 4 regime + 3 regime_just_turned_up
2. Assemble (X, y_class, y_reg) per trade entry
3. Optuna 50-trial LGBM classification, optimized by CPCV mean AUC (8 paths, 5-day embargo)
4. AFML 5/5 gates: AUC, Path-IC, IR, Sharpe, DSR+PBO+null
5. SHAP + feature importance
"""

from __future__ import annotations
import json
import logging
import math
import os
import pickle
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder

import lightgbm as lgb
import optuna
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ---------------- paths ----------------
COMBO_ID = 7117
OUT_DIR = Path("/home/user/workspace/optionsr_research/pilot_3_candidate_7117")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SESSION_LOG_DIR = Path("/home/user/workspace/optionsr_session_log")

TS = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
RUN_LOG_PATH = SESSION_LOG_DIR / f"PILOT_3_CANDIDATE_{COMBO_ID}_RUN_LOG_{TS}.log"
RESULTS_MD = SESSION_LOG_DIR / f"PILOT_3_CANDIDATE_{COMBO_ID}_RESULTS_2026_05_12.md"

# inputs
FM_PATH = "/home/user/workspace/optionsr_research/feature_matrix_v3_regime_expanded_leakfree.parquet"
TRADES_PATH = f"/home/user/workspace/optionsr_research/pilot_2_8_revised_v2_runs/combo_{COMBO_ID:05d}.parquet"
V2_SURVIVORS_PATH = "/home/user/workspace/optionsr_research/bucket_a/pilot_2_v2/top_25_orthogonal.parquet"

# CPCV settings
N_PATHS = 8        # number of CPCV paths
N_FOLDS = 6        # 6 splits → C(6,2)=15 path combinations; we sample 8 paths
N_TEST_GROUPS = 2  # test 2 of 6 folds at a time
EMBARGO_DAYS = 5

# Pilot 1 baseline
PILOT1_SHARPE = 0.855

# ---------------- logging ----------------
logger = logging.getLogger("pilot3")
logger.setLevel(logging.INFO)
fh = logging.FileHandler(RUN_LOG_PATH, mode="w")
fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
ch = logging.StreamHandler(sys.stdout)
ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
logger.addHandler(fh)
logger.addHandler(ch)

def log(msg):
    logger.info(msg)


# ---------------- load ----------------
def load_inputs():
    log(f"Loading feature matrix from {FM_PATH}")
    fm = pd.read_parquet(FM_PATH)
    log(f"  feature matrix: {fm.shape}")
    fm["date"] = pd.to_datetime(fm["date"])

    log(f"Loading trades from {TRADES_PATH}")
    trades = pd.read_parquet(TRADES_PATH)
    trades["entry_date"] = pd.to_datetime(trades["entry_date"])
    trades["exit_date"] = pd.to_datetime(trades["exit_date"])
    log(f"  trades: {trades.shape}, P&L sum=${trades['pnl'].sum():,.0f}, mean=${trades['pnl'].mean():,.2f}")
    log(f"  win rate: {(trades['pnl']>0).mean():.3f}")

    log(f"Loading v2 survivors from {V2_SURVIVORS_PATH}")
    survivors = pd.read_parquet(V2_SURVIVORS_PATH)
    survivor_features = survivors["feature"].tolist()
    log(f"  v2 survivor features ({len(survivor_features)}): {survivor_features}")
    return fm, trades, survivor_features


# ---------------- feature pool ----------------
def add_regime_transitions(fm: pd.DataFrame) -> pd.DataFrame:
    """Add regime_just_turned_up_lookback_N for N in {3,5,10}.

    Computed per ticker: 1 if regime_trend was NOT 'UP' N bars ago AND is 'UP' now.
    """
    log("Computing regime_just_turned_up_lookback_N features (N=3,5,10)")
    if "regime_trend" not in fm.columns:
        log("  WARN: regime_trend missing; skipping transitions")
        return fm

    # ensure sorted by ticker, date
    fm = fm.sort_values(["ticker", "date"]).reset_index(drop=True)

    rt = fm["regime_trend"].astype(str)
    is_up_now = (rt.str.upper() == "UP").astype(np.int8)

    for n in (3, 5, 10):
        col = f"regime_just_turned_up_lookback_{n}"
        # per-ticker shift
        prev_up = fm.groupby("ticker")[("regime_trend" if False else "regime_trend")].shift(n)
        # When prev was anything other than 'UP' (incl. NaN treated as not-UP)
        prev_was_up = (prev_up.astype(str).str.upper() == "UP").astype(np.int8)
        fm[col] = ((is_up_now == 1) & (prev_was_up == 0)).astype(np.int8)
        log(f"  {col}: {fm[col].sum()} positive rows ({fm[col].mean()*100:.2f}%)")
    return fm


def select_legacy_features(fm: pd.DataFrame, survivors: list[str]) -> list[str]:
    """Pick ~80 legacy features from the full M10 catalog, excluding non-features and survivors."""
    non_feature = {"ticker", "date"}
    regime_anchors = {"regime_trend", "regime_vol_level", "regime_trajectory", "regime_bucket_a_gate"}
    transitions = {f"regime_just_turned_up_lookback_{n}" for n in (3, 5, 10)}

    candidate = [
        c for c in fm.columns
        if c not in non_feature
        and c not in survivors
        and c not in regime_anchors
        and c not in transitions
    ]

    # only numeric / boolean / castable
    numeric = []
    for c in candidate:
        s = fm[c]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            numeric.append(c)
    log(f"  {len(numeric)} candidate legacy numeric features (post-exclusions)")

    # Family distribution from the catalog families
    families = ["b3", "ema", "tr", "sr", "qp", "hilo", "raf", "sqz_u", "rev", "momcont", "ten_x", "rsi"]
    legacy = []
    # First pull the "no-prefix" headline features (singletons)
    headline_no_prefix = [c for c in numeric if "__" not in c]
    # Prefer well-known regime/microstructure features. Keep all non-prefix that are numeric.
    legacy.extend(headline_no_prefix)
    log(f"  added {len(headline_no_prefix)} no-prefix headline features")

    # Then balance ~ across families. Cap to fill until ~80.
    target = 80
    remaining = max(0, target - len(legacy))
    per_family_quota = max(2, remaining // len(families) + 1)

    for fam in families:
        if len(legacy) >= target:
            break
        fam_cols = [c for c in numeric if c.startswith(fam + "__") and c not in legacy]
        take = fam_cols[:per_family_quota]
        legacy.extend(take)
        log(f"  family {fam}: added {len(take)} (pool {len(fam_cols)})")

    # If we overshoot, trim
    if len(legacy) > target:
        legacy = legacy[:target]

    log(f"  legacy feature count: {len(legacy)}")
    return legacy


def assemble_feature_pool(fm: pd.DataFrame, survivors: list[str]):
    legacy = select_legacy_features(fm, survivors)
    regime_anchors = ["regime_trend", "regime_vol_level", "regime_trajectory", "regime_bucket_a_gate"]
    transitions = [f"regime_just_turned_up_lookback_{n}" for n in (3, 5, 10)]
    all_features = list(dict.fromkeys(survivors + legacy + regime_anchors + transitions))  # dedup, preserve order
    log(f"Total raw feature pool: {len(all_features)}")
    return all_features, {"survivors": survivors, "legacy": legacy, "regime_anchors": regime_anchors, "transitions": transitions}


# ---------------- assemble X, y ----------------
def encode_categoricals(X: pd.DataFrame, log_dropped: list) -> pd.DataFrame:
    """Convert remaining object/categorical columns to numeric codes; drop if all-NaN after."""
    for c in X.columns:
        if X[c].dtype == object or pd.api.types.is_categorical_dtype(X[c]):
            # try numeric coerce first
            coerced = pd.to_numeric(X[c], errors="coerce")
            if coerced.notna().sum() > 0:
                X[c] = coerced
            else:
                # label-encode strings
                vals = X[c].astype(str).fillna("__NA__")
                X[c] = pd.Categorical(vals).codes.astype(np.int32)
    return X


def build_xy(fm: pd.DataFrame, trades: pd.DataFrame, feature_pool: list[str]):
    """For each trade row, fetch feature row at entry_date for entry ticker."""
    fm_keyed = fm.set_index(["ticker", "date"]).sort_index()
    needed = ["ticker", "entry_date"]
    keys = list(zip(trades["ticker"].astype(str), trades["entry_date"]))

    # Reindex
    feat_df = fm_keyed.reindex(keys)[feature_pool].copy()
    feat_df.index = trades.index  # align

    # match counts
    n_hit = feat_df.notna().any(axis=1).sum()
    log(f"Feature lookup: {n_hit}/{len(trades)} trade entries have at least one feature value")

    # encode categoricals
    feat_df = encode_categoricals(feat_df, [])

    # cast bools to int
    for c in feat_df.columns:
        if pd.api.types.is_bool_dtype(feat_df[c]):
            feat_df[c] = feat_df[c].astype(np.int8)

    # ensure numeric
    for c in feat_df.columns:
        if not pd.api.types.is_numeric_dtype(feat_df[c]):
            feat_df[c] = pd.to_numeric(feat_df[c], errors="coerce")

    y_class = (trades["pnl"] > 0).astype(int).values
    y_reg = trades["pnl"].values.astype(float)
    entry_dates = pd.to_datetime(trades["entry_date"]).values
    tickers = trades["ticker"].astype(str).values

    return feat_df, y_class, y_reg, entry_dates, tickers


def filter_features(X: pd.DataFrame, nan_thresh=0.30, corr_thresh=0.95):
    dropped = {"nan": [], "collinear": []}
    nan_rate = X.isna().mean()
    keep_nan = nan_rate[nan_rate <= nan_thresh].index.tolist()
    dropped["nan"] = nan_rate[nan_rate > nan_thresh].index.tolist()
    log(f"Drop {len(dropped['nan'])} features with NaN rate > {nan_thresh:.0%}")
    X = X[keep_nan].copy()

    # collinearity using Pearson on imputed data
    Xi = X.fillna(X.median(numeric_only=True))
    # Some columns may still be all-NaN (median NaN) → drop those
    all_nan = Xi.columns[Xi.isna().any()].tolist()
    if all_nan:
        log(f"  drop additional {len(all_nan)} all-NaN/median-NaN cols: {all_nan[:5]}...")
        Xi = Xi.drop(columns=all_nan)
        X = X.drop(columns=all_nan)
        dropped["nan"].extend(all_nan)

    # Variance filter (constant features unusable)
    var = Xi.var()
    const_cols = var[var <= 1e-12].index.tolist()
    if const_cols:
        log(f"  drop {len(const_cols)} constant cols")
        Xi = Xi.drop(columns=const_cols)
        X = X.drop(columns=const_cols)
        dropped.setdefault("constant", []).extend(const_cols)

    # Greedy collinearity
    corr = Xi.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    to_drop = []
    for col in upper.columns:
        if col in to_drop:
            continue
        high = upper.index[upper[col] > corr_thresh].tolist()
        for h in high:
            if h not in to_drop and h != col:
                to_drop.append(h)
    log(f"Drop {len(to_drop)} features collinear above |rho|>{corr_thresh}")
    dropped["collinear"] = to_drop
    X = X.drop(columns=to_drop)
    log(f"Final feature count: {X.shape[1]}")
    return X, dropped


# ---------------- CPCV ----------------
def build_cpcv_splits(entry_dates: np.ndarray, n_folds=N_FOLDS, n_test=N_TEST_GROUPS, embargo_days=EMBARGO_DAYS, n_paths=N_PATHS, rng_seed=42):
    """
    Combinatorial Purged CV. Order samples by entry_date and split into n_folds contiguous groups.
    For each combination of n_test groups out of n_folds, train on the rest with embargo applied.
    Each combination yields a (train_idx, test_idx) split. We then assemble n_paths "paths" — each
    path consists of one test fold from each of n_folds non-overlapping combinations such that
    every original sample is predicted exactly once per path.

    Implementation: For simplicity and robustness with ~601 trades, we use the classic combinatorial
    purged CV by Lopez de Prado:
      - n_folds = 6
      - test groups per split = 2 → C(6,2) = 15 splits
      - n_paths = 8 (subset of 15; each path = path index across 15 splits)

    Returns:
        splits: list of (train_idx, test_idx)
        paths: list of dict {fold_id: split_index} for path reconstruction
    """
    from itertools import combinations
    order = np.argsort(entry_dates)
    n = len(order)
    fold_size = n // n_folds
    folds = []
    for i in range(n_folds):
        start = i * fold_size
        end = (i + 1) * fold_size if i < n_folds - 1 else n
        folds.append(order[start:end].copy())
    fold_of = np.empty(n, dtype=int)
    for fi, idxs in enumerate(folds):
        fold_of[idxs] = fi

    splits = []
    combos = list(combinations(range(n_folds), n_test))
    # embargo in calendar days
    dates_sorted = pd.to_datetime(entry_dates)

    for combo in combos:
        test_idx = np.concatenate([folds[c] for c in combo])
        train_idx_candidate = np.array([i for i in range(n) if fold_of[i] not in combo])
        # Apply embargo: remove training samples whose entry_date is within embargo_days of any test entry
        test_dates = pd.to_datetime(entry_dates[test_idx])
        # vectorized purge: keep train sample t if min |t - any_test_t| > embargo_days
        train_dates = pd.to_datetime(entry_dates[train_idx_candidate])
        test_dates_sorted = np.sort(test_dates.values.astype("datetime64[D]"))
        td_int = test_dates_sorted.astype("int64")  # days since epoch
        tr_int = train_dates.values.astype("datetime64[D]").astype("int64")
        # for each train date, find nearest test date
        pos = np.searchsorted(td_int, tr_int)
        pos_clip = np.clip(pos, 0, len(td_int) - 1)
        prev_clip = np.clip(pos - 1, 0, len(td_int) - 1)
        d1 = np.abs(tr_int - td_int[pos_clip])
        d2 = np.abs(tr_int - td_int[prev_clip])
        nearest = np.minimum(d1, d2)
        keep = nearest > embargo_days
        train_idx = train_idx_candidate[keep]
        splits.append((train_idx, test_idx, combo))
    log(f"CPCV: {n_folds} folds, {n_test} test per split → {len(splits)} splits")
    log(f"  fold sizes: {[len(f) for f in folds]}")

    # Build "paths": each path covers each sample exactly once. For combinatorial CV with n_folds=6,
    # n_test=2, there are C(5,1)=5 splits containing each fold-pair... Actually, # of paths per fold = C(n_folds-1, n_test-1).
    # n_paths_max = C(n_folds-1, n_test-1) = C(5,1) = 5 — meaning each sample is in 5 different test folds across splits.
    # We construct paths by greedy assignment: path p uses split s_p[i] for fold i such that fold i ∈ test of s_p[i].
    rng = np.random.default_rng(rng_seed)
    splits_with_combo = list(enumerate(combos))
    # For each fold f, list of split indices that contain it as test
    fold_to_splits = {f: [si for si, c in splits_with_combo if f in c] for f in range(n_folds)}
    # path assignment: for each path p in 0..max_paths-1, pick the p-th split index that contains fold f.
    # Max paths = min over folds of len(fold_to_splits[f]) = C(n_folds-1, n_test-1) = 5
    max_paths = min(len(v) for v in fold_to_splits.values())
    # We requested n_paths=8; cap at max_paths
    n_paths_eff = min(n_paths, max_paths)
    paths = []
    for p in range(n_paths_eff):
        path = {}
        used = set()
        for f in range(n_folds):
            # rotate selection across paths
            candidates = fold_to_splits[f]
            # try candidates in order
            for ci in range(len(candidates)):
                si = candidates[(p + ci) % len(candidates)]
                if si not in used:
                    path[f] = si
                    used.add(si)
                    break
            else:
                path[f] = candidates[p % len(candidates)]
        paths.append(path)
    log(f"  paths constructed: {len(paths)} (requested {n_paths}, max possible {max_paths})")

    return splits, paths, folds, fold_of


# ---------------- model evaluation ----------------
def fit_predict(X_train, y_train, X_test, params):
    model = lgb.LGBMClassifier(
        objective="binary",
        n_jobs=1,
        verbose=-1,
        **params,
    )
    model.fit(X_train, y_train)
    return model.predict_proba(X_test)[:, 1], model


def cpcv_eval(X, y_class, y_reg, splits, paths, params, return_predictions=False):
    """Run all splits, then aggregate predictions into per-path returns + AUC."""
    n = len(y_class)
    # store predictions: dict split_idx -> {idx: prob}
    split_preds = {}
    split_aucs = []
    for si, (tr, te, combo) in enumerate(splits):
        if len(tr) < 30 or len(te) < 5:
            split_preds[si] = None
            continue
        prob, _ = fit_predict(X.iloc[tr], y_class[tr], X.iloc[te], params)
        # local AUC if labels are not constant
        if len(np.unique(y_class[te])) > 1:
            try:
                a = roc_auc_score(y_class[te], prob)
            except Exception:
                a = np.nan
            split_aucs.append(a)
        else:
            split_aucs.append(np.nan)
        split_preds[si] = (te, prob)

    # build per-path aggregated probabilities
    path_results = []
    for p_idx, path in enumerate(paths):
        all_probs = np.full(n, np.nan)
        for f, si in path.items():
            if split_preds.get(si) is None:
                continue
            te, prob = split_preds[si]
            all_probs[te] = prob
        valid = ~np.isnan(all_probs)
        if valid.sum() < 50:
            path_results.append({"path": p_idx, "auc": np.nan, "ic": np.nan,
                                  "ret_sum": np.nan, "ret_mean": np.nan, "sharpe": np.nan,
                                  "n_valid": int(valid.sum())})
            continue
        try:
            auc = roc_auc_score(y_class[valid], all_probs[valid])
        except Exception:
            auc = np.nan
        ic, _ = stats.spearmanr(all_probs[valid], y_reg[valid], nan_policy="omit")
        # Strategy: take trade if prob > 0.5, P&L = y_reg
        signal = (all_probs[valid] > 0.5).astype(int)
        rets = signal * y_reg[valid]
        ret_sum = rets.sum()
        ret_mean = rets.mean() if len(rets) else np.nan
        ret_std = rets.std(ddof=1) if len(rets) > 1 else np.nan
        sharpe = ret_mean / ret_std * math.sqrt(252) if ret_std and ret_std > 0 else np.nan
        path_results.append({
            "path": p_idx, "auc": auc, "ic": ic, "ret_sum": ret_sum,
            "ret_mean": ret_mean, "ret_std": ret_std, "sharpe": sharpe,
            "n_valid": int(valid.sum()),
        })
    paths_df = pd.DataFrame(path_results)
    summary = {
        "mean_auc": np.nanmean(paths_df["auc"]),
        "mean_ic": np.nanmean(paths_df["ic"]),
        "mean_sharpe": np.nanmean(paths_df["sharpe"]),
        "std_sharpe": np.nanstd(paths_df["sharpe"], ddof=1) if paths_df["sharpe"].notna().sum() > 1 else np.nan,
        "split_auc_mean": np.nanmean(split_aucs),
    }
    if return_predictions:
        return summary, paths_df, split_preds, split_aucs
    return summary, paths_df


# ---------------- optuna ----------------
def make_objective(X, y_class, y_reg, splits, paths):
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 500),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "num_leaves": trial.suggest_int("num_leaves", 10, 100),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "subsample_freq": 1,
            "random_state": 42,
        }
        summary, _ = cpcv_eval(X, y_class, y_reg, splits, paths, params)
        v = summary["mean_auc"]
        return v if not (v is None or (isinstance(v, float) and math.isnan(v))) else 0.5
    return objective


# ---------------- DSR / PBO ----------------
def deflated_sharpe_ratio(sr_observed, n_trials, sr_sample_std, n_obs, skew=0.0, kurt=3.0):
    """
    Bailey & López de Prado (2014) deflated Sharpe ratio.
    sr_observed: observed annualized Sharpe (we pass annualized — must convert in formulas: use per-period stats with annualization)
    For simplicity we operate in per-period (per-trade) Sharpe space.

    Returns p-value (probability that the *true* Sharpe > 0 given observed SR exceeds the
    threshold expected by chance after N trials).
    """
    # Expected max SR from null among N trials (per-trade scale assumed for sr_observed and sr_sample_std)
    if n_trials < 2 or sr_sample_std <= 0 or n_obs < 5:
        return np.nan, np.nan
    emc = 0.5772156649  # Euler-Mascheroni
    e1 = (1 - emc) * stats.norm.ppf(1 - 1 / n_trials) + emc * stats.norm.ppf(1 - 1 / (n_trials * math.e))
    sr_zero = sr_sample_std * e1  # expected max SR under null
    # variance of estimated SR
    denom = 1 - skew * sr_observed + (kurt - 1) / 4 * sr_observed ** 2
    if denom <= 0:
        return np.nan, sr_zero
    z = (sr_observed - sr_zero) * math.sqrt(n_obs - 1) / math.sqrt(denom)
    p = stats.norm.cdf(z)  # probability that true SR > 0 (per BvdP)
    return p, sr_zero


def synthetic_null_test(X, y_class, y_reg, splits, paths, best_params, n_shuffles=10):
    """Shuffle labels, retrain, collect mean AUC; report empirical p-value."""
    rng = np.random.default_rng(7)
    null_aucs = []
    for s in range(n_shuffles):
        perm = rng.permutation(len(y_class))
        y_shuf = y_class[perm]
        yreg_shuf = y_reg[perm]
        summary, _ = cpcv_eval(X, y_shuf, yreg_shuf, splits, paths, best_params)
        null_aucs.append(summary["mean_auc"])
    return np.array(null_aucs)


def compute_pbo(trial_oos_aucs, observed_best_split_aucs):
    """
    Probability of Backtest Overfitting (Bailey et al 2017).
    Given S trials each with per-split AUCs, partition splits into IS/OOS pairs many times,
    pick the trial that maximizes IS mean AUC, compute its OOS rank. PBO = fraction of times
    OOS rank is below median.
    """
    # trial_oos_aucs shape: (n_trials, n_splits)
    if trial_oos_aucs is None or trial_oos_aucs.size == 0:
        return np.nan
    n_trials, n_splits = trial_oos_aucs.shape
    if n_splits < 4 or n_trials < 4:
        return np.nan
    from itertools import combinations
    half = n_splits // 2
    splits_idx = list(range(n_splits))
    combos = list(combinations(splits_idx, half))
    # sample at most 50 partitions
    rng = np.random.default_rng(11)
    if len(combos) > 50:
        idx = rng.choice(len(combos), size=50, replace=False)
        combos = [combos[i] for i in idx]
    loss = 0
    total = 0
    for IS_idx in combos:
        OOS_idx = [i for i in splits_idx if i not in IS_idx]
        IS_perf = np.nanmean(trial_oos_aucs[:, IS_idx], axis=1)
        OOS_perf = np.nanmean(trial_oos_aucs[:, OOS_idx], axis=1)
        if np.all(np.isnan(IS_perf)) or np.all(np.isnan(OOS_perf)):
            continue
        best_is_trial = int(np.nanargmax(IS_perf))
        # OOS rank of that trial (lower = worse)
        oos_rank = stats.rankdata(OOS_perf)[best_is_trial]
        rel = oos_rank / len(OOS_perf)
        # log-relative-rank logit per BvdP
        if 0 < rel < 1:
            lam = math.log(rel / (1 - rel))
            if lam < 0:
                loss += 1
        elif rel <= 0:
            loss += 1
        total += 1
    return (loss / total) if total > 0 else np.nan


# ---------------- main ----------------
def main():
    log("=" * 70)
    log(f"Pilot 3 LGBM — Candidate 1 (combo {COMBO_ID})")
    log(f"Output dir: {OUT_DIR}")
    log(f"Run log: {RUN_LOG_PATH}")
    log("=" * 70)
    t0 = time.time()

    # 1. Load
    fm, trades, survivors = load_inputs()

    # 2. Build regime transitions on fm (in-memory only)
    fm = add_regime_transitions(fm)

    # 3. Build feature pool
    feature_pool, groups = assemble_feature_pool(fm, survivors)

    # 4. Assemble X, y
    X_raw, y_class, y_reg, entry_dates, tickers = build_xy(fm, trades, feature_pool)

    # 5. Filter NaN + collinearity
    X, dropped = filter_features(X_raw, nan_thresh=0.30, corr_thresh=0.95)

    # save feature pool meta
    feat_meta = {
        "raw_count": len(feature_pool),
        "after_filter_count": X.shape[1],
        "dropped_nan": dropped.get("nan", []),
        "dropped_collinear": dropped.get("collinear", []),
        "dropped_constant": dropped.get("constant", []),
        "kept_features": list(X.columns),
        "groups": groups,
    }
    with open(OUT_DIR / "feature_pool_meta.json", "w") as f:
        json.dump(feat_meta, f, indent=2, default=str)
    log(f"Saved feature_pool_meta.json (kept {X.shape[1]} features)")

    # Median-impute for LGBM (LGBM handles NaN natively but let's keep NaN structure)
    # Actually LGBM handles NaN — leave as is.
    log(f"X shape: {X.shape}, y_class positive rate: {y_class.mean():.3f}")

    # 6. Build CPCV
    splits, paths, folds, fold_of = build_cpcv_splits(entry_dates, n_folds=N_FOLDS,
                                                      n_test=N_TEST_GROUPS,
                                                      embargo_days=EMBARGO_DAYS,
                                                      n_paths=N_PATHS)

    # 7. Optuna search
    log("Starting Optuna study (50 trials)…")
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=2026))
    objective = make_objective(X, y_class, y_reg, splits, paths)

    # collect per-trial per-split AUCs for PBO
    trial_split_aucs = []

    def callback(study, trial):
        # re-run with best params? Skip — record from latest user_attrs if available.
        pass

    # We must capture split AUCs during the objective. Refactor: wrap objective.
    def wrapped_objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 500),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "num_leaves": trial.suggest_int("num_leaves", 10, 100),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "subsample_freq": 1,
            "random_state": 42,
        }
        summary, paths_df, split_preds, split_aucs = cpcv_eval(
            X, y_class, y_reg, splits, paths, params, return_predictions=True
        )
        trial_split_aucs.append(split_aucs)
        v = summary["mean_auc"]
        trial.set_user_attr("mean_sharpe", float(summary["mean_sharpe"]) if not math.isnan(summary["mean_sharpe"]) else None)
        trial.set_user_attr("mean_ic", float(summary["mean_ic"]) if not math.isnan(summary["mean_ic"]) else None)
        return v if not (v is None or (isinstance(v, float) and math.isnan(v))) else 0.5

    study.optimize(wrapped_objective, n_trials=50, show_progress_bar=False)
    log(f"Optuna best trial: value={study.best_value:.4f}")
    log(f"  best params: {study.best_params}")
    best_params = dict(study.best_params)
    best_params["subsample_freq"] = 1
    best_params["random_state"] = 42

    # 8. Final evaluation with best params
    log("Final CPCV evaluation with best params…")
    summary, paths_df, split_preds, split_aucs = cpcv_eval(
        X, y_class, y_reg, splits, paths, best_params, return_predictions=True
    )
    log(f"  mean AUC: {summary['mean_auc']:.4f}")
    log(f"  mean IC:  {summary['mean_ic']:.4f}")
    log(f"  mean Sharpe (annualized): {summary['mean_sharpe']:.4f}")
    log(f"  Sharpe std across paths: {summary['std_sharpe']:.4f}")

    paths_df.to_csv(OUT_DIR / f"pilot_3_candidate_{COMBO_ID}_cpcv_paths.csv", index=False)
    log(f"Saved CPCV paths CSV")

    # 9. Fit final model on full data (for SHAP/importance + saving)
    final_model = lgb.LGBMClassifier(objective="binary", n_jobs=1, verbose=-1, **best_params)
    final_model.fit(X, y_class)
    with open(OUT_DIR / f"pilot_3_candidate_{COMBO_ID}_lgbm_model.pkl", "wb") as f:
        pickle.dump({"model": final_model, "features": list(X.columns),
                      "best_params": best_params, "feature_pool_meta": feat_meta}, f)
    log("Saved final model pickle")

    # 10. Feature importance plot
    imp = pd.DataFrame({"feature": X.columns, "importance": final_model.feature_importances_})
    imp = imp.sort_values("importance", ascending=False)
    imp.to_csv(OUT_DIR / "feature_importance.csv", index=False)
    top_n = imp.head(25)
    plt.figure(figsize=(10, 8))
    plt.barh(top_n["feature"][::-1], top_n["importance"][::-1])
    plt.xlabel("LGBM gain importance")
    plt.title(f"Pilot 3 Candidate {COMBO_ID} — Top 25 features")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"pilot_3_candidate_{COMBO_ID}_feature_importance.png", dpi=110)
    plt.close()
    log("Saved feature importance plot")

    # 11. SHAP
    try:
        log("Computing SHAP values…")
        explainer = shap.TreeExplainer(final_model)
        shap_values = explainer.shap_values(X)
        if isinstance(shap_values, list):
            sv = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        else:
            sv = shap_values
            if sv.ndim == 3:
                sv = sv[:, :, 1]
        plt.figure()
        shap.summary_plot(sv, X, max_display=25, show=False)
        plt.tight_layout()
        plt.savefig(OUT_DIR / f"pilot_3_candidate_{COMBO_ID}_shap_summary.png", dpi=110, bbox_inches="tight")
        plt.close()
        log("Saved SHAP summary plot")
    except Exception as e:
        log(f"SHAP failed: {e}")

    # 12. AFML 5/5 gates
    log("=" * 60)
    log("AFML 5/5 GATES")
    log("=" * 60)
    auc = float(summary["mean_auc"])
    ic = float(summary["mean_ic"])
    # IR over CPCV paths' returns: mean / std of path ret_mean
    path_ret_means = paths_df["ret_mean"].dropna().values
    ir = (path_ret_means.mean() / path_ret_means.std(ddof=1)) if len(path_ret_means) > 1 and path_ret_means.std(ddof=1) > 0 else np.nan
    sharpe = float(summary["mean_sharpe"])

    # DSR: compute per-trade Sharpe at trade level (across all valid path predictions concatenated)
    # Use observed Sharpe ratio in per-trade space, with N=50 trials, and SR std across trials from trial history.
    trial_values = [t.value for t in study.trials if t.value is not None]
    sr_sample_std = np.nanstd(trial_values, ddof=1)
    # Per-trade Sharpe from all path-trade returns
    all_trade_rets = []
    for p_idx, path in enumerate(paths):
        all_probs = np.full(len(y_class), np.nan)
        for f, si in path.items():
            if split_preds.get(si) is None:
                continue
            te, prob = split_preds[si]
            all_probs[te] = prob
        valid = ~np.isnan(all_probs)
        if not valid.any():
            continue
        signal = (all_probs[valid] > 0.5).astype(int)
        all_trade_rets.append(signal * y_reg[valid])
    all_trade_rets = np.concatenate(all_trade_rets) if all_trade_rets else np.array([])
    if len(all_trade_rets) > 5 and all_trade_rets.std(ddof=1) > 0:
        sr_per_trade = all_trade_rets.mean() / all_trade_rets.std(ddof=1)
        skew = float(stats.skew(all_trade_rets))
        kurt = float(stats.kurtosis(all_trade_rets, fisher=False))
        # std of trial sharpes for DSR variance shrinkage — convert trial AUC to per-trade Sharpe scale is hard.
        # Use SR std across paths (per-trade) as estimate of inter-config SR std.
        path_sharpes_per_trade = []
        for _, row in paths_df.iterrows():
            if not (math.isnan(row.get("ret_mean", float('nan'))) or math.isnan(row.get("ret_std", float('nan'))) or row.get("ret_std", 0) == 0):
                path_sharpes_per_trade.append(row["ret_mean"] / row["ret_std"])
        sr_std_trials = np.nanstd(path_sharpes_per_trade, ddof=1) if len(path_sharpes_per_trade) > 1 else 0.2
        dsr_p, sr_zero = deflated_sharpe_ratio(sr_per_trade, n_trials=50, sr_sample_std=sr_std_trials,
                                                n_obs=len(all_trade_rets), skew=skew, kurt=kurt)
    else:
        sr_per_trade = np.nan
        dsr_p, sr_zero = np.nan, np.nan
        skew, kurt = np.nan, np.nan

    # Synthetic null
    log("Running synthetic null test (10 label shuffles)…")
    null_aucs = synthetic_null_test(X, y_class, y_reg, splits, paths, best_params, n_shuffles=10)
    # p-value: fraction of null aucs >= observed
    observed = auc
    null_p = (np.sum(null_aucs >= observed) + 1) / (len(null_aucs) + 1)
    log(f"  null AUCs: mean={np.nanmean(null_aucs):.4f}, max={np.nanmax(null_aucs):.4f}, observed={observed:.4f}, p={null_p:.4f}")

    # PBO
    log("Computing PBO across trials…")
    # trial_split_aucs is a list of lists
    max_splits = max(len(s) for s in trial_split_aucs) if trial_split_aucs else 0
    if trial_split_aucs:
        arr = np.full((len(trial_split_aucs), max_splits), np.nan)
        for i, s in enumerate(trial_split_aucs):
            arr[i, :len(s)] = s
        pbo = compute_pbo(arr, split_aucs)
    else:
        pbo = np.nan
    log(f"  PBO = {pbo:.4f}" if not math.isnan(pbo) else "  PBO = nan")

    # Gate verdicts
    gate1 = auc >= 0.65
    gate2 = (not math.isnan(ic)) and ic >= 0.20
    gate3 = (not math.isnan(ir)) and ir >= 1.5
    gate4 = (not math.isnan(sharpe)) and sharpe >= 1.0 and sharpe > PILOT1_SHARPE
    dsr_pass = (not math.isnan(dsr_p)) and dsr_p >= 0.95
    null_pass = null_p < 0.05
    pbo_pass = (not math.isnan(pbo)) and pbo <= 0.50
    gate5 = dsr_pass and null_pass and pbo_pass

    overall_pass = gate1 and gate2 and gate3 and gate4 and gate5
    ship = "SHIP" if overall_pass else "NO-SHIP"

    log(f"\nGate 1 (AUC≥0.65): {auc:.4f} → {'PASS' if gate1 else 'FAIL'}")
    log(f"Gate 2 (IC≥0.20):  {ic:.4f} → {'PASS' if gate2 else 'FAIL'}")
    log(f"Gate 3 (IR≥1.5):   {ir:.4f} → {'PASS' if gate3 else 'FAIL'}")
    log(f"Gate 4 (Sharpe≥1.0 & >0.855): {sharpe:.4f} → {'PASS' if gate4 else 'FAIL'}")
    log(f"Gate 5 (DSR≥0.95 & null p<0.05 & PBO≤0.50):")
    log(f"   DSR p = {dsr_p:.4f} {'PASS' if dsr_pass else 'FAIL'}")
    log(f"   null p = {null_p:.4f} {'PASS' if null_pass else 'FAIL'}")
    log(f"   PBO = {pbo:.4f} {'PASS' if pbo_pass else 'FAIL'}")
    log(f"   Gate 5 overall: {'PASS' if gate5 else 'FAIL'}")
    log(f"\nOverall: {ship}")

    # 13. Save results JSON
    results = {
        "combo_id": COMBO_ID,
        "timestamp": TS,
        "n_trades": len(trades),
        "win_rate": float((y_class == 1).mean()),
        "pnl_sum": float(y_reg.sum()),
        "pnl_mean": float(y_reg.mean()),
        "feature_count_raw": len(feature_pool),
        "feature_count_kept": X.shape[1],
        "features_dropped_nan": len(feat_meta["dropped_nan"]),
        "features_dropped_collinear": len(feat_meta["dropped_collinear"]),
        "best_params": best_params,
        "best_optuna_value": float(study.best_value),
        "gates": {
            "gate1_auc": {"value": float(auc), "threshold": 0.65, "pass": bool(gate1)},
            "gate2_ic":  {"value": float(ic) if not math.isnan(ic) else None, "threshold": 0.20, "pass": bool(gate2)},
            "gate3_ir":  {"value": float(ir) if not math.isnan(ir) else None, "threshold": 1.5, "pass": bool(gate3)},
            "gate4_sharpe": {"value": float(sharpe) if not math.isnan(sharpe) else None,
                              "thresholds": [1.0, PILOT1_SHARPE], "pass": bool(gate4)},
            "gate5_dsr_null_pbo": {
                "dsr_p_value": float(dsr_p) if not math.isnan(dsr_p) else None,
                "dsr_pass": bool(dsr_pass),
                "null_p": float(null_p),
                "null_pass": bool(null_pass),
                "null_aucs": null_aucs.tolist(),
                "pbo": float(pbo) if not math.isnan(pbo) else None,
                "pbo_pass": bool(pbo_pass),
                "pass": bool(gate5),
            },
        },
        "overall_pass": bool(overall_pass),
        "ship": ship,
        "sr_per_trade": float(sr_per_trade) if not math.isnan(sr_per_trade) else None,
        "sr_zero_expected_max_null": float(sr_zero) if not math.isnan(sr_zero) else None,
        "skew": float(skew) if not math.isnan(skew) else None,
        "kurtosis": float(kurt) if not math.isnan(kurt) else None,
        "top10_features": imp.head(10).to_dict(orient="records"),
        "runtime_seconds": time.time() - t0,
    }
    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    log(f"Saved results.json")

    # 14. Write Markdown verdict
    md = build_markdown(results, imp)
    with open(RESULTS_MD, "w") as f:
        f.write(md)
    log(f"Saved {RESULTS_MD}")
    log(f"Total runtime: {time.time()-t0:.1f}s")
    log("DONE")
    return results


def build_markdown(results, imp):
    g = results["gates"]
    def fmt(v, n=4):
        return f"{v:.{n}f}" if v is not None and not (isinstance(v, float) and math.isnan(v)) else "n/a"

    md = []
    md.append(f"# Pilot 3 Candidate 1 (combo {results['combo_id']}) — LGBM Results")
    md.append("")
    md.append(f"Timestamp (UTC): {results['timestamp']}")
    md.append(f"Runtime: {results['runtime_seconds']:.1f} s")
    md.append("")
    md.append(f"## Verdict: **{results['ship']}**")
    md.append("")
    md.append("## Combo spec")
    md.append("- instrument: long_call")
    md.append("- target_delta: 0.50, target_dte: 30")
    md.append("- K (squeeze_lookback): 20, sqz_min_dots: 3")
    md.append("- histogram_states: (0, 2)")
    md.append("- vertical_days: 30, profit_atr_mult: 3.0, stop_close_days: 2")
    md.append("")
    md.append("## Trade set")
    md.append(f"- Trades: {results['n_trades']}")
    md.append(f"- Win rate: {results['win_rate']:.3f}")
    md.append(f"- P&L sum: ${results['pnl_sum']:,.0f}")
    md.append(f"- P&L mean: ${results['pnl_mean']:,.2f}")
    md.append("")
    md.append("## Feature pool")
    md.append(f"- Raw pool: {results['feature_count_raw']}")
    md.append(f"- After NaN(>30%)/collinearity(>0.95) filter: {results['feature_count_kept']}")
    md.append(f"- Dropped (NaN): {results['features_dropped_nan']}")
    md.append(f"- Dropped (collinear): {results['features_dropped_collinear']}")
    md.append("")
    md.append("## Best hyperparameters (Optuna 50 trials, optimized on CPCV mean AUC)")
    md.append("```json")
    md.append(json.dumps(results["best_params"], indent=2))
    md.append("```")
    md.append(f"- Best Optuna objective (mean AUC): {results['best_optuna_value']:.4f}")
    md.append("")
    md.append("## AFML 5/5 Gates")
    md.append("")
    md.append("| Gate | Metric | Value | Threshold | Verdict |")
    md.append("|---|---|---|---|---|")
    md.append(f"| 1 | CPCV mean AUC | {fmt(g['gate1_auc']['value'])} | ≥ 0.65 | {'PASS' if g['gate1_auc']['pass'] else 'FAIL'} |")
    md.append(f"| 2 | Path-IC (Spearman, prob vs P&L) | {fmt(g['gate2_ic']['value'])} | ≥ 0.20 | {'PASS' if g['gate2_ic']['pass'] else 'FAIL'} |")
    md.append(f"| 3 | Information Ratio (path return) | {fmt(g['gate3_ir']['value'])} | ≥ 1.5 | {'PASS' if g['gate3_ir']['pass'] else 'FAIL'} |")
    md.append(f"| 4 | Annualized Sharpe (path mean) | {fmt(g['gate4_sharpe']['value'])} | ≥ 1.0 AND > {PILOT1_SHARPE} | {'PASS' if g['gate4_sharpe']['pass'] else 'FAIL'} |")
    md.append(f"| 5a | DSR p-value (Bailey-LdP) | {fmt(g['gate5_dsr_null_pbo']['dsr_p_value'])} | ≥ 0.95 | {'PASS' if g['gate5_dsr_null_pbo']['dsr_pass'] else 'FAIL'} |")
    md.append(f"| 5b | Synthetic null p-value (10 shuffles) | {fmt(g['gate5_dsr_null_pbo']['null_p'])} | < 0.05 | {'PASS' if g['gate5_dsr_null_pbo']['null_pass'] else 'FAIL'} |")
    md.append(f"| 5c | PBO (probability backtest overfit) | {fmt(g['gate5_dsr_null_pbo']['pbo'])} | ≤ 0.50 | {'PASS' if g['gate5_dsr_null_pbo']['pbo_pass'] else 'FAIL'} |")
    md.append("")
    md.append(f"**Gate 5 overall:** {'PASS' if g['gate5_dsr_null_pbo']['pass'] else 'FAIL'} (requires 5a AND 5b AND 5c)")
    md.append("")
    md.append(f"## Overall verdict: **{results['ship']}**")
    md.append("")
    md.append("## Auxiliary stats")
    md.append(f"- Per-trade Sharpe: {fmt(results['sr_per_trade'])}")
    md.append(f"- Expected max SR under null (50 trials): {fmt(results['sr_zero_expected_max_null'])}")
    md.append(f"- Return skew: {fmt(results['skew'])}, kurt: {fmt(results['kurtosis'])}")
    md.append("")
    md.append("## Top-10 features by LGBM gain importance")
    md.append("| Rank | Feature | Importance |")
    md.append("|---|---|---|")
    for i, row in enumerate(imp.head(10).to_dict(orient="records"), start=1):
        md.append(f"| {i} | `{row['feature']}` | {row['importance']:.1f} |")
    md.append("")
    md.append("## Deliverables")
    md.append(f"- `pilot_3_candidate_{results['combo_id']}_lgbm_model.pkl`")
    md.append(f"- `pilot_3_candidate_{results['combo_id']}_cpcv_paths.csv`")
    md.append(f"- `pilot_3_candidate_{results['combo_id']}_feature_importance.png`")
    md.append(f"- `pilot_3_candidate_{results['combo_id']}_shap_summary.png`")
    md.append(f"- `results.json`, `feature_pool_meta.json`, `feature_importance.csv`")
    md.append(f"- Run log: `PILOT_3_CANDIDATE_{results['combo_id']}_RUN_LOG_{results['timestamp']}.log`")
    md.append("")
    return "\n".join(md)


if __name__ == "__main__":
    main()
