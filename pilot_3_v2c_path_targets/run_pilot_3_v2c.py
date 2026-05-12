"""
Pilot 3 v2-C — Phase 2: LGBM training with path-aware classification target.

Run per-candidate (sequentially). Uses:
  - shared feature pool: /home/user/workspace/optionsr_research/pilot_3_shared/pilot_3_feature_pool.parquet
  - path target:        /home/user/workspace/optionsr_research/pilot_3_v2c_path_targets/combo_<id>_path_target.parquet
  - trade list (for entry_dt, ticker, P&L economic return)

Methodology mirrors v1 (pilot_3_candidate_7117/pilot_3_run.py) EXACTLY for:
  - feature filters (NaN > 30%, constant, collinear > 0.95)
  - Optuna 50 trials, TPE seed=2026
  - CPCV: 6 folds, 2 test per split → 15 splits, 5 paths max, 5-day embargo
  - AFML 5/5 gates: AUC, Path-IC (vs P&L), IR, Sharpe, DSR + null + PBO

Differences:
  - Classification y = y_class_path (path-aware, NOT sign(P&L))
  - Path-IC computed on y_reg = pnl (real options P&L) — economic return reference
  - Sharpe likewise computed on pnl

Usage:
    python run_pilot_3_v2c.py 7117
    python run_pilot_3_v2c.py 6469
    python run_pilot_3_v2c.py 7069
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

import lightgbm as lgb
import optuna
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

PILOT1_SHARPE = 0.855
N_FOLDS = 6
N_TEST = 2
N_PATHS = 5  # max possible with these settings; v1 requested 8 but achieved 5
EMBARGO_DAYS = 5

SESSION_LOG_DIR = Path("/home/user/workspace/optionsr_session_log")
SHARED_FEATURE_POOL = "/home/user/workspace/optionsr_research/pilot_3_shared/pilot_3_feature_pool.parquet"
SHARED_FEATURE_LIST = "/home/user/workspace/optionsr_research/pilot_3_shared/pilot_3_feature_list.json"


def setup_logger(combo_id: int, ts: str) -> tuple[logging.Logger, Path]:
    log_path = SESSION_LOG_DIR / f"PILOT_3_V2C_CANDIDATE_{combo_id}_RUN_LOG_{ts}.log"
    lg = logging.getLogger(f"pilot3v2c_{combo_id}")
    lg.setLevel(logging.INFO)
    lg.handlers.clear()
    fh = logging.FileHandler(log_path, mode="w")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    lg.addHandler(fh)
    lg.addHandler(ch)
    return lg, log_path


def build_xy(combo_id: int, log):
    log.info(f"Loading shared feature pool: {SHARED_FEATURE_POOL}")
    fp = pd.read_parquet(SHARED_FEATURE_POOL)
    fp["date"] = pd.to_datetime(fp["date"]).dt.normalize()
    log.info(f"  feature pool: {fp.shape}")
    with open(SHARED_FEATURE_LIST) as f:
        flist = json.load(f)
    feature_cols = flist["feature_list"]
    log.info(f"  feature list cols: {len(feature_cols)}")

    trades_path = f"/home/user/workspace/optionsr_research/pilot_2_8_revised_v2_runs/combo_{combo_id:05d}.parquet"
    trades = pd.read_parquet(trades_path)
    trades["entry_date"] = pd.to_datetime(trades["entry_date"]).dt.normalize()
    log.info(f"  trades: {trades.shape}")

    path_target_path = f"/home/user/workspace/optionsr_research/pilot_3_v2c_path_targets/combo_{combo_id:05d}_path_target.parquet"
    pt = pd.read_parquet(path_target_path)
    pt["entry_dt"] = pd.to_datetime(pt["entry_dt"]).dt.normalize()
    log.info(f"  path target: {pt.shape}")

    # join trades with path target on (ticker, entry_date == entry_dt)
    merged = trades.merge(
        pt[["entry_dt", "ticker", "y_class_path", "days_to_event", "exit_reason"]],
        left_on=["ticker", "entry_date"], right_on=["ticker", "entry_dt"], how="left"
    )
    log.info(f"  merged trades+path: {merged.shape}; missing y={merged['y_class_path'].isna().sum()}")

    # drop rows with NaN y_class_path (insufficient data)
    merged = merged.dropna(subset=["y_class_path"]).reset_index(drop=True)
    merged["y_class_path"] = merged["y_class_path"].astype(int)
    log.info(f"  after drop NaN y: {merged.shape}")

    # join features: feature_pool keyed by (ticker, date)
    fp_keyed = fp.set_index(["ticker", "date"]).sort_index()
    keys = list(zip(merged["ticker"].astype(str), merged["entry_date"]))
    feat_df = fp_keyed.reindex(keys)[feature_cols].copy()
    feat_df.index = merged.index
    n_hit = feat_df.notna().any(axis=1).sum()
    log.info(f"  feature lookup hits: {n_hit}/{len(merged)}")

    # cast and encode
    for c in feat_df.columns:
        if pd.api.types.is_bool_dtype(feat_df[c]):
            feat_df[c] = feat_df[c].astype(np.int8)
        elif feat_df[c].dtype == object or pd.api.types.is_categorical_dtype(feat_df[c]):
            coerced = pd.to_numeric(feat_df[c], errors="coerce")
            if coerced.notna().sum() > 0:
                feat_df[c] = coerced
            else:
                vals = feat_df[c].astype(str).fillna("__NA__")
                feat_df[c] = pd.Categorical(vals).codes.astype(np.int32)
        if not pd.api.types.is_numeric_dtype(feat_df[c]):
            feat_df[c] = pd.to_numeric(feat_df[c], errors="coerce")

    y_class_path = merged["y_class_path"].values.astype(int)
    y_reg_pnl = merged["pnl"].values.astype(float)
    entry_dates = merged["entry_date"].values
    tickers = merged["ticker"].astype(str).values
    return feat_df, y_class_path, y_reg_pnl, entry_dates, tickers, merged


def filter_features(X: pd.DataFrame, nan_thresh=0.30, corr_thresh=0.95, log=None):
    dropped = {"nan": [], "collinear": [], "constant": []}
    nan_rate = X.isna().mean()
    keep_nan = nan_rate[nan_rate <= nan_thresh].index.tolist()
    dropped["nan"] = nan_rate[nan_rate > nan_thresh].index.tolist()
    if log: log.info(f"Drop {len(dropped['nan'])} features with NaN rate > {nan_thresh:.0%}")
    X = X[keep_nan].copy()

    Xi = X.fillna(X.median(numeric_only=True))
    all_nan = Xi.columns[Xi.isna().any()].tolist()
    if all_nan:
        if log: log.info(f"  drop additional {len(all_nan)} all-NaN cols")
        Xi = Xi.drop(columns=all_nan); X = X.drop(columns=all_nan)
        dropped["nan"].extend(all_nan)

    var = Xi.var()
    const_cols = var[var <= 1e-12].index.tolist()
    if const_cols:
        if log: log.info(f"  drop {len(const_cols)} constant cols")
        Xi = Xi.drop(columns=const_cols); X = X.drop(columns=const_cols)
        dropped["constant"] = const_cols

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
    if log: log.info(f"Drop {len(to_drop)} features collinear above |rho|>{corr_thresh}")
    dropped["collinear"] = to_drop
    X = X.drop(columns=to_drop)
    if log: log.info(f"Final feature count: {X.shape[1]}")
    return X, dropped


def build_cpcv_splits(entry_dates, n_folds=N_FOLDS, n_test=N_TEST,
                       embargo_days=EMBARGO_DAYS, n_paths=N_PATHS, log=None):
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
    for combo in combos:
        test_idx = np.concatenate([folds[c] for c in combo])
        tr_cand = np.array([i for i in range(n) if fold_of[i] not in combo])
        test_dates = pd.to_datetime(entry_dates[test_idx])
        train_dates = pd.to_datetime(entry_dates[tr_cand])
        td_int = np.sort(test_dates.values.astype("datetime64[D]")).astype("int64")
        tr_int = train_dates.values.astype("datetime64[D]").astype("int64")
        pos = np.searchsorted(td_int, tr_int)
        pos_c = np.clip(pos, 0, len(td_int) - 1)
        prev_c = np.clip(pos - 1, 0, len(td_int) - 1)
        d1 = np.abs(tr_int - td_int[pos_c]); d2 = np.abs(tr_int - td_int[prev_c])
        nearest = np.minimum(d1, d2)
        keep = nearest > embargo_days
        splits.append((tr_cand[keep], test_idx, combo))
    if log: log.info(f"CPCV splits: {len(splits)} (folds={n_folds}, test={n_test}, embargo={embargo_days})")

    splits_with_combo = list(enumerate(combos))
    fold_to_splits = {f: [si for si, c in splits_with_combo if f in c] for f in range(n_folds)}
    max_paths = min(len(v) for v in fold_to_splits.values())
    n_paths_eff = min(n_paths, max_paths)
    paths = []
    for p in range(n_paths_eff):
        path = {}; used = set()
        for f in range(n_folds):
            candidates = fold_to_splits[f]
            for ci in range(len(candidates)):
                si = candidates[(p + ci) % len(candidates)]
                if si not in used:
                    path[f] = si; used.add(si); break
            else:
                path[f] = candidates[p % len(candidates)]
        paths.append(path)
    if log: log.info(f"  paths: {len(paths)}")
    return splits, paths, folds, fold_of


def fit_predict(X_tr, y_tr, X_te, params):
    m = lgb.LGBMClassifier(objective="binary", n_jobs=1, verbose=-1, **params)
    m.fit(X_tr, y_tr)
    return m.predict_proba(X_te)[:, 1], m


def cpcv_eval(X, y_class, y_reg, splits, paths, params, return_predictions=False):
    n = len(y_class)
    split_preds = {}; split_aucs = []
    for si, (tr, te, combo) in enumerate(splits):
        if len(tr) < 30 or len(te) < 5 or len(np.unique(y_class[tr])) < 2:
            split_preds[si] = None; split_aucs.append(np.nan); continue
        prob, _ = fit_predict(X.iloc[tr], y_class[tr], X.iloc[te], params)
        if len(np.unique(y_class[te])) > 1:
            try: a = roc_auc_score(y_class[te], prob)
            except Exception: a = np.nan
        else:
            a = np.nan
        split_aucs.append(a)
        split_preds[si] = (te, prob)

    path_results = []
    for p_idx, path in enumerate(paths):
        all_probs = np.full(n, np.nan)
        for f, si in path.items():
            if split_preds.get(si) is None: continue
            te, prob = split_preds[si]
            all_probs[te] = prob
        valid = ~np.isnan(all_probs)
        if valid.sum() < 50:
            path_results.append({"path": p_idx, "auc": np.nan, "ic": np.nan,
                                  "ret_sum": np.nan, "ret_mean": np.nan, "ret_std": np.nan,
                                  "sharpe": np.nan, "n_valid": int(valid.sum())})
            continue
        try: auc = roc_auc_score(y_class[valid], all_probs[valid])
        except Exception: auc = np.nan
        # Path-IC: Spearman between prob and y_reg (P&L) — economic return
        ic, _ = stats.spearmanr(all_probs[valid], y_reg[valid], nan_policy="omit")
        # Strategy returns: take when prob > 0.5, P&L = y_reg
        signal = (all_probs[valid] > 0.5).astype(int)
        rets = signal * y_reg[valid]
        ret_mean = rets.mean() if len(rets) else np.nan
        ret_std = rets.std(ddof=1) if len(rets) > 1 else np.nan
        sharpe = ret_mean / ret_std * math.sqrt(252) if ret_std and ret_std > 0 else np.nan
        path_results.append({
            "path": p_idx, "auc": auc, "ic": ic, "ret_sum": rets.sum(),
            "ret_mean": ret_mean, "ret_std": ret_std, "sharpe": sharpe,
            "n_valid": int(valid.sum()),
        })
    paths_df = pd.DataFrame(path_results)
    summary = {
        "mean_auc": float(np.nanmean(paths_df["auc"])) if len(paths_df) else np.nan,
        "mean_ic": float(np.nanmean(paths_df["ic"])) if len(paths_df) else np.nan,
        "mean_sharpe": float(np.nanmean(paths_df["sharpe"])) if len(paths_df) else np.nan,
        "std_sharpe": float(np.nanstd(paths_df["sharpe"], ddof=1)) if paths_df["sharpe"].notna().sum() > 1 else np.nan,
        "split_auc_mean": float(np.nanmean(split_aucs)) if split_aucs else np.nan,
    }
    if return_predictions:
        return summary, paths_df, split_preds, split_aucs
    return summary, paths_df


def deflated_sharpe_ratio(sr_observed, n_trials, sr_sample_std, n_obs, skew=0.0, kurt=3.0):
    if n_trials < 2 or sr_sample_std <= 0 or n_obs < 5:
        return np.nan, np.nan
    emc = 0.5772156649
    e1 = (1 - emc) * stats.norm.ppf(1 - 1 / n_trials) + emc * stats.norm.ppf(1 - 1 / (n_trials * math.e))
    sr_zero = sr_sample_std * e1
    denom = 1 - skew * sr_observed + (kurt - 1) / 4 * sr_observed ** 2
    if denom <= 0:
        return np.nan, sr_zero
    z = (sr_observed - sr_zero) * math.sqrt(n_obs - 1) / math.sqrt(denom)
    return float(stats.norm.cdf(z)), float(sr_zero)


def synthetic_null_test(X, y_class, y_reg, splits, paths, best_params, n_shuffles=10):
    rng = np.random.default_rng(7)
    null_aucs = []
    for _ in range(n_shuffles):
        perm = rng.permutation(len(y_class))
        ys = y_class[perm]
        yr = y_reg[perm]
        summary, _ = cpcv_eval(X, ys, yr, splits, paths, best_params)
        null_aucs.append(summary["mean_auc"])
    return np.array(null_aucs)


def compute_pbo(trial_split_aucs_arr):
    if trial_split_aucs_arr is None or trial_split_aucs_arr.size == 0:
        return np.nan
    n_trials, n_splits = trial_split_aucs_arr.shape
    if n_splits < 4 or n_trials < 4:
        return np.nan
    from itertools import combinations
    half = n_splits // 2
    splits_idx = list(range(n_splits))
    combos = list(combinations(splits_idx, half))
    rng = np.random.default_rng(11)
    if len(combos) > 50:
        idx = rng.choice(len(combos), size=50, replace=False)
        combos = [combos[i] for i in idx]
    loss = 0; total = 0
    for IS in combos:
        OOS = [i for i in splits_idx if i not in IS]
        IS_perf = np.nanmean(trial_split_aucs_arr[:, IS], axis=1)
        OOS_perf = np.nanmean(trial_split_aucs_arr[:, OOS], axis=1)
        if np.all(np.isnan(IS_perf)) or np.all(np.isnan(OOS_perf)):
            continue
        best = int(np.nanargmax(IS_perf))
        rank = stats.rankdata(OOS_perf)[best]
        rel = rank / len(OOS_perf)
        if 0 < rel < 1:
            lam = math.log(rel / (1 - rel))
            if lam < 0: loss += 1
        elif rel <= 0:
            loss += 1
        total += 1
    return (loss / total) if total > 0 else np.nan


def run_candidate(combo_id: int):
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(f"/home/user/workspace/optionsr_research/pilot_3_v2c_candidate_{combo_id}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log, log_path = setup_logger(combo_id, ts)
    log.info("=" * 70)
    log.info(f"Pilot 3 v2-C — combo {combo_id} — path-aware target")
    log.info(f"Out dir: {out_dir}")
    log.info("=" * 70)
    t0 = time.time()

    # 1. Assemble
    X_raw, y_class, y_reg, entry_dates, tickers, merged = build_xy(combo_id, log)
    log.info(f"y_class_path positive rate: {y_class.mean():.3f}; pnl mean: {y_reg.mean():.2f}")

    # 2. Filter
    X, dropped = filter_features(X_raw, nan_thresh=0.30, corr_thresh=0.95, log=log)
    feat_meta = {
        "raw_count": X_raw.shape[1],
        "after_filter_count": X.shape[1],
        "dropped_nan": dropped["nan"][:200],
        "dropped_collinear": dropped["collinear"][:200],
        "dropped_constant": dropped["constant"][:50],
        "kept_features": list(X.columns),
    }
    with open(out_dir / "feature_pool_meta.json", "w") as f:
        json.dump(feat_meta, f, indent=2, default=str)
    log.info(f"X shape: {X.shape}")

    # 3. CPCV
    splits, paths, folds, fold_of = build_cpcv_splits(entry_dates, log=log)

    # 4. Optuna
    log.info("Starting Optuna study (50 trials, optimize CPCV mean AUC)")
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=2026))
    trial_split_aucs = []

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
        summary, _, _, split_aucs = cpcv_eval(X, y_class, y_reg, splits, paths, params, return_predictions=True)
        trial_split_aucs.append(split_aucs)
        trial.set_user_attr("mean_sharpe", summary["mean_sharpe"])
        trial.set_user_attr("mean_ic", summary["mean_ic"])
        v = summary["mean_auc"]
        return v if not (v is None or (isinstance(v, float) and math.isnan(v))) else 0.5

    study.optimize(objective, n_trials=50, show_progress_bar=False)
    log.info(f"Optuna best: {study.best_value:.4f}, params={study.best_params}")
    best_params = dict(study.best_params)
    best_params["subsample_freq"] = 1
    best_params["random_state"] = 42

    # 5. Final eval
    log.info("Final CPCV evaluation with best params")
    summary, paths_df, split_preds, split_aucs = cpcv_eval(X, y_class, y_reg, splits, paths, best_params, return_predictions=True)
    log.info(f"  mean AUC: {summary['mean_auc']:.4f}, mean IC: {summary['mean_ic']:.4f}, mean Sharpe: {summary['mean_sharpe']:.4f}")
    paths_df.to_csv(out_dir / f"pilot_3_v2c_candidate_{combo_id}_cpcv_paths.csv", index=False)

    # 6. Final model + importance
    final_model = lgb.LGBMClassifier(objective="binary", n_jobs=1, verbose=-1, **best_params)
    final_model.fit(X, y_class)
    with open(out_dir / f"pilot_3_v2c_candidate_{combo_id}_lgbm_model.pkl", "wb") as f:
        pickle.dump({"model": final_model, "features": list(X.columns),
                      "best_params": best_params, "feature_pool_meta": feat_meta}, f)

    imp = pd.DataFrame({"feature": X.columns, "importance": final_model.feature_importances_}).sort_values("importance", ascending=False)
    imp.to_csv(out_dir / "feature_importance.csv", index=False)
    top25 = imp.head(25)
    plt.figure(figsize=(10, 8))
    plt.barh(top25["feature"][::-1], top25["importance"][::-1])
    plt.xlabel("LGBM gain importance")
    plt.title(f"Pilot 3 v2-C combo {combo_id} — Top 25 features (path-aware target)")
    plt.tight_layout()
    plt.savefig(out_dir / f"pilot_3_v2c_candidate_{combo_id}_feature_importance.png", dpi=110)
    plt.close()

    # 7. SHAP (best-effort)
    try:
        explainer = shap.TreeExplainer(final_model)
        sv = explainer.shap_values(X)
        if isinstance(sv, list):
            sv = sv[1] if len(sv) > 1 else sv[0]
        elif sv.ndim == 3:
            sv = sv[:, :, 1]
        plt.figure()
        shap.summary_plot(sv, X, max_display=25, show=False)
        plt.tight_layout()
        plt.savefig(out_dir / f"pilot_3_v2c_candidate_{combo_id}_shap_summary.png", dpi=110, bbox_inches="tight")
        plt.close()
    except Exception as e:
        log.info(f"SHAP failed: {e}")

    # 8. Gates
    auc = summary["mean_auc"]; ic = summary["mean_ic"]; sharpe = summary["mean_sharpe"]
    path_ret_means = paths_df["ret_mean"].dropna().values
    ir = (path_ret_means.mean() / path_ret_means.std(ddof=1)) if len(path_ret_means) > 1 and path_ret_means.std(ddof=1) > 0 else np.nan

    # DSR (per-trade)
    all_rets = []
    for p_idx, path in enumerate(paths):
        all_probs = np.full(len(y_class), np.nan)
        for f, si in path.items():
            if split_preds.get(si) is None: continue
            te, prob = split_preds[si]
            all_probs[te] = prob
        valid = ~np.isnan(all_probs)
        if not valid.any(): continue
        signal = (all_probs[valid] > 0.5).astype(int)
        all_rets.append(signal * y_reg[valid])
    all_rets = np.concatenate(all_rets) if all_rets else np.array([])
    if len(all_rets) > 5 and all_rets.std(ddof=1) > 0:
        sr_pt = all_rets.mean() / all_rets.std(ddof=1)
        sk = float(stats.skew(all_rets)); ku = float(stats.kurtosis(all_rets, fisher=False))
        path_srs = []
        for _, row in paths_df.iterrows():
            rm, rs = row.get("ret_mean", np.nan), row.get("ret_std", np.nan)
            if not (math.isnan(rm) or math.isnan(rs) or rs == 0):
                path_srs.append(rm / rs)
        sr_std_trials = float(np.nanstd(path_srs, ddof=1)) if len(path_srs) > 1 else 0.2
        dsr_p, sr0 = deflated_sharpe_ratio(sr_pt, n_trials=50, sr_sample_std=sr_std_trials,
                                            n_obs=len(all_rets), skew=sk, kurt=ku)
    else:
        sr_pt, dsr_p, sr0, sk, ku = (np.nan,)*5

    # Null
    log.info("Synthetic null (10 shuffles)")
    null_aucs = synthetic_null_test(X, y_class, y_reg, splits, paths, best_params, n_shuffles=10)
    null_p = (np.sum(null_aucs >= auc) + 1) / (len(null_aucs) + 1)
    log.info(f"  null mean={np.nanmean(null_aucs):.4f}, max={np.nanmax(null_aucs):.4f}, observed={auc:.4f}, p={null_p:.4f}")

    # PBO
    if trial_split_aucs:
        max_splits = max(len(s) for s in trial_split_aucs)
        arr = np.full((len(trial_split_aucs), max_splits), np.nan)
        for i, s in enumerate(trial_split_aucs):
            arr[i, :len(s)] = s
        pbo = compute_pbo(arr)
    else:
        pbo = np.nan
    log.info(f"  PBO={pbo}")

    gate1 = auc >= 0.65
    gate2 = (not math.isnan(ic)) and ic >= 0.20
    gate3 = (not math.isnan(ir)) and ir >= 1.5
    gate4 = (not math.isnan(sharpe)) and sharpe >= 1.0 and sharpe > PILOT1_SHARPE
    dsr_pass = (not math.isnan(dsr_p)) and dsr_p >= 0.95
    null_pass = null_p < 0.05
    pbo_pass = (not math.isnan(pbo)) and pbo <= 0.50
    gate5 = dsr_pass and null_pass and pbo_pass
    overall = gate1 and gate2 and gate3 and gate4 and gate5
    ship = "SHIP" if overall else "NO-SHIP"

    log.info(f"\nGate 1 AUC≥0.65: {auc:.4f} → {'PASS' if gate1 else 'FAIL'}")
    log.info(f"Gate 2 IC≥0.20:  {ic:.4f} → {'PASS' if gate2 else 'FAIL'}")
    log.info(f"Gate 3 IR≥1.5:   {ir:.4f} → {'PASS' if gate3 else 'FAIL'}")
    log.info(f"Gate 4 Sharpe≥1.0&>{PILOT1_SHARPE}: {sharpe:.4f} → {'PASS' if gate4 else 'FAIL'}")
    log.info(f"Gate 5 DSR={dsr_p}, null_p={null_p:.4f}, PBO={pbo} → {'PASS' if gate5 else 'FAIL'}")
    log.info(f"OVERALL: {ship}")

    results = {
        "combo_id": combo_id,
        "timestamp": ts,
        "target": "path-aware (y_class_path)",
        "n_trades_used": int(len(y_class)),
        "y_class_path_positive_rate": float(y_class.mean()),
        "pnl_sum": float(y_reg.sum()),
        "pnl_mean": float(y_reg.mean()),
        "feature_count_raw": int(X_raw.shape[1]),
        "feature_count_kept": int(X.shape[1]),
        "features_dropped_nan": int(len(feat_meta["dropped_nan"])),
        "features_dropped_collinear": int(len(feat_meta["dropped_collinear"])),
        "best_params": best_params,
        "best_optuna_value": float(study.best_value),
        "gates": {
            "gate1_auc":    {"value": float(auc), "threshold": 0.65, "pass": bool(gate1)},
            "gate2_ic":     {"value": None if math.isnan(ic) else float(ic), "threshold": 0.20, "pass": bool(gate2)},
            "gate3_ir":     {"value": None if math.isnan(ir) else float(ir), "threshold": 1.5, "pass": bool(gate3)},
            "gate4_sharpe": {"value": None if math.isnan(sharpe) else float(sharpe), "thresholds": [1.0, PILOT1_SHARPE], "pass": bool(gate4)},
            "gate5_dsr_null_pbo": {
                "dsr_p_value": None if math.isnan(dsr_p) else float(dsr_p), "dsr_pass": bool(dsr_pass),
                "null_p": float(null_p), "null_pass": bool(null_pass),
                "null_aucs": [float(x) for x in null_aucs],
                "pbo": None if math.isnan(pbo) else float(pbo), "pbo_pass": bool(pbo_pass),
                "pass": bool(gate5),
            },
        },
        "overall_pass": bool(overall),
        "ship": ship,
        "sr_per_trade": None if math.isnan(sr_pt) else float(sr_pt),
        "sr_zero_expected_max_null": None if math.isnan(sr0) else float(sr0),
        "skew": None if math.isnan(sk) else float(sk),
        "kurtosis": None if math.isnan(ku) else float(ku),
        "top10_features": imp.head(10).to_dict(orient="records"),
        "top25_features": imp.head(25).to_dict(orient="records"),
        "runtime_seconds": time.time() - t0,
    }
    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    log.info(f"Saved {out_dir/'results.json'}")
    log.info(f"Total runtime: {time.time()-t0:.1f}s")
    return results


if __name__ == "__main__":
    cid = int(sys.argv[1]) if len(sys.argv) > 1 else 7117
    run_candidate(cid)
