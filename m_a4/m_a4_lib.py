"""M-A4 library — shared core for the five last-chance Sleeve A AFML experiments.

All experiments share:
  * 41-symbol legacy Theta panel at m_a1_5_out/indicator_features.parquet (40 tickers, 99,088 rows).
  * 16 v2 base features + 17 surviving M-A3.1 indicators (33 features) — locked.
  * CPCV(n_splits=6, test_groups=2, embargo_pct=0.01, trailing-only) — locked.
  * LightGBM cell num_leaves=63, lr=0.05, mcs=200, ff=1.0, n_est=1000, l2=1.0,
    is_unbalance=False, seed=42 — locked.
  * Sample weights: AFML uniqueness × |return-attribution|, optionally × linear_time_decay
    (Experiment 3) — calibration of the locked formula, not amendment.
  * Triple-barrier on triggered bars; Experiment 4 sweeps pt × sl as calibration.

Path-IC primary target: SIGNED return = direction × fwd_logret_5d. The trade frame's
realized 5-bar PnL. The unsigned IC reported in M_A4_results.md is also captured for
backward-comparability; it is a measurement artifact for directional sides.

Outputs:
  * /home/user/workspace/optionsr_research/m_a4/out/<experiment>/<side>/...
  * Trial manifest appends use the canonical
    /home/user/workspace/optionsr_mac_mirror/optionsr_research/trial_manifest.csv.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# ---- repo wiring ----
MIRROR = Path("/home/user/workspace/optionsr_mac_mirror")
SRC = MIRROR / "optionsr_research" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from optionsr_research.ml.cpcv import (  # noqa: E402
    CombinatorialPurgedCV,
    cpcv_path_assignments,
    reconstruct_oos_series,
)
from optionsr_research.ml.baseline_lgbm import winsorize  # noqa: E402
from optionsr_research.ml.meta_label import (  # noqa: E402
    META_FEATURE_UNIVERSE,
    FEATURES_16_BASE_V2,
    INDICATORS_17_SURVIVING,
    MetaLGBMConfig,
    directional_triple_barrier,
    features_for_side,
    fit_predict_meta_fold,
    sample_weights_for_triggers,
)
from optionsr_research.ml.metrics import (  # noqa: E402
    append_trial_manifest,
    compute_dsr_paths,
    compute_ic_paths,
    get_cumulative_n_trials,
    spearman_ic,
    deflated_sharpe_ratio,
)
from optionsr_research.side_models import momentum, reversion, trend  # noqa: E402

DATA = MIRROR / "data_full"
M_A1_5 = MIRROR / "m_a1_5_out"
M_A3_6_V2 = MIRROR / "m_a3_6_out" / "v2"
TRIAL_MANIFEST = MIRROR / "optionsr_research" / "trial_manifest.csv"

OUT_ROOT = Path("/home/user/workspace/optionsr_research/m_a4/out")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

# ---- locked methodology constants ----
PT_MULT_LOCKED = 1.25
SL_MULT_LOCKED = 1.0
VERTICAL = 20
EWMA_SPAN = 100
N_SPLITS = 6
TEST_GROUPS = 2
EMBARGO_PCT = 0.01
H_PATH = 5  # forward horizon for path-IC

SIDES = {"momentum": momentum, "trend": trend, "reversion": reversion}

# Slippage / cost model (very simple, transparent, conservative).
# 5 bps round-trip per options trade → 5 bps deduction from each trade's signed return.
COST_BPS = 5.0


def get_logger(name: str, log_path: Path) -> logging.Logger:
    log = logging.getLogger(name)
    log.handlers.clear()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, mode="w")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(fh)
    log.addHandler(sh)
    return log


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

_INDICATOR_PANEL: Optional[pd.DataFrame] = None
_FEATURE_MART: Optional[pd.DataFrame] = None
_PANEL_CLOSE: Optional[dict] = None


def load_indicator_panel() -> pd.DataFrame:
    global _INDICATOR_PANEL
    if _INDICATOR_PANEL is None:
        df = pd.read_parquet(M_A1_5 / "indicator_features.parquet")
        df["date"] = pd.to_datetime(df["date"])
        _INDICATOR_PANEL = df
    return _INDICATOR_PANEL


def load_feature_mart() -> pd.DataFrame:
    global _FEATURE_MART
    if _FEATURE_MART is None:
        df = pd.read_parquet(M_A3_6_V2 / "feature_mart_v2.parquet")
        df["date"] = pd.to_datetime(df["date"])
        _FEATURE_MART = df
    return _FEATURE_MART


def load_panel_close() -> dict:
    """Map ticker -> pd.Series of close indexed by date (normalized to midnight, tz-naive)."""
    global _PANEL_CLOSE
    if _PANEL_CLOSE is None:
        out: dict[str, pd.Series] = {}
        for f in sorted(DATA.glob("*.parquet")):
            tkr = f.stem
            df = pd.read_parquet(f, columns=["date", "close"])
            d = pd.to_datetime(df["date"])
            try:
                d = d.dt.tz_localize(None)
            except Exception:
                pass
            d = d.dt.normalize()
            df["date"] = d
            out[tkr] = df.set_index("date")["close"].sort_index().astype(float)
        _PANEL_CLOSE = out
    return _PANEL_CLOSE


# ---------------------------------------------------------------------------
# Sample-weight enrichments (calibration of the locked formula)
# ---------------------------------------------------------------------------

def linear_time_decay(t1: pd.Series, c: float = 0.75) -> pd.Series:
    """AFML eq. 4.12 — linear decay weights so the oldest sample weight is c.

    Returns a pd.Series indexed like t1 with values in [c, 1].
    Sorted by t1 ascending; oldest gets weight = c, newest gets weight = 1.
    """
    t1s = pd.to_datetime(t1)
    rank = t1s.rank(method="average") - 1  # 0..n-1
    n = max(1, int(rank.max()))
    if c >= 0:
        slope = (1.0 - c) / n
        intercept = c
    else:
        # c < 0 → first slope-fraction observations get zero; AFML 4.12.
        slope = 1.0 / ((1.0 + c) * n)
        intercept = -slope * n * c
    decay = (intercept + slope * rank).clip(lower=0.0, upper=1.0)
    decay.name = "time_decay"
    return decay


def apply_time_decay(weighted: pd.DataFrame, c: float = 0.75) -> pd.DataFrame:
    """Multiply sample weights by linear_time_decay(c) within ticker."""
    out = []
    for tkr, g in weighted.groupby("ticker", sort=False):
        gg = g.sort_values("trigger_bar").copy()
        td = linear_time_decay(gg["t1"], c=c).to_numpy()
        gg["time_decay"] = td
        gg["weight"] = gg["weight"] * td
        out.append(gg)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------------
# Forward-return alignment (signed PnL)
# ---------------------------------------------------------------------------

def attach_fwd_returns(merged: pd.DataFrame) -> pd.DataFrame:
    """Add signed_fwd_logret_5d = direction * fwd_logret_5d, plus signed cost-adjusted variant.

    Requires `direction` and `fwd_logret_5d` columns in `merged`.
    """
    merged = merged.copy()
    merged["signed_fwd_logret_5d"] = merged["direction"].astype(float) * merged["fwd_logret_5d"].astype(float)
    # Subtract round-trip cost (cost in log-return units). 5 bps = 5e-4.
    cost = COST_BPS * 1e-4
    merged["signed_fwd_logret_5d_costed"] = merged["signed_fwd_logret_5d"] - cost
    return merged


# ---------------------------------------------------------------------------
# CPCV runner — builds folds, trains meta-labeler, returns predictions per fold
# ---------------------------------------------------------------------------

def run_cpcv(
    merged: pd.DataFrame,
    feat_cols: list[str],
    log: logging.Logger,
    side_name: str,
) -> tuple[pd.DataFrame, list[dict]]:
    """Run CPCV on a per-side merged DataFrame.

    `merged` must have: ticker, date, t1, weight, meta_label, direction,
    fwd_logret_5d, signed_fwd_logret_5d, plus all feat_cols.

    Returns (preds_df, fold_table_rows).
    """
    merged = merged.sort_values(["date", "ticker"]).reset_index(drop=True)
    cpcv = CombinatorialPurgedCV(
        n_splits=N_SPLITS,
        test_groups=TEST_GROUPS,
        embargo_pct=EMBARGO_PCT,
    )
    cfg = MetaLGBMConfig()
    X = merged[feat_cols]
    y = merged["meta_label"].astype(int).to_numpy()
    w = winsorize(merged["weight"].to_numpy().astype(float), p=99.0)
    w = np.where(np.isfinite(w), w, 0.0)
    w = np.maximum(w, 0.0)
    fwd_signed = merged["signed_fwd_logret_5d"].to_numpy().astype(float)
    fwd_signed_costed = merged["signed_fwd_logret_5d_costed"].to_numpy().astype(float)
    fwd_unsigned = merged["fwd_logret_5d"].to_numpy().astype(float)
    dates = merged["date"]
    direction = merged["direction"].to_numpy()
    folds = list(cpcv.split(dates, merged["t1"]))
    log.info(f"[{side_name}] CPCV produced {len(folds)} folds")

    preds_records = []
    fold_rows = []
    for fold_id, (tr, te) in enumerate(folds):
        if len(tr) == 0 or len(te) == 0:
            continue
        if len(np.unique(y[tr])) < 2:
            log.warning(f"[{side_name}] fold {fold_id} skipped: train single-class")
            continue
        res = fit_predict_meta_fold(
            X.iloc[tr],
            y[tr],
            w[tr],
            dates.iloc[tr],
            X.iloc[te],
            cfg,
            compute_shap=False,
        )
        p_meta = np.asarray(res["score"], dtype=float)
        try:
            fold_auc = float(roc_auc_score(y[te], p_meta)) if len(np.unique(y[te])) >= 2 else float("nan")
        except Exception:
            fold_auc = float("nan")
        fold_ic_signed = spearman_ic(p_meta, fwd_signed[te])
        fold_ic_unsigned = spearman_ic(p_meta, fwd_unsigned[te])
        fold_rows.append({
            "fold_id": int(fold_id),
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "auc": fold_auc,
            "ic5_signed": fold_ic_signed,
            "ic5_unsigned": fold_ic_unsigned,
            "best_iter": int(res.get("best_iteration") or 0),
        })
        rec = pd.DataFrame({
            "ticker": merged["ticker"].values[te],
            "date": merged["date"].values[te],
            "t1": merged["t1"].values[te],
            "fold": int(fold_id),
            "trigger_dir": direction[te],
            "p_meta": p_meta,
            "y_true_meta": y[te],
            "fwd_logret_5d": fwd_unsigned[te],
            "signed_fwd_logret_5d": fwd_signed[te],
            "signed_fwd_logret_5d_costed": fwd_signed_costed[te],
        })
        preds_records.append(rec)
        log.info(f"[{side_name}] fold {fold_id}: auc={fold_auc:.4f} ic5_sgn={fold_ic_signed:.4f} ic5_uns={fold_ic_unsigned:.4f} n_test={len(te)}")
    preds = pd.concat(preds_records, ignore_index=True) if preds_records else pd.DataFrame()
    return preds, fold_rows


# ---------------------------------------------------------------------------
# Path metrics + ship-rule evaluation
# ---------------------------------------------------------------------------

def evaluate_paths(
    preds: pd.DataFrame,
    n_trials: int,
    log: logging.Logger,
    side_name: str,
) -> dict:
    """Reconstruct OOS paths and compute the full ship-rule metric set."""
    pa = cpcv_path_assignments(N_SPLITS, TEST_GROUPS)
    paths = reconstruct_oos_series(
        preds.rename(columns={"p_meta": "y_pred"}),
        pa,
        n_splits=N_SPLITS,
        test_groups=TEST_GROUPS,
        score_col="y_pred",
        target_cols=("fwd_logret_5d", "signed_fwd_logret_5d", "signed_fwd_logret_5d_costed", "y_true_meta"),
    )
    n_paths = len(paths)
    log.info(f"[{side_name}] reconstructed {n_paths} OOS paths")

    # IC against signed forward return (primary)
    ic_signed_dict = compute_ic_paths(paths, score_col="y_pred", target_col="signed_fwd_logret_5d")
    ic_signed = np.array([ic_signed_dict[k] for k in sorted(ic_signed_dict)], dtype=float)
    # IC against unsigned forward return (legacy view)
    ic_uns_dict = compute_ic_paths(paths, score_col="y_pred", target_col="fwd_logret_5d")
    ic_uns = np.array([ic_uns_dict[k] for k in sorted(ic_uns_dict)], dtype=float)
    # IC against cost-adjusted signed return
    ic_costed_dict = compute_ic_paths(paths, score_col="y_pred", target_col="signed_fwd_logret_5d_costed")
    ic_costed = np.array([ic_costed_dict[k] for k in sorted(ic_costed_dict)], dtype=float)

    # AUC per path
    path_auc = {}
    for pid, g in paths.items():
        yt = g["y_true_meta"].to_numpy().astype(int)
        sc = g["y_pred"].to_numpy().astype(float)
        if len(np.unique(yt)) >= 2 and np.isfinite(sc).all():
            try:
                path_auc[pid] = float(roc_auc_score(yt, sc))
            except Exception:
                path_auc[pid] = float("nan")
        else:
            path_auc[pid] = float("nan")
    auc_arr = np.array([path_auc[k] for k in sorted(path_auc)], dtype=float)

    # IR over paths (signed IC)
    if len(ic_signed) > 1 and np.isfinite(ic_signed).sum() > 1 and np.nanstd(ic_signed, ddof=1) > 0:
        ir = float(np.nanmean(ic_signed) / np.nanstd(ic_signed, ddof=1))
    else:
        ir = float("nan")

    # DSR on signed IC series (primary). compute_dsr_paths returns dict.
    dsr_signed_d = compute_dsr_paths(paths, n_trials=n_trials, score_col="y_pred", target_col="signed_fwd_logret_5d")
    dsr_uns_d = compute_dsr_paths(paths, n_trials=n_trials, score_col="y_pred", target_col="fwd_logret_5d")
    # The metrics lib returns key 'deflated_sharpe' (AFML 14.4); fall back to 'dsr'.
    dsr_signed_val = float(dsr_signed_d.get("deflated_sharpe", dsr_signed_d.get("dsr", float("nan"))))
    dsr_uns_val = float(dsr_uns_d.get("deflated_sharpe", dsr_uns_d.get("dsr", float("nan"))))

    # Post-cost Sharpe: simulate per-trade PnL = sign(p_meta − 0.5) × signed_fwd_logret_5d_costed,
    # i.e. only take the trade if meta says profitable. Sharpe of the per-trade PnL series, ANN-ized.
    pnls = []
    for pid, g in paths.items():
        take = (g["y_pred"].to_numpy().astype(float) > 0.5).astype(float)
        pnl = take * g["signed_fwd_logret_5d_costed"].to_numpy().astype(float)
        pnls.append(pnl)
    pnl_all = np.concatenate(pnls) if pnls else np.array([])
    if len(pnl_all) > 30 and np.std(pnl_all, ddof=1) > 0:
        # AFML-style: scale by sqrt(252/horizon) since each trade represents ~5 bars.
        per_trade_sharpe = float(np.mean(pnl_all) / np.std(pnl_all, ddof=1))
        ann_sharpe = per_trade_sharpe * float(np.sqrt(252.0 / H_PATH))
        n_trades = int(take.sum() if pnls else 0)  # last path for hint; use total
        n_trades_total = int(np.sum([np.sum(g["y_pred"].to_numpy() > 0.5) for g in paths.values()]))
        hit_rate = float(np.mean(pnl_all > 0)) if len(pnl_all) else float("nan")
    else:
        per_trade_sharpe = float("nan")
        ann_sharpe = float("nan")
        n_trades_total = 0
        hit_rate = float("nan")

    # Always-take post-cost Sharpe (sanity check)
    pnls_always = []
    for pid, g in paths.items():
        pnls_always.append(g["signed_fwd_logret_5d_costed"].to_numpy().astype(float))
    pnl_always = np.concatenate(pnls_always) if pnls_always else np.array([])
    if len(pnl_always) > 30 and np.std(pnl_always, ddof=1) > 0:
        ann_sharpe_always = float(np.mean(pnl_always) / np.std(pnl_always, ddof=1) * np.sqrt(252.0 / H_PATH))
    else:
        ann_sharpe_always = float("nan")

    out = {
        "n_paths": int(n_paths),
        "n_trials_for_dsr": int(n_trials),
        "auc_paths_mean": float(np.nanmean(auc_arr)),
        "auc_paths": auc_arr.tolist(),
        "ic_signed_paths_mean": float(np.nanmean(ic_signed)),
        "ic_signed_paths": ic_signed.tolist(),
        "ic_unsigned_paths_mean": float(np.nanmean(ic_uns)),
        "ic_unsigned_paths": ic_uns.tolist(),
        "ic_costed_paths_mean": float(np.nanmean(ic_costed)),
        "ic_costed_paths": ic_costed.tolist(),
        "ir_signed": ir,
        "dsr_signed": dsr_signed_val,
        "dsr_signed_full": dsr_signed_d,
        "dsr_unsigned": dsr_uns_val,
        "dsr_unsigned_full": dsr_uns_d,
        "post_cost_sharpe_meta_gated": ann_sharpe,
        "post_cost_sharpe_always_take": ann_sharpe_always,
        "n_trades_meta_gated": n_trades_total,
        "hit_rate_meta_gated": hit_rate,
    }
    return out


SHIP_AUC = 0.55
SHIP_PATH_IC = 0.04
SHIP_DSR = 0.95
SHIP_SHARPE = 1.0


def ship_verdict(metrics: dict) -> str:
    auc = metrics.get("auc_paths_mean", float("nan"))
    ic = metrics.get("ic_signed_paths_mean", float("nan"))
    dsr = metrics.get("dsr_signed", float("nan"))
    shp = metrics.get("post_cost_sharpe_meta_gated", float("nan"))
    pred = (
        np.isfinite(auc) and auc >= SHIP_AUC and
        np.isfinite(ic) and ic >= SHIP_PATH_IC and
        np.isfinite(dsr) and dsr > SHIP_DSR and
        np.isfinite(shp) and shp > SHIP_SHARPE
    )
    return "SHIP" if pred else "DO_NOT_SHIP"


# ---------------------------------------------------------------------------
# Per-side pipeline (Experiments 1 / 3 / 4)
# ---------------------------------------------------------------------------

def build_per_side_data(
    side_name: str,
    side_module,
    *,
    pt: float = PT_MULT_LOCKED,
    sl: float = SL_MULT_LOCKED,
    vert: int = VERTICAL,
    ewma_span: int = EWMA_SPAN,
    extra_features: Optional[list[str]] = None,
    feature_universe: Optional[list[str]] = None,
    add_direction_as_feature: bool = False,
    time_decay_c: Optional[float] = None,
) -> dict:
    """Build (merged DataFrame, feat_cols) for one side under given calibration.

    Returns dict with: merged, feat_cols, labeled, weighted, ind_panel.
    """
    ind = load_indicator_panel()
    panel_close = load_panel_close()
    feat_mart = load_feature_mart()
    fm = feat_mart[["ticker", "date"] + [c for c in feat_mart.columns if c not in ("ticker", "date")]]

    # 1) trigger
    trig = side_module.triggers(ind, vertical=vert)
    # 2) labels
    labeled = directional_triple_barrier(
        trig, panel_close, pt_mult=pt, sl_mult=sl, vertical_bars=vert, ewma_span=ewma_span,
    )
    if len(labeled) == 0:
        return {"merged": pd.DataFrame(), "feat_cols": [], "labeled": labeled}
    # 3) weights
    weighted = sample_weights_for_triggers(labeled, panel_close)
    if time_decay_c is not None:
        weighted = apply_time_decay(weighted, c=time_decay_c)
    # 4) features
    if feature_universe is None:
        feat_cols = features_for_side(side_module.EXCLUDE_FEATURES)
    else:
        feat_cols = [f for f in feature_universe if f not in side_module.EXCLUDE_FEATURES]
    if extra_features:
        feat_cols = list(dict.fromkeys(feat_cols + list(extra_features)))

    # 5) merge feature mart by (ticker, date == trigger_bar)
    weighted = weighted.rename(columns={"trigger_bar": "date"})

    # We need fwd_logret_5d (5-bar forward log close).
    fwd_records = []
    for tkr, close in panel_close.items():
        lr = np.log(close).shift(-H_PATH) - np.log(close)
        fwd_records.append(pd.DataFrame({"ticker": tkr, "date": close.index, "fwd_logret_5d": lr.to_numpy()}))
    fwd_all = pd.concat(fwd_records, ignore_index=True)
    fwd_all["date"] = pd.to_datetime(fwd_all["date"])

    # Indicator panel might be needed for direction-as-feature variants
    base_cols = [c for c in feat_cols if c in fm.columns]
    ind_cols = [c for c in feat_cols if c in ind.columns and c not in fm.columns]

    merged = weighted[["ticker", "date", "direction", "t1", "weight", "meta_label", "ewma_sigma"]].copy()
    merged = merged.merge(fm[["ticker", "date"] + base_cols], on=["ticker", "date"], how="left")
    if ind_cols:
        merged = merged.merge(ind[["ticker", "date"] + ind_cols], on=["ticker", "date"], how="left")
    merged = merged.merge(fwd_all, on=["ticker", "date"], how="left")
    if add_direction_as_feature:
        merged["side_direction"] = merged["direction"].astype(float)
        feat_cols = list(feat_cols) + ["side_direction"]

    # Drop rows with any NaN in features / labels / fwd
    pre = len(merged)
    merged = merged.dropna(subset=feat_cols + ["meta_label", "weight", "fwd_logret_5d", "t1"]).reset_index(drop=True)
    post = len(merged)
    merged = attach_fwd_returns(merged)
    return {
        "merged": merged,
        "feat_cols": feat_cols,
        "labeled": labeled,
        "rows_dropped": int(pre - post),
        "weighted": weighted,
    }


# ---------------------------------------------------------------------------
# Convenience: full per-side run for an experiment
# ---------------------------------------------------------------------------

def run_side_experiment(
    side_name: str,
    side_module,
    out_dir: Path,
    log: logging.Logger,
    *,
    n_trials_for_dsr: int,
    pt: float = PT_MULT_LOCKED,
    sl: float = SL_MULT_LOCKED,
    add_direction_as_feature: bool = False,
    feature_universe: Optional[list[str]] = None,
    extra_features: Optional[list[str]] = None,
    time_decay_c: Optional[float] = None,
    save_predictions: bool = True,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    bundle = build_per_side_data(
        side_name, side_module,
        pt=pt, sl=sl,
        feature_universe=feature_universe,
        extra_features=extra_features,
        add_direction_as_feature=add_direction_as_feature,
        time_decay_c=time_decay_c,
    )
    merged = bundle["merged"]
    feat_cols = bundle["feat_cols"]
    if len(merged) < 50:
        log.warning(f"[{side_name}] insufficient rows ({len(merged)}); skipping")
        return {"side": side_name, "error": "insufficient rows", "n_rows": int(len(merged))}
    pos = int((merged["meta_label"] == 1).sum())
    neg = int((merged["meta_label"] == 0).sum())
    log.info(f"[{side_name}] n_rows={len(merged)} pos={pos} neg={neg} pos_frac={pos/max(1,len(merged)):.4f} feats={len(feat_cols)}")

    preds, fold_rows = run_cpcv(merged, feat_cols, log, side_name)
    if len(preds) == 0:
        log.warning(f"[{side_name}] no predictions produced")
        return {"side": side_name, "error": "no predictions"}
    metrics = evaluate_paths(preds, n_trials=n_trials_for_dsr, log=log, side_name=side_name)
    metrics["side"] = side_name
    metrics["pt"] = pt
    metrics["sl"] = sl
    metrics["vertical"] = VERTICAL
    metrics["ewma_span"] = EWMA_SPAN
    metrics["n_features"] = len(feat_cols)
    metrics["features"] = feat_cols
    metrics["n_rows"] = int(len(merged))
    metrics["pos_frac"] = float(pos / max(1, len(merged)))
    metrics["add_direction_as_feature"] = bool(add_direction_as_feature)
    metrics["time_decay_c"] = time_decay_c
    metrics["wall_time_s"] = float(time.time() - t0)
    metrics["verdict"] = ship_verdict(metrics)

    if save_predictions:
        preds.to_parquet(out_dir / "predictions.parquet", index=False)
        pd.DataFrame(fold_rows).to_csv(out_dir / "cv_fold_table.csv", index=False)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    log.info(
        f"[{side_name}] DONE auc={metrics['auc_paths_mean']:.4f} "
        f"ic_signed={metrics['ic_signed_paths_mean']:.4f} "
        f"ic_costed={metrics['ic_costed_paths_mean']:.4f} "
        f"dsr={metrics['dsr_signed']:.4f} "
        f"sharpe_meta_gated={metrics['post_cost_sharpe_meta_gated']:.4f} "
        f"verdict={metrics['verdict']}"
    )
    return metrics


def append_manifest(milestone: str, run_id: str, n_trials: int, note: str) -> int:
    """Append a row to the cumulative trial manifest. Returns new cumulative n_trials."""
    ts = datetime.now(timezone.utc).isoformat()
    return append_trial_manifest(
        manifest_path=str(TRIAL_MANIFEST),
        timestamp=ts,
        milestone=milestone,
        run_id=run_id,
        n_cells=int(n_trials),
        notes=note,
    )
