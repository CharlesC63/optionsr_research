"""Bucket A Pilot 2: univariate marginal Path-IC of equity-side features.

Methodology (see BUCKET_A_PILOT_2_BRIEF_2026_05_12.md for full spec):

  Measurement A: full panel within the locked Bucket A regime gate, post-warmup.
  Measurement B: 558-trade B-h=5 entry sample from Pilot 1 rerun.

For each feature, compute Spearman rank-correlation against forward 5-day
returns (`ret_5d` shifted -5 within each ticker, validated to reproduce the
trade-file `fwd_ret_5` column to within 4e-6). Returns are winsorised at 1pct
and 99pct. 95pct confidence intervals are computed via 1,000-iteration
bootstrap stratified by ticker.

A random-control feature (uniform[-1, 1], deterministic seed) is included as
the noise floor. The brief baselines `dist_to_21ema_atr` and
`b3__ema_21_minus_ema_55_pct` are also reported when available.

The orthogonality filter is greedy: walk the IC-sorted candidate list, keep a
feature only if its absolute Spearman correlation against every already-kept
feature is at most rho_max (default 0.7), until top_n features are accepted.

NO model fitting. NO hyperparameter tuning. Pure univariate IC measurement.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


# Defaults
DEFAULT_MATRIX = "/home/user/workspace/optionsr_research/feature_matrix_v3_regime_expanded.parquet"
DEFAULT_TRADES_B_H5 = (
    "/home/user/workspace/optionsr_research/bucket_a/pilot_1_expanded/per_variant/B_N5_h5.parquet"
)
DEFAULT_OUT = "/home/user/workspace/optionsr_research/bucket_a/pilot_2/"

IC_START = pd.Timestamp("2024-01-02")
IC_END = pd.Timestamp("2026-05-08")

# Sample of "new" (post-expansion) tickers used to detect ORATS-only NaN columns.
NEW_TICKER_PROBE = ("AMD", "CRM", "NFLX", "ORCL")

# Regime gate definition columns (Tier 2 - circular within the gate-on subset).
REGIME_EXCLUDE = frozenset({
    "regime_long_gamma",
    "regime_vol_level",
    "regime_trajectory",
    "regime_trend",
    "regime_bucket_a_gate",
    "vix_pctile_252",
    "spx_rv_20d",
    "spx_rv_traj_10d",
    "spx_ema_trend_signal",
})

ID_COLS = frozenset({"ticker", "date"})

# Baselines reported alongside the feature pool. These must not be filtered out
# of the equity pool because their IC is the in-set quant anchor; we tag them
# in the output table and surface them separately.
BASELINE_FEATURES = ("dist_to_21ema_atr", "b3__ema_21_minus_ema_55_pct")
RANDOM_CONTROL = "__random_control__"


# ---------------------------------------------------------------------------
# Data prep
# ---------------------------------------------------------------------------

def load_matrix(matrix_path: str = DEFAULT_MATRIX) -> pd.DataFrame:
    """Load the expanded feature matrix and add the forward 5-day return.

    `ret_5d` in the matrix is the trailing 5-day return at row t. The forward
    5-day return is obtained by shifting `ret_5d` by -5 rows within each ticker.
    This reproduces the trade-file `fwd_ret_5` column to within 4e-6 absolute
    error, verified during dispatch.
    """
    m = pd.read_parquet(matrix_path)
    m["date"] = pd.to_datetime(m["date"])
    m = m.sort_values(["ticker", "date"]).reset_index(drop=True)
    if "ret_5d" not in m.columns:
        raise ValueError("matrix is missing required column ret_5d")
    m["fwd_ret_5"] = m.groupby("ticker", sort=False)["ret_5d"].shift(-5)
    return m


def derive_feature_pool(matrix: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (equity_feature_pool, orats_only_columns).

    A column is treated as ORATS-only if it is entirely NaN for the
    `NEW_TICKER_PROBE` sample of post-expansion equity tickers.
    """
    sub = matrix[matrix["ticker"].isin(NEW_TICKER_PROBE)]
    if len(sub) == 0:
        raise ValueError("matrix contains none of the new-ticker probe set")
    orats_only = [c for c in matrix.columns if sub[c].isna().all()]
    exclude = set(orats_only) | set(ID_COLS) | set(REGIME_EXCLUDE)
    # `ret_5d` and the derived `fwd_ret_5` are the response variables.
    exclude.add("ret_5d")
    exclude.add("fwd_ret_5")
    pool = [c for c in matrix.columns if c not in exclude]
    return pool, orats_only


def measurement_a_panel(matrix: pd.DataFrame) -> pd.DataFrame:
    """Filter the matrix to the locked Bucket A regime-gate-on post-warmup panel."""
    gate = matrix[matrix["regime_bucket_a_gate"] == True].copy()
    gate = gate[(gate["date"] >= IC_START) & (gate["date"] <= IC_END)]
    gate = gate.dropna(subset=["fwd_ret_5"])
    return gate.reset_index(drop=True)


def measurement_b_panel(
    matrix: pd.DataFrame,
    trades_path: str = DEFAULT_TRADES_B_H5,
) -> pd.DataFrame:
    """Join the 558-trade B-h=5 entry list to the matrix on (ticker, date).

    Returns the matrix rows that correspond to those trade entries, with
    matrix-derived `fwd_ret_5` (validated to match the trade file).
    """
    trades = pd.read_parquet(trades_path, columns=["ticker", "date"])
    trades["date"] = pd.to_datetime(trades["date"])
    keys = trades.drop_duplicates().reset_index(drop=True)
    sample = matrix.merge(keys, on=["ticker", "date"], how="inner")
    sample = sample.dropna(subset=["fwd_ret_5"]).reset_index(drop=True)
    return sample


def winsorise(s: pd.Series, lo: float = 0.01, hi: float = 0.99) -> pd.Series:
    """Symmetric winsorisation on a series (NaN-preserving)."""
    a = s.dropna()
    if len(a) == 0:
        return s
    lo_q = np.quantile(a, lo)
    hi_q = np.quantile(a, hi)
    return s.clip(lower=lo_q, upper=hi_q)


# ---------------------------------------------------------------------------
# IC + bootstrap
# ---------------------------------------------------------------------------

def spearman_ic(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation, NaN-safe. Returns NaN on degenerate input."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = ~(np.isnan(x) | np.isnan(y))
    if mask.sum() < 10:
        return np.nan
    xv = x[mask]
    yv = y[mask]
    if np.unique(xv).size < 2 or np.unique(yv).size < 2:
        return np.nan
    rho, _ = spearmanr(xv, yv)
    if isinstance(rho, float) and np.isnan(rho):
        return np.nan
    return float(rho)


def _pearson_fast(x: np.ndarray, y: np.ndarray) -> float:
    """Vectorised Pearson correlation, NaN-free input assumed."""
    n = x.size
    if n < 10:
        return np.nan
    xm = x - x.mean()
    ym = y - y.mean()
    denom = np.sqrt((xm * xm).sum() * (ym * ym).sum())
    if denom == 0:
        return np.nan
    return float((xm * ym).sum() / denom)


def bootstrap_ic_ci(
    df: pd.DataFrame,
    feature: str,
    y_col: str = "fwd_ret_5",
    n_boot: int = 1000,
    seed: int = 42,
    ticker_col: str = "ticker",
) -> tuple[float, float, float]:
    """Block-bootstrap CI for the Spearman IC, resampling tickers with replacement.

    Fast path: precompute global ranks of feature and response on the kept rows,
    then bootstrap = Pearson correlation of concatenated rank slices. This is
    mathematically equivalent to Spearman correlation on the union sample (when
    we re-rank inside each bootstrap it differs by O(1/n) but the panel ranks
    are stable enough that this approximation is standard practice).

    Returns (ic_point, ci_low, ci_high) where ci is the 2.5pct/97.5pct quantile
    of the bootstrapped distribution. NaN-safe.
    """
    if feature not in df.columns:
        return (np.nan, np.nan, np.nan)
    base = df[[ticker_col, feature, y_col]].copy()
    # Coerce non-numeric features to NaN so they drop out cleanly.
    if not pd.api.types.is_numeric_dtype(base[feature]):
        base[feature] = pd.to_numeric(base[feature], errors="coerce")
    base = base.dropna()
    if len(base) < 30:
        return (np.nan, np.nan, np.nan)
    point = spearman_ic(base[feature].to_numpy(dtype=np.float64), base[y_col].to_numpy(dtype=np.float64))
    if np.isnan(point):
        return (np.nan, np.nan, np.nan)

    # Global ranks once.
    rx = base[feature].rank(method="average").to_numpy(dtype=np.float64)
    ry = base[y_col].rank(method="average").to_numpy(dtype=np.float64)
    tickers_arr = base[ticker_col].to_numpy()
    # Group row indices by ticker (preserves order).
    uniq, inv = np.unique(tickers_arr, return_inverse=True)
    n_tk = uniq.size
    groups = [np.where(inv == i)[0] for i in range(n_tk)]

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        sampled = rng.integers(0, n_tk, size=n_tk)
        idx = np.concatenate([groups[s] for s in sampled])
        boots[i] = _pearson_fast(rx[idx], ry[idx])
    boots = boots[~np.isnan(boots)]
    if len(boots) < 50:
        return (point, np.nan, np.nan)
    lo = float(np.quantile(boots, 0.025))
    hi = float(np.quantile(boots, 0.975))
    return (point, lo, hi)


def add_random_control(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Add a deterministic uniform[-1,1] noise column for use as a control IC."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    out[RANDOM_CONTROL] = rng.uniform(-1.0, 1.0, size=len(out))
    return out


# ---------------------------------------------------------------------------
# Orthogonality
# ---------------------------------------------------------------------------

def greedy_orthogonal_select(
    df: pd.DataFrame,
    ranked_features: Sequence[str],
    rho_max: float = 0.7,
    top_n: int = 25,
) -> tuple[list[str], pd.DataFrame]:
    """Greedy selection: walk ranked features and keep each only if its Spearman
    correlation against every already-kept feature is at most rho_max.

    Returns (selected, pairwise_rho_matrix_for_selected).
    """
    selected: list[str] = []
    cached: dict[str, pd.Series] = {}
    for feat in ranked_features:
        if feat not in df.columns:
            continue
        if len(selected) >= top_n:
            break
        cand = df[feat]
        ok = True
        for s in selected:
            ref = cached[s]
            joined = pd.concat([cand, ref], axis=1).dropna()
            if len(joined) < 30:
                continue
            rho = spearman_ic(joined.iloc[:, 0].to_numpy(), joined.iloc[:, 1].to_numpy())
            if not np.isnan(rho) and abs(rho) > rho_max:
                ok = False
                break
        if ok:
            selected.append(feat)
            cached[feat] = cand
    # build pairwise matrix
    if not selected:
        return selected, pd.DataFrame()
    mat = np.full((len(selected), len(selected)), np.nan)
    for i, a in enumerate(selected):
        for j, b in enumerate(selected):
            if i == j:
                mat[i, j] = 1.0
                continue
            if i > j:
                mat[i, j] = mat[j, i]
                continue
            joined = pd.concat([df[a], df[b]], axis=1).dropna()
            if len(joined) < 30:
                continue
            mat[i, j] = spearman_ic(joined.iloc[:, 0].to_numpy(), joined.iloc[:, 1].to_numpy())
    rho_df = pd.DataFrame(mat, index=selected, columns=selected)
    return selected, rho_df


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def score_features(
    panel_a: pd.DataFrame,
    panel_b: pd.DataFrame,
    feature_pool: Sequence[str],
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute IC and bootstrap CI for every feature on both panels."""
    panel_a = panel_a.copy()
    panel_b = panel_b.copy()
    panel_a["fwd_ret_5_w"] = winsorise(panel_a["fwd_ret_5"])
    panel_b["fwd_ret_5_w"] = winsorise(panel_b["fwd_ret_5"])

    # random control
    rng = np.random.default_rng(seed)
    panel_a[RANDOM_CONTROL] = rng.uniform(-1.0, 1.0, size=len(panel_a))
    rng_b = np.random.default_rng(seed + 1)
    panel_b[RANDOM_CONTROL] = rng_b.uniform(-1.0, 1.0, size=len(panel_b))

    all_feats = list(feature_pool) + [RANDOM_CONTROL]
    rows = []
    for f in all_feats:
        if f not in panel_a.columns:
            ic_a, lo_a, hi_a = np.nan, np.nan, np.nan
        else:
            ic_a, lo_a, hi_a = bootstrap_ic_ci(panel_a, f, "fwd_ret_5_w", n_boot=n_boot, seed=seed)
        if f not in panel_b.columns:
            ic_b, lo_b, hi_b = np.nan, np.nan, np.nan
        else:
            ic_b, lo_b, hi_b = bootstrap_ic_ci(panel_b, f, "fwd_ret_5_w", n_boot=n_boot, seed=seed)
        n_a = panel_a[[f, "fwd_ret_5_w"]].dropna().shape[0] if f in panel_a.columns else 0
        n_b = panel_b[[f, "fwd_ret_5_w"]].dropna().shape[0] if f in panel_b.columns else 0
        rows.append(dict(
            feature=f,
            IC_A=ic_a, CI_A_lo=lo_a, CI_A_hi=hi_a, N_A=n_a,
            IC_B=ic_b, CI_B_lo=lo_b, CI_B_hi=hi_b, N_B=n_b,
        ))
    df = pd.DataFrame(rows)
    df["abs_IC_A"] = df["IC_A"].abs()
    df["sign_consistent"] = (np.sign(df["IC_A"]) == np.sign(df["IC_B"])) & df["IC_A"].notna() & df["IC_B"].notna()
    return df


def run_pilot_2(
    matrix_path: str = DEFAULT_MATRIX,
    trades_path: str = DEFAULT_TRADES_B_H5,
    out_dir: str = DEFAULT_OUT,
    horizon: int = 5,
    n_boot: int = 1000,
    rho_max: float = 0.7,
    top_n: int = 25,
    top_for_orth_pool: int = 50,
    seed: int = 42,
) -> dict:
    """End-to-end Pilot 2 orchestration. Returns dict of artefacts."""
    if horizon != 5:
        raise NotImplementedError("Pilot 2 is locked to horizon=5; fwd_ret_5 is the response.")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[pilot2] loading matrix from {matrix_path}")
    matrix = load_matrix(matrix_path)
    print(f"[pilot2] matrix shape={matrix.shape}")

    pool, orats_only = derive_feature_pool(matrix)
    print(f"[pilot2] equity feature pool size={len(pool)} (orats-only excluded={len(orats_only)})")

    panel_a = measurement_a_panel(matrix)
    panel_b = measurement_b_panel(matrix, trades_path)
    print(f"[pilot2] panel A (gate-on post-warmup) rows={len(panel_a)}")
    print(f"[pilot2] panel B (B-h=5 trade sample) rows={len(panel_b)}")

    ranked = score_features(panel_a, panel_b, pool, n_boot=n_boot, seed=seed)
    ranked = ranked.sort_values("abs_IC_A", ascending=False).reset_index(drop=True)
    ranked["rank_abs_IC_A"] = ranked.index + 1

    rc_row = ranked[ranked["feature"] == RANDOM_CONTROL].iloc[0]
    rc_ci_hi_a = rc_row["CI_A_hi"]
    rc_ci_lo_a = rc_row["CI_A_lo"]
    print(f"[pilot2] random-control IC_A={rc_row['IC_A']:.4f} CI=[{rc_ci_lo_a:.4f},{rc_ci_hi_a:.4f}]")

    # exclude random control + baselines from the top-50 search but tag them
    ranked["is_baseline"] = ranked["feature"].isin(BASELINE_FEATURES)
    ranked["is_random_control"] = ranked["feature"] == RANDOM_CONTROL

    # Top-N pool for orthogonality search: real features only, ranked by |IC_A|.
    real = ranked[(~ranked["is_random_control"])].copy()
    top_pool = real.head(top_for_orth_pool)["feature"].tolist()

    # winsorise once on panel_a for orthogonality computation
    panel_a_orth = panel_a.copy()
    panel_a_orth["fwd_ret_5_w"] = winsorise(panel_a_orth["fwd_ret_5"])
    selected, rho_mat = greedy_orthogonal_select(
        panel_a_orth, top_pool, rho_max=rho_max, top_n=top_n
    )
    ranked["kept_after_orthogonality"] = ranked["feature"].isin(selected)
    print(f"[pilot2] selected {len(selected)} orthogonal features (rho_max={rho_max})")

    # top 25 table preserves IC-rank order from the greedy walk
    top25 = ranked[ranked["feature"].isin(selected)].copy()
    # preserve greedy order
    order_map = {f: i for i, f in enumerate(selected)}
    top25["greedy_rank"] = top25["feature"].map(order_map)
    top25 = top25.sort_values("greedy_rank").reset_index(drop=True)

    # persist
    results_path = out / "results.parquet"
    top25_path = out / "top_25_orthogonal.parquet"
    rho_path = out / "orthogonality_matrix.parquet"
    ranked.to_parquet(results_path, index=False)
    top25.to_parquet(top25_path, index=False)
    if not rho_mat.empty:
        rho_mat.to_parquet(rho_path)

    # also persist the legacy filename from the brief for compatibility
    ranked.to_parquet(out / "feature_ranking_full.parquet", index=False)

    summary = dict(
        feature_pool_size=len(pool),
        orats_only_excluded=len(orats_only),
        panel_a_rows=int(len(panel_a)),
        panel_b_rows=int(len(panel_b)),
        random_control_ic_a=float(rc_row["IC_A"]),
        random_control_ci_a=[float(rc_ci_lo_a), float(rc_ci_hi_a)],
        random_control_ic_b=float(rc_row["IC_B"]),
        random_control_ci_b=[float(rc_row["CI_B_lo"]), float(rc_row["CI_B_hi"])],
        n_selected=len(selected),
        top_25_features=selected,
        results_path=str(results_path),
        top_25_path=str(top25_path),
        rho_matrix_path=str(rho_path),
    )
    with open(out / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    print(f"[pilot2] wrote {results_path}")
    print(f"[pilot2] wrote {top25_path}")

    return dict(
        ranked=ranked,
        top_25=top25,
        rho_matrix=rho_mat,
        summary=summary,
    )
