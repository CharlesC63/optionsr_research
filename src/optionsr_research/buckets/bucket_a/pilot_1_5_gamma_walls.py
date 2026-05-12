"""Bucket A Pilot 1.5 — gamma-wall Tier 0 feature scoring on the ORATS-27 cohort.

Pure univariate Path-IC measurement against forward 5-day returns. No ML,
no tuning, no model fit. Each gamma-wall feature is measured for its
Spearman rank-correlation with the forward return inside the locked Bucket A
regime gate. Two measurements per feature:

    A) regime-gate-on continuous panel (primary)
    B) D-h=5 trade sample (supportive, lower confidence)

Reference baseline:  dist_to_21ema_atr  — equity-side Pilot 1 baseline.
Random control:      uniform[-1, 1] per row (seeded).

Success thresholds (per brief):
    STRONG: feature lifts Path-IC by >= 0.05 above baseline, 95% CI
            excludes 0 AND random control CI upper bound.
    WEAK:   Path-IC > 0.03, CI excludes 0, does not beat baseline.
    NO:     within 0.02 of random control IC, or CI includes 0.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from optionsr_research.buckets.bucket_a.pilot_1_baseline import (
    DEFAULT_PANEL_DIR,
    DEFAULT_PANEL_DIR_EXTRA,
    IC_END,
    IC_START,
    ORATS_27_TICKERS,
    attach_forward_returns,
    build_working_frame,
    hard_gate,
    trigger_mask,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_MATRIX = "/home/user/workspace/optionsr_research/feature_matrix_v3_regime_expanded.parquet"
DEFAULT_OUT_DIR = "/home/user/workspace/optionsr_research/bucket_a/pilot_1_5"

# Gamma-wall feature roster (per brief Tier 0 table).
# Each entry: (feature_name, derivation_kind, source_columns)
# Derivation kinds:
#   "passthrough"  — use the column as-is
#   "above_ema21"  — boolean: strike > ema_21
#   "key_strike"   — (close - max_gex_strike) / close
GAMMA_WALL_SPECS = [
    ("t0__call_wall_distance_pct", "passthrough", ["call_wall_distance_pct"]),
    ("t0__put_wall_distance_pct", "passthrough", ["put_wall_distance_pct"]),
    ("t0__gamma_flip_distance_pct", "passthrough", ["gamma_flip_distance_pct"]),
    ("t0__call_wall_above_21ema", "above_ema21", ["call_wall_strike", "b3__ema_21"]),
    ("t0__put_wall_above_21ema", "above_ema21", ["put_wall_strike", "b3__ema_21"]),
    ("t0__key_gamma_strike_distance", "key_strike", ["max_gex_strike", "close"]),
]

# Baseline + control comparators
BASELINE_FEATURE = "dist_to_21ema_atr"
RANDOM_FEATURE = "_random_uniform"

WINSOR_LOW = 0.01
WINSOR_HIGH = 0.99
BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 12345
RANDOM_SEED = 67890

HORIZON = 5

# Equity-side comparators for orthogonality check
EQUITY_REGIME_FEATURES = [
    "regime_vol_level",
    "regime_trajectory",
    "regime_trend",
]


# ---------------------------------------------------------------------------
# Feature derivation
# ---------------------------------------------------------------------------

def derive_dist_to_21ema_atr(df: pd.DataFrame) -> pd.Series:
    """Signed distance of close from ema_21 expressed in ATR_21 units."""
    return (df["close"] - df["b3__ema_21"]) / df["atr_21_derived"]


def derive_gamma_wall_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive all six Tier 0 gamma-wall features. Returns a DataFrame whose
    columns are the feature names (one row per input row, NaN where input
    columns are missing).
    """
    out = pd.DataFrame(index=df.index)
    for name, kind, srcs in GAMMA_WALL_SPECS:
        missing = [c for c in srcs if c not in df.columns]
        if missing:
            out[name] = np.nan
            continue
        if kind == "passthrough":
            out[name] = df[srcs[0]]
        elif kind == "above_ema21":
            strike_col, ema_col = srcs
            # Boolean cast as float (0.0 / 1.0) with NaN preserved
            cmp = df[strike_col] > df[ema_col]
            # When either operand is NaN keep NaN
            mask = df[strike_col].isna() | df[ema_col].isna()
            cmp = cmp.astype(float)
            cmp[mask] = np.nan
            out[name] = cmp
        elif kind == "key_strike":
            strike_col, close_col = srcs
            out[name] = (df[close_col] - df[strike_col]) / df[close_col]
        else:
            raise ValueError(f"Unknown derivation kind: {kind}")
    return out


# ---------------------------------------------------------------------------
# Sample construction
# ---------------------------------------------------------------------------

def restrict_to_orats_27(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["ticker"].isin(ORATS_27_TICKERS)].copy()


def regime_gate_panel(df: pd.DataFrame) -> pd.Series:
    """Measurement-A sample per brief: regime_bucket_a_gate==True AND EMA
    stack passes AND Keltner condition holds. The squeeze constraint is NOT
    applied here — that is what restricts to the discrete trade sample, and
    the brief explicitly asks for the larger in-setup environment.
    """
    ema_stack = (
        (df["b3__ema_8"] > df["b3__ema_21"]) &
        (df["b3__ema_21"] > df["b3__ema_34"]) &
        (df["b3__ema_34"] > df["b3__ema_55"]) &
        (df["b3__ema_55"] > df["ema_89_derived"])
    )
    keltner_zone = (df["close"] - df["b3__ema_21"]).abs() <= 1.0 * df["atr_21_derived"]
    regime = df["regime_bucket_a_gate"].fillna(False).astype(bool)
    return (ema_stack & keltner_zone & regime).fillna(False)


def trade_sample_mask(df: pd.DataFrame) -> pd.Series:
    """Measurement-B sample: D variant trades at horizon 5. Hard gate AND
    variant-D trigger.
    """
    gate = hard_gate(df)
    trig = trigger_mask(df, variant="D", n_bars=5)
    return (gate & trig).fillna(False)


def winsorize(s: pd.Series, low: float = WINSOR_LOW, high: float = WINSOR_HIGH) -> pd.Series:
    """Winsorize a 1-D series at the given quantiles. NaNs preserved."""
    if s.notna().sum() == 0:
        return s
    lo = s.quantile(low)
    hi = s.quantile(high)
    return s.clip(lower=lo, upper=hi)


# ---------------------------------------------------------------------------
# IC + bootstrap
# ---------------------------------------------------------------------------

def _spearman_ic(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman correlation, returning NaN on degenerate inputs."""
    if len(x) < 5:
        return float("nan")
    # Need at least 2 unique values in each
    if pd.Series(x).nunique(dropna=True) < 2 or pd.Series(y).nunique(dropna=True) < 2:
        return float("nan")
    rho, _ = spearmanr(x, y, nan_policy="omit")
    if rho is None or np.isnan(rho):
        return float("nan")
    return float(rho)


def bootstrap_ic(
    x: pd.Series,
    y: pd.Series,
    n: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Bootstrap (with replacement) the Spearman IC. Returns dict with point
    estimate, 95% CI lower/upper, sample size, and stderr.
    """
    df = pd.DataFrame({"x": x, "y": y}).dropna()
    n_obs = len(df)
    if n_obs < 5:
        return {
            "ic_point": float("nan"),
            "ic_ci_low": float("nan"),
            "ic_ci_high": float("nan"),
            "ic_stderr": float("nan"),
            "n_obs": n_obs,
        }
    rng = np.random.default_rng(seed)
    point = _spearman_ic(df["x"].to_numpy(), df["y"].to_numpy())
    samples = np.empty(n, dtype=float)
    idx_pool = np.arange(n_obs)
    for i in range(n):
        idx = rng.choice(idx_pool, size=n_obs, replace=True)
        samples[i] = _spearman_ic(df["x"].iloc[idx].to_numpy(), df["y"].iloc[idx].to_numpy())
    samples = samples[~np.isnan(samples)]
    if len(samples) < 10:
        return {
            "ic_point": point,
            "ic_ci_low": float("nan"),
            "ic_ci_high": float("nan"),
            "ic_stderr": float("nan"),
            "n_obs": n_obs,
        }
    ci_low = float(np.percentile(samples, 2.5))
    ci_high = float(np.percentile(samples, 97.5))
    return {
        "ic_point": point,
        "ic_ci_low": ci_low,
        "ic_ci_high": ci_high,
        "ic_stderr": float(np.std(samples, ddof=1)),
        "n_obs": n_obs,
    }


# ---------------------------------------------------------------------------
# Verdict
# ---------------------------------------------------------------------------

def classify_verdict(
    ic_point: float,
    ic_ci_low: float,
    ic_ci_high: float,
    baseline_ic: float,
    random_ic: float,
    random_ci_high: float,
) -> str:
    """Apply success thresholds. Sign-agnostic (uses absolute IC magnitude
    against the absolute baseline and random control)."""
    if np.isnan(ic_point) or np.isnan(ic_ci_low) or np.isnan(ic_ci_high):
        return "NO"
    ci_excludes_zero = (ic_ci_low > 0) or (ic_ci_high < 0)
    abs_ic = abs(ic_point)
    abs_base = abs(baseline_ic) if not np.isnan(baseline_ic) else 0.0
    abs_rand = abs(random_ic) if not np.isnan(random_ic) else 0.0
    abs_rand_hi = abs(random_ci_high) if not np.isnan(random_ci_high) else 0.0

    lift_over_baseline = abs_ic - abs_base
    if (
        ci_excludes_zero
        and lift_over_baseline >= 0.05
        and abs_ic > abs_rand_hi
    ):
        return "STRONG"
    if ci_excludes_zero and abs_ic > 0.03 and abs_ic > abs_rand + 0.01:
        return "WEAK"
    if abs_ic <= abs_rand + 0.02 or not ci_excludes_zero:
        return "NO"
    return "WEAK"


# ---------------------------------------------------------------------------
# Pilot 1.5 driver
# ---------------------------------------------------------------------------

def run_pilot_1_5(
    matrix_path: str = DEFAULT_MATRIX,
    horizon: int = HORIZON,
    out_dir: str = DEFAULT_OUT_DIR,
    panel_dir: str = DEFAULT_PANEL_DIR,
    panel_dir_extra: str = DEFAULT_PANEL_DIR_EXTRA,
    bootstrap_n: int = BOOTSTRAP_N,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    random_seed: int = RANDOM_SEED,
) -> dict:
    """Full Pilot 1.5 run. Returns dict with results table + summary fields.
    Side effect: writes results.parquet to out_dir.
    """
    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)

    # 1. Build the working frame and restrict to ORATS-27 cohort.
    df = build_working_frame(
        matrix_path=matrix_path,
        panel_dir=panel_dir,
        panel_dir_extra=panel_dir_extra,
    )
    df = restrict_to_orats_27(df)

    # 2. Attach forward returns at horizon h.
    df = attach_forward_returns(df, horizons=[horizon])

    # 3. Restrict to IC measurement window post-warmup.
    in_win = (df["date"] >= IC_START) & (df["date"] <= IC_END)
    df = df[in_win].reset_index(drop=True)

    # 4. Compute derived gamma-wall features + baseline + random control.
    feat = derive_gamma_wall_features(df)
    df = pd.concat([df.reset_index(drop=True), feat.reset_index(drop=True)], axis=1)
    df[BASELINE_FEATURE] = derive_dist_to_21ema_atr(df)
    rng = np.random.default_rng(random_seed)
    df[RANDOM_FEATURE] = rng.uniform(-1.0, 1.0, size=len(df))

    # 5. Build the two samples.
    gate = regime_gate_panel(df).fillna(False)
    trade = trade_sample_mask(df).fillna(False)
    has_fwd = df[f"fwd_ret_{horizon}"].notna()

    # Winsorize forward returns within IC window once (panel-wide), as per brief
    df[f"fwd_ret_{horizon}_winsor"] = winsorize(df[f"fwd_ret_{horizon}"])

    sample_a = df[gate & has_fwd].copy()
    sample_b = df[trade & has_fwd].copy()

    y_col = f"fwd_ret_{horizon}_winsor"

    # 6. Score each feature on both samples.
    feature_names = [s[0] for s in GAMMA_WALL_SPECS] + [BASELINE_FEATURE, RANDOM_FEATURE]
    rows = []
    # Pre-compute random IC + CI on sample A for verdict
    rand_a = bootstrap_ic(sample_a[RANDOM_FEATURE], sample_a[y_col], n=bootstrap_n, seed=bootstrap_seed)
    base_a = bootstrap_ic(sample_a[BASELINE_FEATURE], sample_a[y_col], n=bootstrap_n, seed=bootstrap_seed + 1)

    for fname in feature_names:
        res_a = bootstrap_ic(sample_a[fname], sample_a[y_col], n=bootstrap_n, seed=bootstrap_seed + hash(fname) % 10000)
        res_b = bootstrap_ic(sample_b[fname], sample_b[y_col], n=bootstrap_n, seed=bootstrap_seed + hash(fname + "B") % 10000)
        verdict = classify_verdict(
            res_a["ic_point"],
            res_a["ic_ci_low"],
            res_a["ic_ci_high"],
            base_a["ic_point"],
            rand_a["ic_point"],
            rand_a["ic_ci_high"],
        )
        rows.append({
            "feature": fname,
            "sample_a_ic": res_a["ic_point"],
            "sample_a_ci_low": res_a["ic_ci_low"],
            "sample_a_ci_high": res_a["ic_ci_high"],
            "sample_a_stderr": res_a["ic_stderr"],
            "sample_a_n": res_a["n_obs"],
            "sample_b_ic": res_b["ic_point"],
            "sample_b_ci_low": res_b["ic_ci_low"],
            "sample_b_ci_high": res_b["ic_ci_high"],
            "sample_b_n": res_b["n_obs"],
            "baseline_a_ic": base_a["ic_point"],
            "random_a_ic": rand_a["ic_point"],
            "random_a_ci_high": rand_a["ic_ci_high"],
            "ic_lift_over_baseline": res_a["ic_point"] - base_a["ic_point"]
                if not (np.isnan(res_a["ic_point"]) or np.isnan(base_a["ic_point"])) else float("nan"),
            "verdict": verdict,
        })

    results = pd.DataFrame(rows)
    results.to_parquet(out_dir_p / "results.parquet", index=False)

    # 7. Orthogonality matrix — gamma-wall feature vs equity-side regime features
    ortho_cols = [s[0] for s in GAMMA_WALL_SPECS] + [BASELINE_FEATURE] + EQUITY_REGIME_FEATURES
    ortho_cols = [c for c in ortho_cols if c in df.columns]
    ortho_sub = sample_a[ortho_cols].copy()
    # For ordinal regime cols, encode strings via deterministic ordering.
    # regime_vol_level: LOW < MID < HIGH (1,2,3); regime_trajectory: DOWN<FLAT<UP; regime_trend similar.
    regime_ordinal_maps = {
        "regime_vol_level": {"LOW": 1, "MID": 2, "HIGH": 3},
        "regime_trajectory": {"COMPRESSING": 1, "STABLE": 2, "EXPANDING": 3,
                              "DOWN": 1, "FLAT": 2, "UP": 3},
        "regime_trend": {"DOWN": 1, "FLAT": 2, "UP": 3,
                         "BEAR": 1, "SIDEWAYS": 2, "BULL": 3},
    }
    for c in EQUITY_REGIME_FEATURES:
        if c not in ortho_sub.columns:
            continue
        if ortho_sub[c].dtype == "object" or pd.api.types.is_string_dtype(ortho_sub[c]):
            mapper = regime_ordinal_maps.get(c, {})
            mapped = ortho_sub[c].map(mapper)
            if mapped.notna().sum() == 0:
                # fallback to categorical codes
                codes = pd.Categorical(ortho_sub[c]).codes.astype(float)
                codes[codes < 0] = np.nan
                ortho_sub[c] = codes
            else:
                ortho_sub[c] = mapped.astype(float)
    # Drop any remaining non-numeric columns defensively
    numeric_cols = [c for c in ortho_sub.columns if pd.api.types.is_numeric_dtype(ortho_sub[c])]
    ortho_mat = ortho_sub[numeric_cols].corr(method="spearman")
    ortho_mat.to_parquet(out_dir_p / "orthogonality.parquet")

    # 8. Cohort + sample-size diagnostics
    diagnostics = {
        "cohort_n_tickers": int(df["ticker"].nunique()),
        "cohort_rows_in_window": int(len(df)),
        "sample_a_rows": int(len(sample_a)),
        "sample_b_rows": int(len(sample_b)),
        "horizon": horizon,
        "winsor_window": (WINSOR_LOW, WINSOR_HIGH),
        "ic_start": str(IC_START.date()),
        "ic_end": str(IC_END.date()),
    }

    return {
        "results": results,
        "orthogonality": ortho_mat,
        "diagnostics": diagnostics,
    }


__all__ = [
    "GAMMA_WALL_SPECS",
    "BASELINE_FEATURE",
    "RANDOM_FEATURE",
    "derive_gamma_wall_features",
    "derive_dist_to_21ema_atr",
    "bootstrap_ic",
    "classify_verdict",
    "regime_gate_panel",
    "trade_sample_mask",
    "restrict_to_orats_27",
    "run_pilot_1_5",
]
