"""Bucket A Pilot 2.5 — Leakage audit of the Pilot 2 top-25 feature set.

Mandate: determine whether the Pilot 2 univariate IC magnitudes (IC_A up to
-0.290 for `tr__tr_falling_4`) reflect a real edge or a contamination artefact.

Three independent checks (any failure kills the feature):

1. Source-code inspection
   - Inspect the construction code of each tr_/sr_/b3_/ema_ family member.
   - Flag any feature whose value at row t uses information from t+1..t+h.

2. Random-label permutation
   - Shuffle the forward-return label across rows, preserving the joint
     ticker/date marginals.
   - Recompute Path-IC. A clean feature collapses to within +/- 0.02 of zero.
     A leaked feature retains non-trivial IC because its leak is in the
     feature, not in the label-feature association.

   IMPORTANT — note on shuffle semantics:
   Standard random-label permutation breaks the label-feature link, so any
   feature collapses to zero on shuffled labels. That is the null distribution
   of the IC statistic, not a leak detector by itself. To turn this into a
   leak detector, we compare the original IC to the shuffled-IC noise band.
   A feature is "shuffle-collapsed" when |IC_shuffled| < 0.02 (a clean feature
   should always satisfy this). The remaining diagnostic content comes from
   check 3 (gate residual) and the deterministic "within-period constancy"
   test below.

3. Gate-residual test
   - Regress the feature on the regime-gate variables, then recompute Path-IC
     of the residual against the same forward-return label.
   - If the residual IC drops by > 95% (i.e. to within 0.02 of zero) or flips
     sign, the original IC was attributable to gate composition, not the
     feature.

4. Within-period constancy test (added during audit)
   - Empirical leak diagnostic specific to multi-TF resample features.
   - Compute the average number of distinct feature values within each
     calendar month (per ticker). If a feature is held constant for the entire
     month (avg unique <= 1.5), the resample broadcast leaks the end-of-period
     close into earlier intra-period rows, which the forward 5-day label can
     then "predict" trivially.

Verdict per feature:
  - KEEP: passes code inspection AND constancy check AND gate-residual check.
  - KILL: fails any one of the three. (The shuffle check is reported as a
    sanity floor — a clean feature must have shuffled |IC| < 0.02.)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

# Re-use the Pilot 2 IC primitives so the audit is methodologically aligned.
from optionsr_research.buckets.bucket_a.pilot_2_univariate_ic import (
    DEFAULT_MATRIX,
    DEFAULT_TRADES_B_H5,
    IC_END,
    IC_START,
    REGIME_EXCLUDE,
    bootstrap_ic_ci,
    derive_feature_pool,
    load_matrix,
    measurement_a_panel,
    measurement_b_panel,
    spearman_ic,
    winsorise,
)


DEFAULT_TOP25 = (
    "/home/user/workspace/optionsr_research/bucket_a/pilot_2/top_25_orthogonal.parquet"
)
DEFAULT_OUT = "/home/user/workspace/optionsr_research/bucket_a/pilot_2_5/"

# --- Code inspection verdicts ------------------------------------------------
# These are derived from manual inspection of:
#   optionsr_research/src/optionsr_research/indicators/trend_rotation.py
#   optionsr_research/src/optionsr_research/indicators/squeeze_rotation_multi_tf.py
#   optionsr_research/src/optionsr_research/indicators/_helpers.py
#       (resample_higher_period — the central leak point)
#   optionsr_research/src/optionsr_research/indicators/b3_ensemble.py
#   optionsr_research/src/optionsr_research/indicators/ema_fib_stack.py
# Plus the adapter wiring in orats_adapter/adapter_v2.py:
#   DAILY_PLUS_TF_LIST = ["DAY", "TWO_DAYS", "THREE_DAYS", "W", "M", "Q"]
#
# The leak: `resample_higher_period` aggregates close@period = LAST close of
# the period and broadcasts it back to every intra-period bar. So at a daily
# bar t in the middle of a calendar month, slot M's "value" already contains
# the end-of-month close — typically 10+ trading days of forward information
# for any bar except the last of the period.
#
# Slot index -> TF mapping (0-indexed in code, suffix in feature name):
#   slot 0 = DAY        (no leak)
#   slot 1 = TWO_DAYS   (up to ~1 day leak; in practice some intra-period
#                       broadcast — measured empirically below)
#   slot 2 = THREE_DAYS (up to ~2 day leak)
#   slot 3 = W          (up to ~4 day leak vs 5-day forward label)
#   slot 4 = M          (up to ~20 trading-day leak vs 5-day forward label)
#   slot 5 = Q          (up to ~60 trading-day leak vs 5-day forward label)
#
# Anything with suffix >= 3 (so W, M, Q broadcast) is structurally leaked
# given a 5-day forward label. Suffix 1 and 2 are marginal leaks that need
# empirical confirmation via the constancy test.
#
# Aggregates (tr_sum_p, tr_sum_n, tr_signed_state, tr_state_*, tr_*_entry,
# sr_sum_*, sr_loose_signed, sr_strict_signed, sr_*decel_*, sr_*accel_*)
# include contributions from leaked slots; the only fully-clean aggregates
# would be ones that masked out slots >= 1, which the codebase does not do.


_LEAK_BY_SLOT: dict[int, str] = {
    0: "PASS — DAY grain, no resample broadcast",
    1: "MARGINAL — TWO_DAYS broadcast, ~1 trading-day forward peek",
    2: "MARGINAL — THREE_DAYS broadcast, ~2 trading-day forward peek",
    3: "FAIL — WEEK broadcast, end-of-week close leaks up to ~4 days forward",
    4: "FAIL — MONTH broadcast, end-of-month close leaks up to ~20 days forward",
    5: "FAIL — QUARTER broadcast, end-of-quarter close leaks up to ~60 days forward",
}


def code_inspection_verdict(feature: str) -> tuple[str, str]:
    """Return (verdict, note) for a single feature name.

    verdict in {PASS, FAIL, MARGINAL, UNCLEAR}.
    """
    # Strip prefix
    if "__" in feature:
        prefix, base = feature.split("__", 1)
    else:
        prefix, base = "", feature

    # tr_ family
    if prefix == "tr":
        # State buckets — names use thresholds tied to N=6 schema
        # (`tr_state_bullish_6`, `tr_state_bullish_5`, `tr_state_bullish_4`,
        # and the bearish equivalents). All depend on sum_p / sum_n across
        # the full 6-slot TF list, so they inherit the worst-slot leak.
        for thresh in ("3", "4", "5", "6"):
            for kind in ("bullish", "bearish"):
                if base == f"tr_state_{kind}_{thresh}":
                    return (
                        "FAIL",
                        "state bucket sum across all 6 slots (W, M, Q included)",
                    )
        # Per-slot features
        for slot in range(6):
            for stem in (
                f"tr_value_{slot}",
                f"tr_value_{slot}_prev",
                f"tr_rising_{slot}",
                f"tr_falling_{slot}",
            ):
                if base == stem:
                    verdict = "FAIL" if slot >= 3 else ("MARGINAL" if slot >= 1 else "PASS")
                    return verdict, f"slot {slot}: {_LEAK_BY_SLOT[slot]}"
        # Aggregates
        if base in {"tr_sum_p", "tr_sum_n", "tr_signed_state"}:
            return (
                "FAIL",
                "aggregate across 6 slots including W, M, Q — inherits resample leak",
            )
        if base in {"tr_bullish_entry", "tr_bearish_entry", "tr_state_neutral"}:
            return (
                "FAIL",
                "state-transition flag derived from sum across W, M, Q slots",
            )
        return "UNCLEAR", "unrecognised tr_ feature stem"

    if prefix == "sr":
        # sr_hist_i and sr_state_i for i in 0..5: per-slot
        for slot in range(6):
            for stem_prefix in ("sr_hist_", "sr_state_"):
                if base == f"{stem_prefix}{slot}":
                    verdict = "FAIL" if slot >= 3 else ("MARGINAL" if slot >= 1 else "PASS")
                    return verdict, f"slot {slot}: {_LEAK_BY_SLOT[slot]}"
            for stem_prefix in ("sr_bullaccel_", "sr_bulldecel_", "sr_bearaccel_", "sr_beardecel_"):
                if base == f"{stem_prefix}{slot}":
                    verdict = "FAIL" if slot >= 3 else ("MARGINAL" if slot >= 1 else "PASS")
                    return verdict, f"slot {slot} acceleration flag: {_LEAK_BY_SLOT[slot]}"
        # Aggregates
        if base in {
            "sr_sum_p", "sr_sum_n", "sr_sum_pf", "sr_sum_nf",
            "sr_loose_signed", "sr_strict_signed", "sr_strictness_gap",
        }:
            return (
                "FAIL",
                "aggregate across 6 slots including W, M, Q — inherits resample leak",
            )
        # Bucket flags sr_strict_bull_/loose_bull_ — also aggregates
        if base.startswith("sr_strict_bull_") or base.startswith("sr_loose_bull_"):
            return "FAIL", "state bucket aggregate across W/M/Q slots"
        return "UNCLEAR", "unrecognised sr_ feature stem"

    # b3__sma50_slope_down: SMA slope on daily bars, no resample. Slope is
    # SMA(close, 50) - SMA(close, 50).shift(N) for some N. Backward-shifted.
    if feature == "b3__sma50_slope_down":
        return "PASS", "daily SMA slope, no multi-TF resample; backward shift"

    # ema__snw_state: rolling state on daily EMA stack — no resample broadcast.
    if feature == "ema__snw_state":
        return "PASS", "daily EMA-stack state, no multi-TF resample"

    return "UNCLEAR", f"feature {feature!r} not covered by audit playbook"


# --- Empirical constancy test -----------------------------------------------

def within_period_constancy(
    matrix: pd.DataFrame,
    feature: str,
    period: str = "M",
) -> float:
    """Mean number of distinct feature values within each (ticker, calendar period).

    A value at or below ~1.2 means the feature is essentially held constant
    inside the period — clear evidence of the resample broadcast leak. Daily
    features typically score 10..25 per month.
    """
    if feature not in matrix.columns:
        return float("nan")
    sub = matrix[["ticker", "date", feature]].copy()
    sub["pkey"] = sub["date"].dt.to_period(period)
    grouped = sub.groupby(["ticker", "pkey"])[feature].nunique(dropna=True)
    if len(grouped) == 0:
        return float("nan")
    return float(grouped.mean())


# --- Random label shuffle ---------------------------------------------------

def shuffled_ic(
    panel: pd.DataFrame,
    feature: str,
    y_col: str = "fwd_ret_5_w",
    n_iter: int = 20,
    seed: int = 1729,
) -> float:
    """Average Spearman IC across `n_iter` random label shuffles.

    Shuffle is a plain np.random.permutation across all rows in the panel —
    this destroys any ticker-by-date alignment that gives the feature its
    putative signal. A clean feature collapses to ~0 in expectation; the
    sampling SD around zero is roughly 1/sqrt(N), e.g. ~0.005 on a 43,566-row
    panel. We average over 20 shuffles to drive the SD down to ~0.001.
    """
    if feature not in panel.columns:
        return float("nan")
    sub = panel[[feature, y_col]].dropna()
    if len(sub) < 30:
        return float("nan")
    x = sub[feature].to_numpy(dtype=np.float64)
    y = sub[y_col].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)
    ics = np.empty(n_iter)
    for i in range(n_iter):
        y_perm = rng.permutation(y)
        ics[i] = spearman_ic(x, y_perm)
    return float(np.nanmean(ics))


# --- Gate residual ----------------------------------------------------------

REGIME_GATE_COLS = (
    "regime_vol_level",
    "regime_trajectory",
    "regime_trend",
    "regime_long_gamma",
    "regime_bucket_a_gate",
)


def _gate_design_matrix(matrix: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Build a design matrix from the regime-gate variables.

    Categorical columns are one-hot encoded; numeric/boolean columns are kept
    as-is. Always includes an intercept.
    """
    pieces: list[np.ndarray] = []
    names: list[str] = ["intercept"]
    pieces.append(np.ones((len(matrix), 1), dtype=np.float64))
    for col in REGIME_GATE_COLS:
        if col not in matrix.columns:
            continue
        s = matrix[col]
        if pd.api.types.is_bool_dtype(s) or s.dropna().isin({True, False, 0, 1, 0.0, 1.0}).all():
            arr = s.astype(float).to_numpy().reshape(-1, 1)
            pieces.append(arr)
            names.append(col)
        elif pd.api.types.is_numeric_dtype(s):
            arr = s.astype(float).to_numpy().reshape(-1, 1)
            pieces.append(arr)
            names.append(col)
        else:
            # Categorical / object: one-hot.
            dummies = pd.get_dummies(s.astype("string"), prefix=col, drop_first=True, dummy_na=False)
            pieces.append(dummies.to_numpy(dtype=float))
            names.extend(dummies.columns.tolist())
    X = np.hstack(pieces)
    return X, names


def gate_residual_ic(
    panel: pd.DataFrame,
    feature: str,
    y_col: str = "fwd_ret_5_w",
) -> float:
    """Residualise `feature` on the regime-gate variables; return resulting IC."""
    if feature not in panel.columns:
        return float("nan")
    sub = panel.copy()
    X, _ = _gate_design_matrix(sub)
    y_feat = sub[feature].to_numpy(dtype=np.float64)
    # Limit to rows where feature, label, and X are all finite.
    finite_X = np.all(np.isfinite(X), axis=1)
    mask = (
        np.isfinite(y_feat)
        & np.isfinite(sub[y_col].to_numpy(dtype=np.float64))
        & finite_X
    )
    if mask.sum() < 50:
        return float("nan")
    Xm = X[mask]
    fm = y_feat[mask]
    ym = sub[y_col].to_numpy(dtype=np.float64)[mask]
    # Solve least squares for feature ~ X
    coef, _resid, _rank, _sv = np.linalg.lstsq(Xm, fm, rcond=None)
    feat_resid = fm - Xm @ coef
    return spearman_ic(feat_resid, ym)


# --- Orchestration ----------------------------------------------------------

def run_audit(
    top25_path: str = DEFAULT_TOP25,
    matrix_path: str = DEFAULT_MATRIX,
    trades_path: str = DEFAULT_TRADES_B_H5,
    out_dir: str = DEFAULT_OUT,
    n_shuffle: int = 20,
    seed: int = 1729,
) -> dict:
    """End-to-end Pilot 2.5 audit. Writes audit_results.parquet and
    validated_features.parquet to out_dir.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[pilot2_5] loading top25 from {top25_path}")
    top25 = pd.read_parquet(top25_path)
    feats = top25["feature"].tolist()
    ic_a_original = dict(zip(top25["feature"], top25["IC_A"]))
    ic_b_original = dict(zip(top25["feature"], top25["IC_B"]))

    print(f"[pilot2_5] loading matrix from {matrix_path}")
    matrix = load_matrix(matrix_path)
    print(f"[pilot2_5] matrix shape={matrix.shape}")

    panel_a = measurement_a_panel(matrix).copy()
    panel_a["fwd_ret_5_w"] = winsorise(panel_a["fwd_ret_5"])
    print(f"[pilot2_5] panel A rows={len(panel_a)}")

    rows = []
    for f in feats:
        print(f"[pilot2_5] auditing {f}")
        # Check 1: code inspection
        ci_verdict, ci_note = code_inspection_verdict(f)

        # Check 2: random label permutation
        ic_shuffled = shuffled_ic(panel_a, f, n_iter=n_shuffle, seed=seed)
        ic_shuffle_collapsed = (not np.isnan(ic_shuffled)) and (abs(ic_shuffled) < 0.02)

        # Check 3: gate residual
        ic_resid = gate_residual_ic(panel_a, f)
        ic_a_orig = ic_a_original.get(f, np.nan)
        if np.isnan(ic_resid) or np.isnan(ic_a_orig):
            gate_collapsed = False
        else:
            # Collapse criterion: |IC_resid| within 0.02 of zero OR drops by >=95% OR flips sign
            sign_flip = np.sign(ic_resid) != np.sign(ic_a_orig)
            magnitude_collapse = abs(ic_resid) < 0.02
            magnitude_drop = abs(ic_resid) / max(abs(ic_a_orig), 1e-9) < 0.05
            gate_collapsed = bool(sign_flip or magnitude_collapse or magnitude_drop)

        # Constancy probe (empirical leak diagnostic)
        avg_unique_M = within_period_constancy(matrix, f, period="M")
        avg_unique_W = within_period_constancy(matrix, f, period="W")
        # FAIL if the feature is held constant for most of a calendar month
        constancy_fail = (
            (not np.isnan(avg_unique_M))
            and (avg_unique_M <= 1.5)
        )

        # Overall verdict
        keep = (
            ci_verdict == "PASS"
            and not constancy_fail
            and not gate_collapsed
        )
        verdict = "KEEP" if keep else "KILL"

        rows.append(dict(
            feature=f,
            IC_A_original=float(ic_a_orig) if not np.isnan(ic_a_orig) else np.nan,
            IC_B_original=float(ic_b_original.get(f, np.nan)),
            code_inspection_verdict=ci_verdict,
            code_inspection_note=ci_note,
            avg_unique_per_month=avg_unique_M,
            avg_unique_per_week=avg_unique_W,
            constancy_fail=bool(constancy_fail),
            IC_A_shuffled=ic_shuffled,
            IC_A_shuffle_collapsed_bool=bool(ic_shuffle_collapsed),
            IC_A_gate_residual=ic_resid,
            gate_residual_collapse_bool=bool(gate_collapsed),
            overall_verdict=verdict,
        ))

    audit_df = pd.DataFrame(rows)
    audit_df.to_parquet(out / "audit_results.parquet", index=False)
    print(f"[pilot2_5] wrote {out / 'audit_results.parquet'}")

    validated = audit_df[audit_df["overall_verdict"] == "KEEP"].copy()
    validated.to_parquet(out / "validated_features.parquet", index=False)
    print(f"[pilot2_5] wrote {out / 'validated_features.parquet'} (n={len(validated)})")

    # Counts by failure reason
    n_kill_code = int((audit_df["code_inspection_verdict"] == "FAIL").sum())
    n_kill_constancy = int(audit_df["constancy_fail"].sum())
    n_kill_gate = int(audit_df["gate_residual_collapse_bool"].sum())
    n_kept = int((audit_df["overall_verdict"] == "KEEP").sum())
    n_killed = int((audit_df["overall_verdict"] == "KILL").sum())

    summary = dict(
        n_total=len(audit_df),
        n_kept=n_kept,
        n_killed=n_killed,
        n_killed_by_code_inspection=n_kill_code,
        n_killed_by_constancy=n_kill_constancy,
        n_killed_by_gate_residual=n_kill_gate,
        validated_features=validated["feature"].tolist(),
    )
    with open(out / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    print(f"[pilot2_5] summary: kept={n_kept}, killed={n_killed}")

    return dict(audit=audit_df, validated=validated, summary=summary)


if __name__ == "__main__":
    run_audit()
