"""
Shared AFML gate helpers — extracted from
optionsr_research/bucket_a_spread_afml_gates/run.py (2026-05-12).

Imported by:
  - bucket_a_spread_afml_gates/run.py        (pre-expansion runner, post-extraction)
  - bucket_a_combined_afml_gates/run.py      (combined-universe runner)

Sharpe formula is locked:
    sharpe = (mean(rop) / std(rop, ddof=0)) * sqrt(252 / mean_hold_days)

All five gate evaluators here implement the same logic the pre-expansion
script used; the goal is binary parity, not "improvements".
"""
from __future__ import annotations

import math
from itertools import combinations
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats


# --------------------------------------------------------------------------- #
# Core metrics
# --------------------------------------------------------------------------- #
def sharpe_annualized(rop, hold_days) -> float:
    """(mean_rop / std_rop(ddof=0)) * sqrt(252 / mean_hold_days). Only formula."""
    rop = np.asarray(rop, dtype=float)
    hold_days = np.asarray(hold_days, dtype=float)
    if len(rop) < 2:
        return float("nan")
    sd = float(np.std(rop, ddof=0))
    if sd <= 0:
        return float("nan")
    mh = float(np.mean(hold_days))
    if mh <= 0:
        return float("nan")
    return float(np.mean(rop) / sd) * math.sqrt(252.0 / mh)


def hit_rate(rop) -> float:
    rop = np.asarray(rop, dtype=float)
    if len(rop) == 0:
        return float("nan")
    return float(np.mean(rop > 0))


def max_drawdown(rop: np.ndarray) -> float:
    """Simple sum-of-ROP equity curve max drawdown (in ROP units)."""
    rop = np.asarray(rop, dtype=float)
    if len(rop) == 0:
        return float("nan")
    eq = np.cumsum(rop)
    peak = np.maximum.accumulate(eq)
    dd = eq - peak
    return float(dd.min())


# --------------------------------------------------------------------------- #
# CPCV scaffolding
# --------------------------------------------------------------------------- #
def make_cpcv_folds(df: pd.DataFrame, n_folds: int) -> list[np.ndarray]:
    """Equal-size, contiguous, time-ordered folds (by entry_date)."""
    n = len(df)
    edges = np.linspace(0, n, n_folds + 1, dtype=int)
    return [np.arange(edges[i], edges[i + 1]) for i in range(n_folds)]


def cpcv_split_indices(folds: list[np.ndarray], k_test: int):
    """Yield (train_idx, test_idx, combo) for every C(N,k) combination."""
    all_idx = np.concatenate(folds)
    fold_id = np.zeros(len(all_idx), dtype=int)
    cursor = 0
    for fid, f in enumerate(folds):
        fold_id[cursor:cursor + len(f)] = fid
        cursor += len(f)
    for combo in combinations(range(len(folds)), k_test):
        test_mask = np.isin(fold_id, combo)
        yield np.where(~test_mask)[0], np.where(test_mask)[0], combo


def apply_embargo(df: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray,
                  embargo_days: int) -> np.ndarray:
    """Drop train rows within `embargo_days` of any test entry_date."""
    if embargo_days <= 0 or len(test_idx) == 0:
        return train_idx
    test_dates = df.loc[test_idx, "entry_date"].to_numpy()
    train_dates = df.loc[train_idx, "entry_date"].to_numpy()
    test_dates_sorted = np.sort(test_dates)
    embargo_ns = np.timedelta64(embargo_days, "D")
    keep = np.ones(len(train_idx), dtype=bool)
    for i, td in enumerate(train_dates):
        pos = np.searchsorted(test_dates_sorted, td)
        candidates = []
        if pos < len(test_dates_sorted):
            candidates.append(abs(test_dates_sorted[pos] - td))
        if pos > 0:
            candidates.append(abs(test_dates_sorted[pos - 1] - td))
        if candidates and min(candidates) <= embargo_ns:
            keep[i] = False
    return train_idx[keep]


def construct_cpcv_paths(folds, splits, k_test):
    """Lopez-de-Prado-style CPCV paths: C(N-1, k-1) paths total."""
    n_folds = len(folds)
    n_paths = math.comb(n_folds - 1, k_test - 1)
    fold_to_split_list = {f: [] for f in range(n_folds)}
    for s_idx, (_, _, combo) in enumerate(splits):
        for f in combo:
            fold_to_split_list[f].append(s_idx)
    paths = []
    for p in range(n_paths):
        path_assignments = {f: fold_to_split_list[f][p] for f in range(n_folds)}
        paths.append(path_assignments)
    return paths


def cpcv_per_split_metrics(trades: pd.DataFrame, n_folds: int, k_test: int):
    """Returns (folds, splits, per_split_records). Each split's test-set Sharpe + hit rate."""
    rop_all = trades["return_on_premium"].to_numpy()
    hold_all = trades["hold_days"].to_numpy()
    folds = make_cpcv_folds(trades, n_folds)
    splits = list(cpcv_split_indices(folds, k_test))
    per_split = []
    for split_idx, (tr_idx, te_idx, combo) in enumerate(splits):
        te_rop = rop_all[te_idx]
        te_hold = hold_all[te_idx]
        per_split.append({
            "split": split_idx,
            "test_folds": combo,
            "n_train": len(tr_idx),
            "n_test": len(te_idx),
            "test_sharpe": sharpe_annualized(te_rop, te_hold),
            "test_hit_rate": hit_rate(te_rop),
            "test_mean_rop": float(te_rop.mean()) if len(te_rop) else float("nan"),
            "test_std_rop": float(te_rop.std(ddof=0)) if len(te_rop) else float("nan"),
            "test_mean_hold": float(te_hold.mean()) if len(te_hold) else float("nan"),
        })
    return folds, splits, per_split


# --------------------------------------------------------------------------- #
# Gate 1 — CPCV-path Sharpe stability
# --------------------------------------------------------------------------- #
def gate1_cpcv_sharpe_stability(split_sharpes: np.ndarray, min_mean: float = 1.0):
    g1_mean = float(np.mean(split_sharpes))
    g1_std = float(np.std(split_sharpes, ddof=1))
    g1_pass = g1_mean >= min_mean
    return g1_pass, g1_mean, g1_std


# --------------------------------------------------------------------------- #
# Gate 2 — hit-rate stability
# --------------------------------------------------------------------------- #
def gate2_hit_rate_stability(split_hits: np.ndarray, headline_hit: float,
                             band: float = 0.05):
    within = np.abs(split_hits - headline_hit) <= band
    g2_pass = bool(np.all(within))
    return g2_pass, within


# --------------------------------------------------------------------------- #
# Gate 3 — IR of path Sharpes
# --------------------------------------------------------------------------- #
def gate3_information_ratio(mean_sharpe: float, std_sharpe: float, min_ir: float = 1.5):
    ir = mean_sharpe / std_sharpe if std_sharpe > 0 else float("nan")
    g3_pass = ir >= min_ir
    return g3_pass, ir


# --------------------------------------------------------------------------- #
# Gate 4 — Sharpe absolute + vs baseline
# --------------------------------------------------------------------------- #
def gate4_sharpe(sr_headline: float, min_abs: float = 1.0, baseline: float = 0.855):
    g4_pass = (sr_headline >= min_abs) and (sr_headline > baseline)
    return g4_pass, sr_headline


# --------------------------------------------------------------------------- #
# Gate 5a — Deflated Sharpe Ratio (Bailey / López de Prado)
# --------------------------------------------------------------------------- #
def deflated_sharpe_ratio(sr_observed: float, n_trials: int, sr_sample_std: float,
                          n_obs: int, skew: float = 0.0, kurt: float = 3.0):
    if n_trials < 2 or sr_sample_std <= 0 or n_obs < 5:
        return float("nan"), float("nan")
    emc = 0.5772156649
    e1 = (1 - emc) * stats.norm.ppf(1 - 1.0 / n_trials) + \
         emc * stats.norm.ppf(1 - 1.0 / (n_trials * math.e))
    sr_zero = sr_sample_std * e1
    denom = 1 - skew * sr_observed + (kurt - 1) / 4.0 * sr_observed ** 2
    if denom <= 0:
        return float("nan"), float(sr_zero)
    z = (sr_observed - sr_zero) * math.sqrt(n_obs - 1) / math.sqrt(denom)
    return float(stats.norm.cdf(z)), float(sr_zero)


def gate5a_dsr(sr_headline, n_trials, sr_sample_std, n_obs, skew, kurt,
               min_p: float = 0.95):
    dsr_p, sr_null_e = deflated_sharpe_ratio(
        sr_headline, n_trials, sr_sample_std, n_obs, skew=skew, kurt=kurt
    )
    g5a_pass = (not math.isnan(dsr_p)) and (dsr_p >= min_p)
    return g5a_pass, dsr_p, sr_null_e


# --------------------------------------------------------------------------- #
# Gate 5b — synthetic null via sign-flip
# --------------------------------------------------------------------------- #
def gate5b_signflip_null(rop_arr: np.ndarray, hold_arr: np.ndarray,
                         n_shuffles: int, sr_headline: float, seed: int):
    rng = np.random.default_rng(seed)
    n_total = len(rop_arr)
    records = []
    for s in range(n_shuffles):
        signs = rng.choice([-1.0, 1.0], size=n_total)
        s_rop = rop_arr * signs
        records.append({"shuffle": s, "sharpe": sharpe_annualized(s_rop, hold_arr)})
    null_df = pd.DataFrame(records)
    null_sr = null_df["sharpe"].to_numpy()
    null_p = float(np.mean(null_sr >= sr_headline))
    g5b_pass = null_p < 0.05
    return g5b_pass, null_p, null_df


# --------------------------------------------------------------------------- #
# Gate 5c — PBO via CSCV over λ_long sweep
# --------------------------------------------------------------------------- #
def gate5c_pbo(trades_headline: pd.DataFrame,
               lam_trades: dict,
               folds: list[np.ndarray],
               splits,
               n_folds: int,
               embargo_days: int):
    """
    For each split: pick the IS-winner λ (max train Sharpe across λ-cells), then
    measure if its OOS Sharpe is below the median OOS Sharpe of all λs (degraded=1).
    PBO = mean(degraded).
    """
    # Build fold date ranges from the headline cell ordering
    fold_date_ranges = []
    for f in folds:
        sub = trades_headline.iloc[f]
        fold_date_ranges.append((sub["entry_date"].min(), sub["entry_date"].max()))

    rows = []
    for split_idx, (_, _, combo) in enumerate(splits):
        test_fold_ids = set(combo)
        test_ranges = [fold_date_ranges[f] for f in test_fold_ids]
        train_ranges = [fold_date_ranges[f] for f in range(n_folds) if f not in test_fold_ids]

        def in_any_range(dates, ranges):
            m = np.zeros(len(dates), dtype=bool)
            for lo, hi in ranges:
                m |= (dates >= lo) & (dates <= hi)
            return m

        lam_is_oos = {}
        for lam, df in lam_trades.items():
            dts = df["entry_date"].to_numpy()
            tr_mask = in_any_range(dts, train_ranges)
            te_mask = in_any_range(dts, test_ranges)
            if embargo_days > 0 and te_mask.any():
                te_dates_sorted = np.sort(dts[te_mask])
                embargo_ns = np.timedelta64(embargo_days, "D")
                for i in np.where(tr_mask)[0]:
                    td = dts[i]
                    pos = np.searchsorted(te_dates_sorted, td)
                    cands = []
                    if pos < len(te_dates_sorted):
                        cands.append(abs(te_dates_sorted[pos] - td))
                    if pos > 0:
                        cands.append(abs(te_dates_sorted[pos - 1] - td))
                    if cands and min(cands) <= embargo_ns:
                        tr_mask[i] = False
            tr = df.iloc[tr_mask]
            te = df.iloc[te_mask]
            sr_tr = sharpe_annualized(tr["return_on_premium"].to_numpy(),
                                      tr["hold_days"].to_numpy()) if len(tr) >= 5 else float("nan")
            sr_te = sharpe_annualized(te["return_on_premium"].to_numpy(),
                                      te["hold_days"].to_numpy()) if len(te) >= 5 else float("nan")
            lam_is_oos[lam] = (sr_tr, sr_te, len(tr), len(te))

        lams_sorted = sorted(lam_is_oos.keys())
        is_sharpes = np.array([lam_is_oos[l][0] if not math.isnan(lam_is_oos[l][0]) else -np.inf
                               for l in lams_sorted])
        oos_sharpes = np.array([lam_is_oos[l][1] if not math.isnan(lam_is_oos[l][1]) else -np.inf
                                for l in lams_sorted])
        is_winner_idx = int(np.argmax(is_sharpes))
        is_winner_lam = lams_sorted[is_winner_idx]
        oos_of_is_winner = oos_sharpes[is_winner_idx]
        median_oos = float(np.median(oos_sharpes))
        degraded = int(oos_of_is_winner < median_oos)

        row = {
            "split": split_idx,
            "test_folds": ",".join(map(str, combo)),
            "is_winner_lambda": is_winner_lam,
            "is_winner_train_sharpe": float(is_sharpes[is_winner_idx]),
            "is_winner_oos_sharpe": float(oos_of_is_winner),
            "median_oos_sharpe": median_oos,
            "degraded": degraded,
        }
        for l in lams_sorted:
            row[f"train_sharpe_lam_{l}"] = lam_is_oos[l][0]
            row[f"oos_sharpe_lam_{l}"] = lam_is_oos[l][1]
            row[f"n_train_lam_{l}"] = lam_is_oos[l][2]
            row[f"n_test_lam_{l}"] = lam_is_oos[l][3]
        rows.append(row)

    pbo_df = pd.DataFrame(rows)
    pbo = float(pbo_df["degraded"].mean()) if len(pbo_df) else float("nan")
    g5c_pass = pbo <= 0.50
    return g5c_pass, pbo, pbo_df


# --------------------------------------------------------------------------- #
# Skew/kurtosis helper for DSR
# --------------------------------------------------------------------------- #
def rop_skew_kurt(rop: np.ndarray):
    skew_rop = float(stats.skew(rop, bias=False))
    # non-fisher = raw kurtosis (normal = 3)
    kurt_rop = float(stats.kurtosis(rop, fisher=False, bias=False))
    return skew_rop, kurt_rop
