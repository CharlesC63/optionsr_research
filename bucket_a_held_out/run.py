"""
Bucket A — Held-Out Ticker Robustness Check
============================================

Universe: 30 active tickers post ABT/BA/KO drop.
Winning cell: B_spr_L15_S30_dte20 (call debit spread, long ~ spot+1.5 ATR,
short ~ spot+3.0 ATR, DTE ~ 20).

Neighboring cells evaluated for in-sample "would the winner still be picked?":
    B_spr_L15_S30_dte20  (winner)
    B_spr_L15_S25_dte20
    B_spr_L15_S35_dte20
    B_spr_L20_S30_dte20
    B_spr_L15_S30_dte30
    B_spr_L15_S30_dte45

Sharpe definition (locked, no other formula used):
    Sharpe = (mean_rop / std_rop(ddof=0)) * sqrt(252 / mean_hold_days)

Outputs:
    - fold_results.csv     (per fold/per cell train+test metrics + decision)
    - loo_results.csv      (leave-one-ticker-out diagnostic per ticker)
    - aggregate.json       (aggregate stats, deflated Sharpe, verdict)
    - run.log              (full execution log)

Author: held-out-robustness subagent, 2026-05-12.
"""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Paths and constants
# ----------------------------------------------------------------------------
WS = Path("/home/user/workspace")
RES_DIR = WS / "optionsr_research" / "bucket_a_held_out"
TRADES_DIR = WS / "optionsr_research" / "instrument_sweep_2026_05_12" / "trades_per_cell"
LOG_DIR = WS / "optionsr_session_log"

RES_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = LOG_DIR / "BUCKET_A_SPREAD_HELD_OUT_RUN_LOG_2026_05_12.log"

# Cells: winner + 5 neighbors
WINNER_CELL = "B_spr_L15_S30_dte20"
CELLS = [
    "B_spr_L15_S30_dte20",  # winner
    "B_spr_L15_S25_dte20",
    "B_spr_L15_S35_dte20",
    "B_spr_L20_S30_dte20",
    "B_spr_L15_S30_dte30",
    "B_spr_L15_S30_dte45",
]

DROPPED_TICKERS = {"ABT", "BA", "KO"}  # universe-dropped, never re-enter folds

# Random seeds for the 50/50 random-split task — 5 seeds × 2 folds = 10 train/test pairs
RANDOM_SEEDS = [11, 23, 47, 71, 103]

# Stability flag threshold
STABILITY_MIN_RATIO = 0.5   # test_sharpe >= 0.5 * train_sharpe
STABILITY_MIN_TEST = 1.0    # test_sharpe >= 1.0


# ----------------------------------------------------------------------------
# Logging setup
# ----------------------------------------------------------------------------
def init_logger() -> logging.Logger:
    log = logging.getLogger("bucket_a_held_out")
    log.setLevel(logging.INFO)
    log.handlers.clear()

    fmt = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s",
                            datefmt="%Y-%m-%dT%H:%M:%S")

    fh = logging.FileHandler(LOG_PATH, mode="w")
    fh.setFormatter(fmt)
    log.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    log.addHandler(sh)

    return log


LOG = init_logger()


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
def load_cell(cell_id: str) -> pd.DataFrame:
    """Load trades for one cell, drop the universe-dropped tickers."""
    path = TRADES_DIR / f"{cell_id}.parquet"
    df = pd.read_parquet(path)
    df = df[~df["ticker"].isin(DROPPED_TICKERS)].copy().reset_index(drop=True)
    return df


def load_all_cells() -> dict[str, pd.DataFrame]:
    out = {}
    for c in CELLS:
        df = load_cell(c)
        out[c] = df
        LOG.info("cell %s loaded: N=%d, tickers=%d", c, len(df), df["ticker"].nunique())
    return out


# ----------------------------------------------------------------------------
# Sharpe — the only formula
# ----------------------------------------------------------------------------
def sharpe_locked(rop: np.ndarray, hold_days: np.ndarray) -> float:
    """Sharpe = (mean / std_ddof0) * sqrt(252 / mean_hold_days). No other form."""
    n = len(rop)
    if n < 2:
        return float("nan")
    mu = float(np.mean(rop))
    sd = float(np.std(rop, ddof=0))
    if sd == 0.0:
        return float("nan")
    mh = float(np.mean(hold_days))
    if mh <= 0.0:
        return float("nan")
    return (mu / sd) * math.sqrt(252.0 / mh)


def cell_metrics(df: pd.DataFrame) -> dict:
    """Compute Sharpe + supporting stats on a slice of trades."""
    if len(df) == 0:
        return dict(n=0, sharpe=float("nan"), mean_rop=float("nan"),
                    std_rop=float("nan"), hold=float("nan"),
                    win_rate=float("nan"))
    rop = df["return_on_premium"].to_numpy()
    hd = df["hold_days"].to_numpy()
    return dict(
        n=len(df),
        sharpe=sharpe_locked(rop, hd),
        mean_rop=float(np.mean(rop)),
        std_rop=float(np.std(rop, ddof=0)),
        hold=float(np.mean(hd)),
        win_rate=float(np.mean(rop > 0)),
    )


# ----------------------------------------------------------------------------
# Per-ticker Sharpe (winner cell) — for by-Sharpe and decile splits
# ----------------------------------------------------------------------------
def per_ticker_sharpe(df: pd.DataFrame) -> pd.DataFrame:
    """Per-ticker Sharpe on a single cell. Drops tickers with n<2 or std=0."""
    rows = []
    for tic, g in df.groupby("ticker"):
        m = cell_metrics(g)
        rows.append(dict(ticker=tic, n=m["n"], sharpe=m["sharpe"],
                         mean_rop=m["mean_rop"], hold=m["hold"]))
    return pd.DataFrame(rows).sort_values("sharpe", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------
# Fold builders
# ----------------------------------------------------------------------------
def random_50_50_folds(tickers: list[str], seeds: list[int]) -> list[tuple[str, list[str], list[str]]]:
    """Yield (fold_id, train_tickers, test_tickers) per seed × 2 folds."""
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        shuffled = list(tickers)
        rng.shuffle(shuffled)
        half = len(shuffled) // 2
        a = sorted(shuffled[:half])
        b = sorted(shuffled[half:])
        out.append((f"random_s{s}_fA", a, b))   # train=a, test=b
        out.append((f"random_s{s}_fB", b, a))   # train=b, test=a (symmetric fold)
    return out


def by_sharpe_alternating(per_tic: pd.DataFrame) -> list[tuple[str, list[str], list[str]]]:
    """
    Sort tickers by per-ticker Sharpe descending; alternate top-to-bottom to fold A / fold B.
    Tickers with NaN per-ticker Sharpe (n<2 or std=0) get appended to the tail in stable order
    so each fold gets a comparable balance of edge cases.
    """
    ranked_valid = per_tic.dropna(subset=["sharpe"]).sort_values("sharpe", ascending=False)
    ranked_nan = per_tic[per_tic["sharpe"].isna()].sort_values("ticker")
    ranked = pd.concat([ranked_valid, ranked_nan], ignore_index=True)
    a, b = [], []
    for i, t in enumerate(ranked["ticker"].tolist()):
        (a if i % 2 == 0 else b).append(t)
    return [
        ("by_sharpe_fA", sorted(a), sorted(b)),
        ("by_sharpe_fB", sorted(b), sorted(a)),
    ]


def by_decile_n(per_tic: pd.DataFrame) -> list[tuple[str, list[str], list[str]]]:
    """Bottom decile by trade count is the held-out test set; rest is train."""
    s = per_tic.sort_values("n").reset_index(drop=True)
    n_total = len(s)
    bottom_decile_size = max(1, n_total // 10)
    test = sorted(s["ticker"].iloc[:bottom_decile_size].tolist())
    train = sorted(s["ticker"].iloc[bottom_decile_size:].tolist())
    return [("decile_bottom_N", train, test)]


# ----------------------------------------------------------------------------
# Per-fold evaluation: pick best train cell, apply to test
# ----------------------------------------------------------------------------
def evaluate_fold(fold_id: str, train_tickers: list[str], test_tickers: list[str],
                  cells_data: dict[str, pd.DataFrame]) -> dict:
    """
    For each of the 6 cells, compute train Sharpe (on train tickers) and test Sharpe
    (on test tickers). Best-on-train cell wins; its test metrics are reported alongside.
    """
    per_cell = []
    for cell_id, df in cells_data.items():
        train_df = df[df["ticker"].isin(train_tickers)]
        test_df = df[df["ticker"].isin(test_tickers)]
        m_tr = cell_metrics(train_df)
        m_te = cell_metrics(test_df)
        per_cell.append(dict(cell_id=cell_id,
                             train_n=m_tr["n"], train_sharpe=m_tr["sharpe"],
                             test_n=m_te["n"], test_sharpe=m_te["sharpe"],
                             test_hit_rate=m_te["win_rate"]))

    cell_table = pd.DataFrame(per_cell)
    # Best-train cell: highest train_sharpe (NaN-safe)
    valid = cell_table.dropna(subset=["train_sharpe"])
    if len(valid) == 0:
        winner = WINNER_CELL
    else:
        winner = valid.sort_values("train_sharpe", ascending=False).iloc[0]["cell_id"]

    win_row = cell_table[cell_table["cell_id"] == winner].iloc[0]
    train_sharpe = float(win_row["train_sharpe"])
    test_sharpe = float(win_row["test_sharpe"])

    gap = (train_sharpe - test_sharpe) if not (math.isnan(train_sharpe) or math.isnan(test_sharpe)) else float("nan")
    pass_stab = (not math.isnan(test_sharpe)) and (test_sharpe >= STABILITY_MIN_TEST) and \
                (not math.isnan(train_sharpe)) and (test_sharpe >= STABILITY_MIN_RATIO * train_sharpe)

    return dict(
        fold_id=fold_id,
        n_train_tickers=len(train_tickers),
        n_test_tickers=len(test_tickers),
        train_tickers=",".join(train_tickers),
        test_tickers=",".join(test_tickers),
        n_train=int(win_row["train_n"]),
        n_test=int(win_row["test_n"]),
        best_train_cell=winner,
        winner_is_default=(winner == WINNER_CELL),
        train_sharpe=train_sharpe,
        test_sharpe=test_sharpe,
        gen_gap=gap,
        test_hit_rate=float(win_row["test_hit_rate"]) if not math.isnan(win_row["test_hit_rate"]) else float("nan"),
        stability_pass=bool(pass_stab),
        all_cells_train=";".join(f"{r['cell_id']}={r['train_sharpe']:.3f}"
                                 for _, r in cell_table.iterrows()),
        all_cells_test=";".join(f"{r['cell_id']}={r['test_sharpe']:.3f}"
                                for _, r in cell_table.iterrows()),
    )


# ----------------------------------------------------------------------------
# Aggregate across folds
# ----------------------------------------------------------------------------
def deflated_sharpe(mean_sh: float, std_sh: float, n_trials: int) -> float:
    """
    DSR-like haircut treating each fold as an independent draw from the same selection family.
    Penalize the mean by E[max of n_trials i.i.d. N(0, std^2)] under the null.

    E[max of N(0,1) over n] ≈ sqrt(2 ln n). Deflate mean by std * sqrt(2 ln n).
    Result is a lower-bound "what would we keep if each fold were a new selection?"
    """
    if n_trials <= 1 or std_sh <= 0 or math.isnan(mean_sh) or math.isnan(std_sh):
        return mean_sh
    z = math.sqrt(2.0 * math.log(n_trials))
    return mean_sh - std_sh * z


# ----------------------------------------------------------------------------
# Leave-one-ticker-out
# ----------------------------------------------------------------------------
def leave_one_out(winner_df: pd.DataFrame, per_tic_in_sample: pd.DataFrame,
                  full_sharpe: float) -> pd.DataFrame:
    """
    For each ticker T in the universe of 30, compute three things:

      (a) `test_sharpe_loo`     : winner cell on the held-out ticker only (T alone).
      (b) `train_sharpe_29`     : winner cell on the other 29 tickers (the universe
                                  excluding T) — this is what a portfolio refit would
                                  see if T were never in the universe.
      (c) `portfolio_delta`     : train_sharpe_29 - full_post_drop_sharpe. A large
                                  magnitude means T is materially moving the portfolio
                                  Sharpe (concentration / universe-dependence flag).

    Per spec we also report `pct_diff` = (test_sharpe_loo - in_sample_per_ticker_sharpe)
    / |in_sample_per_ticker_sharpe|. By construction these are mathematically identical
    because the rule is fixed and per-ticker trades are independent of the rest of the
    universe — so `pct_diff` is always 0 (degenerate). This is logged as a structural
    observation, not a finding. The substantive diagnostic for universe-dependence is
    `portfolio_delta`.
    """
    rows = []
    in_sample_lookup = per_tic_in_sample.set_index("ticker")
    tickers = sorted(winner_df["ticker"].unique().tolist())
    for t in tickers:
        train_df = winner_df[winner_df["ticker"] != t]
        test_df = winner_df[winner_df["ticker"] == t]
        m_tr = cell_metrics(train_df)
        m_te = cell_metrics(test_df)

        in_sample_sh = float(in_sample_lookup.loc[t, "sharpe_per_ticker"]) \
            if t in in_sample_lookup.index else float("nan")

        # By construction this is zero — see docstring. Kept for spec-compliance.
        if not math.isnan(in_sample_sh) and abs(in_sample_sh) >= 0.25 and not math.isnan(m_te["sharpe"]):
            pct_diff = (m_te["sharpe"] - in_sample_sh) / abs(in_sample_sh)
        else:
            pct_diff = float("nan")
        flag = (not math.isnan(pct_diff)) and (abs(pct_diff) > 0.5)

        # Substantive: how much does the portfolio Sharpe change when this ticker
        # is the held-out one? This is the universe-dependence diagnostic.
        portfolio_delta = m_tr["sharpe"] - full_sharpe if not math.isnan(m_tr["sharpe"]) else float("nan")

        rows.append(dict(
            ticker=t,
            n_test=m_te["n"],
            test_sharpe_loo=m_te["sharpe"],
            in_sample_per_ticker_sharpe=in_sample_sh,
            pct_diff=pct_diff,
            flag_gt_50pct=bool(flag),
            train_n=m_tr["n"],
            train_sharpe_29=m_tr["sharpe"],
            portfolio_delta=portfolio_delta,
        ))
    return pd.DataFrame(rows).sort_values("ticker").reset_index(drop=True)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    LOG.info("=" * 70)
    LOG.info("Bucket A held-out ticker robustness — start")
    LOG.info("Winner cell: %s", WINNER_CELL)
    LOG.info("Cells under fold comparison: %s", CELLS)
    LOG.info("Universe-dropped (do not re-enter folds): %s", sorted(DROPPED_TICKERS))
    LOG.info("Sharpe formula: (mean_rop / std_rop(ddof=0)) * sqrt(252 / mean_hold_days)")

    # ---- Load all 6 cells with universe-drop applied
    cells_data = load_all_cells()
    winner_df = cells_data[WINNER_CELL]
    tickers = sorted(winner_df["ticker"].unique().tolist())
    LOG.info("Active tickers in post-drop universe (n=%d): %s", len(tickers), tickers)

    # ---- Reconciliation against published post-drop Sharpe
    full = cell_metrics(winner_df)
    LOG.info("Reconciliation: post-drop %s metrics  N=%d  Sharpe=%.4f  mean_rop=%.4f  hold=%.4f",
             WINNER_CELL, full["n"], full["sharpe"], full["mean_rop"], full["hold"])
    # Published value: Sharpe 2.894 on N=314 — confirm
    assert full["n"] == 314, f"expected N=314 post-drop, got {full['n']}"
    assert abs(full["sharpe"] - 2.8942) < 1e-3, f"Sharpe mismatch: {full['sharpe']}"

    # ---- Per-ticker Sharpe on winner cell (for splits + LOO comparison)
    per_tic = per_ticker_sharpe(winner_df)
    LOG.info("Per-ticker Sharpe table (winner cell, n=%d rows):\n%s",
             len(per_tic), per_tic.to_string(index=False))

    # Load in-sample per_ticker_breakdown.csv for LOO comparison
    per_tic_csv = pd.read_csv(WS / "optionsr_research" / "bucket_a_locked_spread_cell"
                              / "per_ticker_breakdown.csv")
    per_tic_csv = per_tic_csv[~per_tic_csv["ticker"].isin(DROPPED_TICKERS)].reset_index(drop=True)
    LOG.info("Loaded per_ticker_breakdown.csv: %d rows after universe-drop.", len(per_tic_csv))

    # ---- Build folds
    LOG.info("-" * 70)
    LOG.info("TASK 1 — fold construction")
    rand_folds = random_50_50_folds(tickers, RANDOM_SEEDS)
    LOG.info("Random 50/50 folds: %d pairs across %d seeds", len(rand_folds), len(RANDOM_SEEDS))

    sharpe_folds = by_sharpe_alternating(per_tic)
    LOG.info("By-Sharpe alternating folds: %d pairs", len(sharpe_folds))

    decile_folds = by_decile_n(per_tic)
    LOG.info("Bottom-decile-by-N held-out: %d fold(s)", len(decile_folds))

    # Sector-balanced split — sector info not present in any file inspected.
    sector_status = "N/A (no sector metadata in trades parquet or per_ticker_breakdown.csv)"
    LOG.info("Sector-balanced split: %s", sector_status)

    # ---- Evaluate each fold
    LOG.info("-" * 70)
    LOG.info("TASK 2/3 — per-fold evaluation")
    fold_rows = []
    for fold_id, tr, te in rand_folds + sharpe_folds + decile_folds:
        if not tr or not te:
            LOG.warning("Fold %s skipped (empty side: |train|=%d |test|=%d)", fold_id, len(tr), len(te))
            continue
        rec = evaluate_fold(fold_id, tr, te, cells_data)
        fold_rows.append(rec)
        LOG.info(
            "fold=%-25s n_tr_tic=%2d n_te_tic=%2d N_tr=%3d N_te=%3d "
            "best_cell=%s  train_sh=%6.3f  test_sh=%6.3f  gap=%6.3f  hit=%.3f  stab=%s",
            fold_id, rec["n_train_tickers"], rec["n_test_tickers"],
            rec["n_train"], rec["n_test"], rec["best_train_cell"],
            rec["train_sharpe"], rec["test_sharpe"], rec["gen_gap"],
            rec["test_hit_rate"], rec["stability_pass"]
        )

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(RES_DIR / "fold_results.csv", index=False)
    LOG.info("Wrote fold_results.csv (%d rows).", len(fold_df))

    # ---- Aggregate (random folds drive the headline stats; others reported separately)
    LOG.info("-" * 70)
    LOG.info("TASK 4 — aggregate across folds")
    rand_mask = fold_df["fold_id"].str.startswith("random_")
    rand = fold_df[rand_mask].copy()

    test_sh = rand["test_sharpe"].dropna().to_numpy()
    mean_test = float(np.mean(test_sh)) if len(test_sh) else float("nan")
    std_test = float(np.std(test_sh, ddof=1)) if len(test_sh) > 1 else float("nan")
    min_test = float(np.min(test_sh)) if len(test_sh) else float("nan")
    max_test = float(np.max(test_sh)) if len(test_sh) else float("nan")

    instab = float((rand["best_train_cell"] != WINNER_CELL).mean()) if len(rand) else float("nan")
    n_trials = int(len(test_sh))
    dsr = deflated_sharpe(mean_test, std_test, n_trials)

    # Across ALL folds (random + by_sharpe + decile)
    all_test_sh = fold_df["test_sharpe"].dropna().to_numpy()
    mean_all = float(np.mean(all_test_sh)) if len(all_test_sh) else float("nan")
    min_all = float(np.min(all_test_sh)) if len(all_test_sh) else float("nan")
    instab_all = float((fold_df["best_train_cell"] != WINNER_CELL).mean()) if len(fold_df) else float("nan")

    LOG.info("Random splits (n=%d): mean_test_sharpe=%.4f  std=%.4f  min=%.4f  max=%.4f",
             n_trials, mean_test, std_test, min_test, max_test)
    LOG.info("Random splits: parameter-instability fraction (winner != default L1.5/S3.0/DTE20) = %.3f", instab)
    LOG.info("Deflated mean test Sharpe (random folds, n_trials=%d): %.4f", n_trials, dsr)
    LOG.info("All folds (n=%d): mean_test_sharpe=%.4f  min=%.4f  instab=%.3f",
             len(fold_df), mean_all, min_all, instab_all)

    # ---- Leave-one-ticker-out
    LOG.info("-" * 70)
    LOG.info("TASK 5 — leave-one-ticker-out")
    loo = leave_one_out(winner_df, per_tic_csv, full["sharpe"])
    loo.to_csv(RES_DIR / "loo_results.csv", index=False)
    LOG.info("LOO table:\n%s", loo.to_string(index=False))

    LOG.info(
        "NOTE: pct_diff between LOO test_sharpe and in_sample_per_ticker_sharpe is 0 by "
        "construction (rule is fixed, per-ticker trades are independent of the rest of the "
        "universe). The substantive universe-dependence metric is `portfolio_delta` = "
        "Sharpe(29-ticker train) - Sharpe(full 30-ticker post-drop). Reporting that below."
    )

    # 3 largest LOO gaps — use portfolio_delta (substantive) for universe-dependence
    loo_pd = loo.dropna(subset=["portfolio_delta"]).assign(abs_pd=lambda d: d["portfolio_delta"].abs())
    top3 = loo_pd.sort_values("abs_pd", ascending=False).head(3)
    LOG.info("Top 3 LOO universe-dependence tickers (|portfolio_delta|): %s",
             ", ".join(f"{r.ticker}(Δ={r.portfolio_delta:+.3f}, n={r.n_test})" for r in top3.itertuples()))

    flagged = loo[loo["flag_gt_50pct"]]["ticker"].tolist()
    LOG.info("Flagged (|LOO test vs in-sample| > 50%% — pct_diff): %s (expected empty by construction)", flagged)

    # ---- Verdict
    LOG.info("-" * 70)
    LOG.info("TASK 6 — verdict")
    if mean_test >= 2.0:
        verdict = "GENERALIZES"
    elif mean_test >= 1.0:
        verdict = "DEGRADES-BUT-VIABLE"
    else:
        verdict = "OVERFIT-TO-UNIVERSE"
    LOG.info("Verdict: %s (mean held-out test Sharpe across random folds = %.4f)", verdict, mean_test)

    # ---- Persist machine-readable summary
    agg = dict(
        winner_cell=WINNER_CELL,
        cells_under_comparison=CELLS,
        universe_dropped=sorted(DROPPED_TICKERS),
        n_active_tickers=len(tickers),
        active_tickers=tickers,
        sector_split_status=sector_status,
        full_post_drop_sharpe=full["sharpe"],
        full_post_drop_n=full["n"],
        random_folds=dict(
            n_folds=n_trials,
            mean_test_sharpe=mean_test,
            std_test_sharpe=std_test,
            min_test_sharpe=min_test,
            max_test_sharpe=max_test,
            param_instability_fraction=instab,
            deflated_mean_test_sharpe=dsr,
        ),
        all_folds=dict(
            n_folds=int(len(fold_df)),
            mean_test_sharpe=mean_all,
            min_test_sharpe=min_all,
            param_instability_fraction=instab_all,
        ),
        loo_top3_universe_dependence=[
            dict(ticker=r.ticker,
                 portfolio_delta=float(r.portfolio_delta),
                 train_sharpe_29=float(r.train_sharpe_29),
                 n_test=int(r.n_test))
            for r in top3.itertuples()
        ],
        loo_flagged_gt_50pct=flagged,
        loo_pct_diff_note="pct_diff is 0 by construction; portfolio_delta is the substantive metric.",
        verdict=verdict,
    )
    with open(RES_DIR / "aggregate.json", "w") as f:
        json.dump(agg, f, indent=2, default=str)
    LOG.info("Wrote aggregate.json.")

    LOG.info("=" * 70)
    LOG.info("DONE.")
    return agg


if __name__ == "__main__":
    main()
