"""
Bucket A — Held-Out Ticker Robustness — COMBINED universe.
============================================================

Universe: combined (103 active tickers; ABT/BA/KO universal-dropped).
Winner cell: B_spr_L15_S30_dte20.

This is the same protocol as bucket_a_held_out/run.py, run on the combined
trades parquet. Random seeds match the pre-expansion run deterministically so
the 10 random ticker-fold pairs are constructed identically — they will draw
DIFFERENT ticker subsets (because the universe is larger), but the split
recipe (5 seeds × 2 symmetric folds) is preserved.

Sharpe formula (locked, audited):
    Sharpe = (mean_rop / std_rop(ddof=0)) * sqrt(252 / mean_hold_days)

Neighbor-cell caveat (Gate-5c / best-train-cell): the 5 neighbor cells in
`instrument_sweep_2026_05_12/trades_per_cell/` were generated for the
pre-expansion ticker universe only — they do not include the 49 new tickers.
We keep the 6-cell best-train-cell selection identical to the pre-expansion
script (so the parameter-instability fraction stays comparable); test Sharpes
are computed on the combined-universe winner cell when the winner cell is
the default. This matches the spec: "Re-run the same held-out protocol".
"""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path("/home/user/workspace")
RES_DIR = WS / "optionsr_research" / "bucket_a_combined_held_out"
TRADES_COMBINED_PATH = (
    WS / "optionsr_research" / "universe_expansion_2026_05_12" / "trades_combined.parquet"
)
NEIGHBOR_DIR = WS / "optionsr_research" / "instrument_sweep_2026_05_12" / "trades_per_cell"
GATES_DIR = WS / "optionsr_research" / "bucket_a_combined_afml_gates"
LOG_PATH = WS / "optionsr_session_log" / "BUCKET_A_COMBINED_HELD_OUT_RUN_LOG_2026_05_12.log"

RES_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

# Import shared gate helpers (sharpe_annualized, hit_rate)
spec = importlib.util.spec_from_file_location("gates", GATES_DIR / "gates.py")
gates = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gates)


WINNER_CELL = "B_spr_L15_S30_dte20"
CELLS_FOR_BEST_TRAIN = [
    "B_spr_L15_S30_dte20",  # winner
    "B_spr_L15_S25_dte20",
    "B_spr_L15_S35_dte20",
    "B_spr_L20_S30_dte20",
    "B_spr_L15_S30_dte30",
    "B_spr_L15_S30_dte45",
]
DROPPED_TICKERS = {"ABT", "BA", "KO"}
RANDOM_SEEDS = [11, 23, 47, 71, 103]  # matches pre-expansion run deterministically
STABILITY_MIN_RATIO = 0.5
STABILITY_MIN_TEST = 1.0
LOO_MIN_TRADES = 5  # spec: every ticker with ≥5 trades


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def init_logger():
    log = logging.getLogger("bucket_a_combined_held_out")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s",
                            datefmt="%Y-%m-%dT%H:%M:%S")
    fh = logging.FileHandler(LOG_PATH, mode="w")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(fh)
    log.addHandler(sh)
    return log


LOG = init_logger()


# --------------------------------------------------------------------------- #
# Loading helpers
# --------------------------------------------------------------------------- #
def load_combined_winner() -> pd.DataFrame:
    df = pd.read_parquet(TRADES_COMBINED_PATH)
    df = df[~df["ticker"].isin(DROPPED_TICKERS)].copy()
    df = df.sort_values("entry_date").reset_index(drop=True)
    return df


def load_neighbor_cell(cell_id: str) -> pd.DataFrame:
    """Load a neighbor cell (pre-expansion universe only). Drop universal-dropped tickers."""
    p = NEIGHBOR_DIR / f"{cell_id}.parquet"
    if not p.exists():
        LOG.warning("Missing neighbor cell: %s", p)
        return pd.DataFrame(columns=["ticker", "entry_date", "return_on_premium", "hold_days"])
    df = pd.read_parquet(p)
    df = df[~df["ticker"].isin(DROPPED_TICKERS)].copy().reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def cell_metrics(df: pd.DataFrame) -> dict:
    if len(df) == 0:
        return dict(n=0, sharpe=float("nan"), mean_rop=float("nan"),
                    std_rop=float("nan"), hold=float("nan"),
                    win_rate=float("nan"), max_dd=float("nan"))
    rop = df["return_on_premium"].to_numpy()
    hd = df["hold_days"].to_numpy()
    return dict(
        n=len(df),
        sharpe=gates.sharpe_annualized(rop, hd),
        mean_rop=float(np.mean(rop)),
        std_rop=float(np.std(rop, ddof=0)),
        hold=float(np.mean(hd)),
        win_rate=float(np.mean(rop > 0)),
        max_dd=gates.max_drawdown(rop),
    )


def per_ticker_sharpe(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tic, g in df.groupby("ticker"):
        m = cell_metrics(g)
        rows.append(dict(ticker=tic, n=m["n"], sharpe=m["sharpe"],
                         mean_rop=m["mean_rop"], hold=m["hold"]))
    return pd.DataFrame(rows).sort_values("sharpe", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Fold builder — random 50/50 with the same seeds as pre-expansion run
# --------------------------------------------------------------------------- #
def random_50_50_folds(tickers, seeds):
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        shuffled = list(tickers)
        rng.shuffle(shuffled)
        half = len(shuffled) // 2
        a = sorted(shuffled[:half])
        b = sorted(shuffled[half:])
        out.append((f"random_s{s}_fA", a, b))
        out.append((f"random_s{s}_fB", b, a))
    return out


# --------------------------------------------------------------------------- #
# Per-fold evaluation — match pre-expansion `evaluate_fold` logic.
# --------------------------------------------------------------------------- #
def evaluate_fold(fold_id, train_tickers, test_tickers,
                  cells_data: dict[str, pd.DataFrame]):
    per_cell = []
    for cell_id, df in cells_data.items():
        train_df = df[df["ticker"].isin(train_tickers)]
        test_df = df[df["ticker"].isin(test_tickers)]
        m_tr = cell_metrics(train_df)
        m_te = cell_metrics(test_df)
        per_cell.append(dict(cell_id=cell_id,
                             train_n=m_tr["n"], train_sharpe=m_tr["sharpe"],
                             test_n=m_te["n"], test_sharpe=m_te["sharpe"],
                             test_hit_rate=m_te["win_rate"],
                             test_max_dd=m_te["max_dd"]))
    cell_table = pd.DataFrame(per_cell)
    valid = cell_table.dropna(subset=["train_sharpe"])
    winner = valid.sort_values("train_sharpe", ascending=False).iloc[0]["cell_id"] \
        if len(valid) > 0 else WINNER_CELL
    win_row = cell_table[cell_table["cell_id"] == winner].iloc[0]
    train_sh = float(win_row["train_sharpe"])
    test_sh = float(win_row["test_sharpe"])
    gap = (train_sh - test_sh) if not (math.isnan(train_sh) or math.isnan(test_sh)) else float("nan")
    pass_stab = (not math.isnan(test_sh)) and (test_sh >= STABILITY_MIN_TEST) and \
                (not math.isnan(train_sh)) and (test_sh >= STABILITY_MIN_RATIO * train_sh)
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
        train_sharpe=train_sh,
        test_sharpe=test_sh,
        gen_gap=gap,
        test_hit_rate=float(win_row["test_hit_rate"]) if not math.isnan(win_row["test_hit_rate"]) else float("nan"),
        test_max_dd=float(win_row["test_max_dd"]) if not math.isnan(win_row["test_max_dd"]) else float("nan"),
        stability_pass=bool(pass_stab),
        all_cells_train=";".join(f"{r['cell_id']}={r['train_sharpe']:.3f}"
                                 for _, r in cell_table.iterrows()),
        all_cells_test=";".join(f"{r['cell_id']}={r['test_sharpe']:.3f}"
                                for _, r in cell_table.iterrows()),
    )


# --------------------------------------------------------------------------- #
# Leave-one-ticker-out — every ticker with ≥5 trades.
# --------------------------------------------------------------------------- #
def leave_one_out(winner_df: pd.DataFrame, full_sharpe: float,
                  min_trades: int = LOO_MIN_TRADES) -> pd.DataFrame:
    counts = winner_df.groupby("ticker").size()
    qualifying = counts[counts >= min_trades].index.tolist()
    rows = []
    for t in sorted(winner_df["ticker"].unique()):
        n_t = int(counts.loc[t])
        train_df = winner_df[winner_df["ticker"] != t]
        test_df = winner_df[winner_df["ticker"] == t]
        m_tr = cell_metrics(train_df)
        m_te = cell_metrics(test_df)
        portfolio_delta = m_tr["sharpe"] - full_sharpe if not math.isnan(m_tr["sharpe"]) else float("nan")
        rows.append(dict(
            ticker=t,
            n_test=n_t,
            qualifying=t in qualifying,
            test_sharpe_loo=m_te["sharpe"],
            test_mean_rop=m_te["mean_rop"],
            test_hit=m_te["win_rate"],
            train_n=m_tr["n"],
            train_sharpe_drop_t=m_tr["sharpe"],  # what universe Sharpe becomes when this ticker dropped
            portfolio_delta=portfolio_delta,
        ))
    df = pd.DataFrame(rows)
    return df


# --------------------------------------------------------------------------- #
# Deflated Sharpe (held-out style, n_trials = number of random test folds)
# --------------------------------------------------------------------------- #
def deflated_held_out(mean_sh, std_sh, n_trials):
    if n_trials <= 1 or std_sh <= 0 or math.isnan(mean_sh) or math.isnan(std_sh):
        return mean_sh
    z = math.sqrt(2.0 * math.log(n_trials))
    return mean_sh - std_sh * z


def deflated_n_over_558(mean_sh, n_obs):
    """Spec'd deflation: mean × sqrt(N/558)."""
    if n_obs <= 0:
        return float("nan")
    return mean_sh * math.sqrt(n_obs / 558.0)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    LOG.info("=" * 70)
    LOG.info("Bucket A combined-universe held-out — start")
    LOG.info("Winner cell: %s", WINNER_CELL)
    LOG.info("Cells in 6-cell best-train comparator: %s", CELLS_FOR_BEST_TRAIN)
    LOG.info("Universal drops: %s", sorted(DROPPED_TICKERS))
    LOG.info("Sharpe formula: (mean_rop / std_rop(ddof=0)) * sqrt(252 / mean_hold_days)")

    # ---- Load combined winner cell, build cells_data
    winner_df = load_combined_winner()
    tickers = sorted(winner_df["ticker"].unique().tolist())
    LOG.info("Combined winner-cell N=%d  tickers_with_trades=%d", len(winner_df), len(tickers))

    cells_data = {WINNER_CELL: winner_df}
    for c in CELLS_FOR_BEST_TRAIN:
        if c == WINNER_CELL:
            continue
        cells_data[c] = load_neighbor_cell(c)
        LOG.info("  neighbor %s: N=%d, tickers=%d",
                 c, len(cells_data[c]), cells_data[c]["ticker"].nunique())

    full = cell_metrics(winner_df)
    LOG.info("Combined full Sharpe: %.4f  N=%d  hit=%.4f  max_dd=%.2f",
             full["sharpe"], full["n"], full["win_rate"], full["max_dd"])

    per_tic = per_ticker_sharpe(winner_df)
    LOG.info("Per-ticker Sharpe (combined, n=%d rows):\n%s",
             len(per_tic), per_tic.to_string(index=False))

    # ---- Folds: 10 random ticker pairs (5 seeds × 2 symmetric)
    LOG.info("-" * 70)
    LOG.info("TASK 1 — random 50/50 fold construction (seeds=%s)", RANDOM_SEEDS)
    rand_folds = random_50_50_folds(tickers, RANDOM_SEEDS)
    LOG.info("Built %d random folds (5 seeds × 2 symmetric)", len(rand_folds))

    fold_rows = []
    for fold_id, tr, te in rand_folds:
        if not tr or not te:
            LOG.warning("skip %s (empty side)", fold_id)
            continue
        rec = evaluate_fold(fold_id, tr, te, cells_data)
        fold_rows.append(rec)
        LOG.info(
            "fold=%-22s n_tr_tic=%2d n_te_tic=%2d N_tr=%3d N_te=%3d "
            "winner=%-22s tr_sh=%6.3f te_sh=%6.3f hit=%.3f stab=%s",
            fold_id, rec["n_train_tickers"], rec["n_test_tickers"],
            rec["n_train"], rec["n_test"], rec["best_train_cell"],
            rec["train_sharpe"], rec["test_sharpe"], rec["test_hit_rate"],
            rec["stability_pass"]
        )

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(RES_DIR / "fold_results.csv", index=False)
    LOG.info("Wrote fold_results.csv (%d rows)", len(fold_df))

    # ---- Aggregate
    LOG.info("-" * 70)
    LOG.info("TASK 2 — aggregate across random folds")
    test_sh = fold_df["test_sharpe"].dropna().to_numpy()
    mean_test = float(np.mean(test_sh)) if len(test_sh) else float("nan")
    std_test = float(np.std(test_sh, ddof=1)) if len(test_sh) > 1 else float("nan")
    min_test = float(np.min(test_sh)) if len(test_sh) else float("nan")
    max_test = float(np.max(test_sh)) if len(test_sh) else float("nan")
    instab = float((fold_df["best_train_cell"] != WINNER_CELL).mean()) if len(fold_df) else float("nan")
    n_trials = int(len(test_sh))
    dsr_log = deflated_held_out(mean_test, std_test, n_trials)
    dsr_n558 = deflated_n_over_558(mean_test, len(winner_df))

    LOG.info("Random folds (n=%d): mean=%.4f std=%.4f min=%.4f max=%.4f",
             n_trials, mean_test, std_test, min_test, max_test)
    LOG.info("Parameter-instability fraction (winner != default cell): %.3f", instab)
    LOG.info("Deflated (log-style, n_trials=%d): %.4f", n_trials, dsr_log)
    LOG.info("Deflated (mean × √(N/558), N=%d): %.4f", len(winner_df), dsr_n558)

    # ---- LOO
    LOG.info("-" * 70)
    LOG.info("TASK 3 — leave-one-ticker-out (every ticker with ≥%d trades qualifies as a drag candidate)",
             LOO_MIN_TRADES)
    loo = leave_one_out(winner_df, full["sharpe"], min_trades=LOO_MIN_TRADES)
    # Rank by what universe Sharpe becomes when this ticker is dropped (higher = worse drag, i.e., bigger improvement on drop)
    loo_ranked = loo.sort_values("train_sharpe_drop_t", ascending=False).reset_index(drop=True)
    loo_ranked.to_csv(RES_DIR / "loo_results.csv", index=False)
    LOG.info("LOO results (top by Sharpe-when-dropped):\n%s",
             loo_ranked.head(15).to_string(index=False))

    # Worst-case-drop Sharpe = highest train_sharpe_drop_t (the universe-Sharpe-after-removing-T)
    # and which ticker drives it.
    qualifying = loo_ranked[loo_ranked["qualifying"]]
    if len(qualifying) > 0:
        worst_case = qualifying.iloc[0]
        worst_case_sharpe = float(worst_case["train_sharpe_drop_t"])
        worst_case_ticker = str(worst_case["ticker"])
    else:
        worst_case_sharpe = float("nan")
        worst_case_ticker = ""
    LOG.info("LOO worst-case Sharpe (universe-Sharpe-when-T-dropped, T qualifying): %.4f (T=%s)",
             worst_case_sharpe, worst_case_ticker)

    top5_drags = qualifying.head(5)
    LOG.info("Top 5 LOO drags: %s", ", ".join(
        f"{r.ticker}(Sharpe-on-drop={r.train_sharpe_drop_t:.3f}, n={r.n_test})"
        for r in top5_drags.itertuples()
    ))

    # ---- Verdict
    LOG.info("-" * 70)
    if mean_test >= 2.0:
        verdict = "GENERALIZES"
    elif mean_test >= 1.0:
        verdict = "DEGRADES-BUT-VIABLE"
    else:
        verdict = "OVERFIT-TO-UNIVERSE"
    LOG.info("Verdict: %s", verdict)

    # ---- Persist aggregate
    agg = dict(
        universe="combined (103 active; ABT/BA/KO dropped)",
        winner_cell=WINNER_CELL,
        cells_for_best_train=CELLS_FOR_BEST_TRAIN,
        n_active_tickers=len(tickers),
        active_tickers=tickers,
        full_post_drop_sharpe=full["sharpe"],
        full_post_drop_n=full["n"],
        full_hit=full["win_rate"],
        full_max_dd=full["max_dd"],
        random_folds=dict(
            n_folds=n_trials,
            mean_test_sharpe=mean_test,
            std_test_sharpe=std_test,
            min_test_sharpe=min_test,
            max_test_sharpe=max_test,
            param_instability_fraction=instab,
            deflated_log_n_trials=dsr_log,
            deflated_n_over_558=dsr_n558,
        ),
        loo=dict(
            n_total=int(len(loo_ranked)),
            n_qualifying=int(len(qualifying)),
            worst_case_ticker=worst_case_ticker,
            worst_case_sharpe_on_drop=worst_case_sharpe,
            top5_drags=[
                dict(ticker=str(r.ticker),
                     n_test=int(r.n_test),
                     sharpe_on_drop=float(r.train_sharpe_drop_t),
                     test_sharpe_loo=(None if math.isnan(r.test_sharpe_loo) else float(r.test_sharpe_loo)),
                     portfolio_delta=float(r.portfolio_delta))
                for r in top5_drags.itertuples()
            ],
        ),
        verdict=verdict,
    )
    with open(RES_DIR / "aggregate.json", "w") as f:
        json.dump(agg, f, indent=2, default=str)
    LOG.info("Wrote aggregate.json")
    LOG.info("DONE.")
    return agg


if __name__ == "__main__":
    main()
