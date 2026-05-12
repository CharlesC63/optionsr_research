"""
Spread Per-Ticker Audit and Universe Refinement
================================================
Cell: B_spr_L15_S30_dte20 (winner from instrument sweep 2026-05-12)
Locked spec source: /home/user/workspace/BUCKET_A_LOCKED_SPEC_2026_05_12.md
Sharpe formula (non-negotiable): (mean_rop / std_rop(ddof=0)) * sqrt(252 / mean_hold_days)

Tasks:
 1. Per-ticker breakdown + Sharpe contribution ranking
 2. Sensitivity to dropping ABT/BA/KO incrementally
 3. Save 54-ticker post-drop trade list + entry signals + summary
 4. Direct Sharpe formula verification
 5. Year-by-year stability (2024 / 2025 / 2026 YTD)
 6. Counterfactual: keep vs drop ABT/BA/KO based on spread evidence
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path("/home/user/workspace")
WORK = ROOT / "optionsr_research" / "bucket_a_locked_spread_cell"
SWEEP_DIR = ROOT / "optionsr_research" / "instrument_sweep_2026_05_12"
LOCKED_DIR = ROOT / "optionsr_research" / "locked_spec_backtest_2026_05_12"
LOG_DIR = ROOT / "optionsr_session_log"

TRADES_PATH = SWEEP_DIR / "trades_per_cell" / "B_spr_L15_S30_dte20.parquet"
ENTRY_SIGNALS_PATH = LOCKED_DIR / "entry_signals.parquet"
LOCKED_SPEC_PATH = ROOT / "BUCKET_A_LOCKED_SPEC_2026_05_12.md"
CELLS_PATH = SWEEP_DIR / "cells.parquet"

OUT_TRADES = WORK / "trades_post_drop_v1.parquet"
OUT_SIGS = WORK / "entry_signals_post_drop_v1.parquet"
OUT_SUMMARY = WORK / "summary.json"
OUT_PER_TICKER = WORK / "per_ticker_breakdown.csv"
OUT_SENS = WORK / "drop_sensitivity.csv"

LOG_PATH = LOG_DIR / "SPREAD_PER_TICKER_AUDIT_RUN_LOG_2026_05_12.log"

WORK.mkdir(parents=True, exist_ok=True)

# Drops decided by user (universal)
DROPS = ["ABT", "BA", "KO"]

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger("spread_per_ticker_audit")
logger.setLevel(logging.INFO)
for h in list(logger.handlers):
    logger.removeHandler(h)
fh = logging.FileHandler(LOG_PATH, mode="w")
fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
logger.addHandler(fh)
sh = logging.StreamHandler(sys.stdout)
sh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
logger.addHandler(sh)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Sharpe formula (locked)
# ---------------------------------------------------------------------------
def sharpe(rop: np.ndarray, mean_hold_days: float) -> float:
    rop = np.asarray(rop, dtype=float)
    if len(rop) == 0:
        return float("nan")
    mu = rop.mean()
    sd = rop.std(ddof=0)
    if sd == 0 or not np.isfinite(sd):
        return float("nan")
    return (mu / sd) * np.sqrt(252.0 / mean_hold_days)


def max_drawdown_cum_rop(rop: np.ndarray) -> float:
    """Max drawdown on the running cumulative-sum of ROP (matches sweep convention)."""
    rop = np.asarray(rop, dtype=float)
    if len(rop) == 0:
        return float("nan")
    cum = np.cumsum(rop)
    peak = np.maximum.accumulate(cum)
    dd = cum - peak
    return float(dd.min())


def cell_metrics(df: pd.DataFrame, label: str) -> dict:
    """Compute the canonical metrics block for an arbitrary subset."""
    rop = df["return_on_premium"].to_numpy(dtype=float)
    hd = df["hold_days"].to_numpy(dtype=float)
    n = len(df)
    mean_hold = float(hd.mean()) if n else float("nan")
    mu = float(rop.mean()) if n else float("nan")
    sd = float(rop.std(ddof=0)) if n else float("nan")
    s = sharpe(rop, mean_hold) if n else float("nan")
    sx_norm = s * np.sqrt(n / 558.0) if (n and np.isfinite(s)) else float("nan")
    wr = float((rop > 0).mean()) if n else float("nan")
    mdd = max_drawdown_cum_rop(rop)
    return {
        "label": label,
        "n": int(n),
        "n_tickers": int(df["ticker"].nunique()) if n else 0,
        "win_rate": wr,
        "mean_rop": mu,
        "std_rop": sd,
        "mean_hold_days": mean_hold,
        "sharpe": s,
        "sx_sqrt_n_over_558": sx_norm,
        "max_drawdown": mdd,
    }


# ---------------------------------------------------------------------------
# Load winning-cell trades
# ---------------------------------------------------------------------------
def main() -> None:
    logger.info("=== Spread Per-Ticker Audit — B_spr_L15_S30_dte20 ===")
    logger.info("locked_spec_sha256=%s", sha256_file(LOCKED_SPEC_PATH))
    logger.info("trades_path=%s sha256=%s", TRADES_PATH, sha256_file(TRADES_PATH))

    trades = pd.read_parquet(TRADES_PATH)
    sigs = pd.read_parquet(ENTRY_SIGNALS_PATH)
    cells = pd.read_parquet(CELLS_PATH)

    logger.info("trades.shape=%s, signals.shape=%s, cells.shape=%s",
                trades.shape, sigs.shape, cells.shape)
    logger.info("trades unique tickers=%d signals unique tickers=%d",
                trades["ticker"].nunique(), sigs["ticker"].nunique())

    # Reconcile with sweep's reported metrics
    base = cell_metrics(trades, "full_57_universe_382")
    logger.info("Reconstructed full-set metrics: %s", base)
    sweep_row = cells[cells["cell_id"] == "B_spr_L15_S30_dte20"].iloc[0]
    logger.info("Sweep reported Sharpe=%.4f, our Sharpe=%.4f",
                float(sweep_row["sharpe"]), base["sharpe"])
    assert abs(base["sharpe"] - float(sweep_row["sharpe"])) < 1e-6, \
        "Sharpe reconstruction does not match sweep cells.parquet"

    # ---- Task 1: per-ticker breakdown ----
    logger.info("--- Task 1: per-ticker breakdown ---")
    portfolio_std = trades["return_on_premium"].std(ddof=0)
    N_total = len(trades)
    rows = []
    for tkr, g in trades.groupby("ticker", sort=True):
        rop = g["return_on_premium"].to_numpy(dtype=float)
        hd = g["hold_days"].to_numpy(dtype=float)
        n = len(g)
        mu = float(rop.mean())
        sd = float(rop.std(ddof=0))
        mh = float(hd.mean())
        s_ticker = (mu / sd) * np.sqrt(252.0 / mh) if (sd > 0 and mh > 0) else float("nan")
        contrib = (mu * n) / (N_total * portfolio_std) if portfolio_std > 0 else float("nan")
        rows.append({
            "ticker": tkr,
            "n": n,
            "win_rate": float((rop > 0).mean()),
            "mean_rop": mu,
            "std_rop": sd,
            "mean_hold_days": mh,
            "sharpe_per_ticker": s_ticker,
            "cumulative_rop_sum": float(rop.sum()),
            "sharpe_contribution": contrib,
        })
    per_t = pd.DataFrame(rows).sort_values("sharpe_contribution", ascending=False).reset_index(drop=True)
    per_t.to_csv(OUT_PER_TICKER, index=False)
    logger.info("Wrote per_ticker_breakdown.csv (n_tickers=%d, sum_contrib=%.4f)",
                len(per_t), per_t["sharpe_contribution"].sum())

    top5 = per_t.head(5)["ticker"].tolist()
    bot5 = per_t.tail(5)["ticker"].tolist()
    logger.info("TOP5 by Sharpe contribution: %s", top5)
    logger.info("BOTTOM5 by Sharpe contribution: %s", bot5)
    in_bottom = {t: (t in bot5) for t in DROPS}
    logger.info("ABT/BA/KO in bottom-5? %s", in_bottom)

    # ---- Task 2: drop sensitivity ----
    logger.info("--- Task 2: drop sensitivity ---")
    bottom2_other = [t for t in per_t["ticker"].tolist()[::-1] if t not in DROPS][:2]
    logger.info("bottom-2 non-{ABT,BA,KO} contributors = %s", bottom2_other)

    scenarios = [
        ("full_57_universe", []),
        ("drop_ABT", ["ABT"]),
        ("drop_ABT_BA", ["ABT", "BA"]),
        ("drop_ABT_BA_KO", ["ABT", "BA", "KO"]),
        ("drop_ABT_BA_KO_plus_bottom2", ["ABT", "BA", "KO"] + bottom2_other),
    ]
    sens_rows = []
    for label, drops in scenarios:
        sub = trades[~trades["ticker"].isin(drops)].copy()
        m = cell_metrics(sub, label)
        m["dropped"] = ",".join(drops) if drops else ""
        sens_rows.append(m)
        logger.info(
            "[%s] n=%d wr=%.3f mean_rop=%.4f std_rop=%.4f hold=%.2f Sharpe=%.4f Sx*sqrt(N/558)=%.4f maxDD=%.2f",
            label, m["n"], m["win_rate"], m["mean_rop"], m["std_rop"],
            m["mean_hold_days"], m["sharpe"], m["sx_sqrt_n_over_558"], m["max_drawdown"],
        )
    sens = pd.DataFrame(sens_rows)
    sens.to_csv(OUT_SENS, index=False)

    # ---- Task 3: save post-drop canonical artefacts ----
    logger.info("--- Task 3: save post-drop trades + signals + summary ---")
    post_drop_trades = trades[~trades["ticker"].isin(DROPS)].copy().reset_index(drop=True)
    post_drop_trades.to_parquet(OUT_TRADES, index=False)
    logger.info("Wrote trades_post_drop_v1.parquet shape=%s tickers=%d",
                post_drop_trades.shape, post_drop_trades["ticker"].nunique())

    # Filter entry signals to the post-drop trade subset by (ticker, entry_date)
    trade_keys = set(zip(post_drop_trades["ticker"], pd.to_datetime(post_drop_trades["entry_date"]).dt.normalize()))
    sigs_norm = sigs.copy()
    sigs_norm["date"] = pd.to_datetime(sigs_norm["date"]).dt.normalize()
    mask = [(t, d) in trade_keys for t, d in zip(sigs_norm["ticker"], sigs_norm["date"])]
    sigs_post = sigs_norm.loc[mask].reset_index(drop=True)
    sigs_post.to_parquet(OUT_SIGS, index=False)
    logger.info("Wrote entry_signals_post_drop_v1.parquet shape=%s tickers=%d",
                sigs_post.shape, sigs_post["ticker"].nunique())
    if len(sigs_post) != len(post_drop_trades):
        logger.warning("Mismatch: %d signals vs %d trades — investigating",
                       len(sigs_post), len(post_drop_trades))

    pd_metrics = cell_metrics(post_drop_trades, "post_drop_54_universe")

    # ---- Task 4: direct Sharpe formula sanity ----
    logger.info("--- Task 4: direct Sharpe formula check ---")
    rop = post_drop_trades["return_on_premium"].to_numpy(dtype=float)
    hd = post_drop_trades["hold_days"].to_numpy(dtype=float)
    mu = rop.mean()
    sd = rop.std(ddof=0)
    mh = hd.mean()
    s_direct = (mu / sd) * np.sqrt(252.0 / mh)
    logger.info(
        "post_drop direct: mean_rop=%.6f std_rop(ddof=0)=%.6f mean_hold_days=%.6f -> "
        "(%.6f / %.6f) * sqrt(252/%.6f) = %.6f * %.6f = %.6f",
        mu, sd, mh, mu, sd, mh, mu / sd, np.sqrt(252.0 / mh), s_direct,
    )
    logger.info("cell_metrics Sharpe=%.6f, direct Sharpe=%.6f, diff=%.2e",
                pd_metrics["sharpe"], s_direct, abs(s_direct - pd_metrics["sharpe"]))
    assert abs(s_direct - pd_metrics["sharpe"]) < 1e-9, "Sharpe formula mismatch"

    # ---- Task 5: year-by-year stability ----
    logger.info("--- Task 5: year-by-year stability on post-drop set ---")
    post_drop_trades["entry_year"] = pd.to_datetime(post_drop_trades["entry_date"]).dt.year
    year_rows = []
    for yr, g in post_drop_trades.groupby("entry_year", sort=True):
        m = cell_metrics(g, f"year_{yr}")
        m["entry_year"] = int(yr)
        year_rows.append(m)
        logger.info(
            "[year=%d] n=%d wr=%.3f mean_rop=%.4f Sharpe=%.4f hold=%.2f maxDD=%.2f",
            yr, m["n"], m["win_rate"], m["mean_rop"], m["sharpe"],
            m["mean_hold_days"], m["max_drawdown"],
        )

    # ---- Task 6: counterfactual (drop vs keep) ----
    logger.info("--- Task 6: counterfactual analysis ABT/BA/KO ---")
    drop_subset = trades[trades["ticker"].isin(DROPS)].copy()
    keep_subset = trades[~trades["ticker"].isin(DROPS)].copy()

    drop_m = cell_metrics(drop_subset, "ABT_BA_KO_only")
    keep_m = cell_metrics(keep_subset, "other_54_tickers")
    logger.info("ABT+BA+KO (n=%d) Sharpe=%.4f mean_rop=%.4f cum_rop=%.2f maxDD=%.2f",
                drop_m["n"], drop_m["sharpe"], drop_m["mean_rop"],
                drop_subset["return_on_premium"].sum(), drop_m["max_drawdown"])
    logger.info("Other 54 (n=%d) Sharpe=%.4f mean_rop=%.4f cum_rop=%.2f maxDD=%.2f",
                keep_m["n"], keep_m["sharpe"], keep_m["mean_rop"],
                keep_subset["return_on_premium"].sum(), keep_m["max_drawdown"])

    total_rop_sum = trades["return_on_premium"].sum()
    drop_rop_sum = drop_subset["return_on_premium"].sum()
    contrib_share = drop_rop_sum / total_rop_sum if total_rop_sum != 0 else float("nan")
    logger.info("ABT+BA+KO cumulative ROP contribution share = %.4f (%.2f / %.2f)",
                contrib_share, drop_rop_sum, total_rop_sum)

    # ---- Summary JSON ----
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "cell_id": "B_spr_L15_S30_dte20",
        "locked_spec_path": str(LOCKED_SPEC_PATH),
        "locked_spec_sha256": sha256_file(LOCKED_SPEC_PATH),
        "source_trades_path": str(TRADES_PATH),
        "source_trades_sha256": sha256_file(TRADES_PATH),
        "sharpe_formula": "(mean_rop / std_rop(ddof=0)) * sqrt(252 / mean_hold_days)",
        "dropped_tickers": DROPS,
        "full_universe_metrics": base,
        "post_drop_metrics": pd_metrics,
        "drop_only_metrics": drop_m,
        "other_54_metrics": keep_m,
        "drop_cumulative_rop_share_of_total": contrib_share,
        "top5_by_sharpe_contribution": top5,
        "bottom5_by_sharpe_contribution": bot5,
        "ABT_BA_KO_in_bottom5": in_bottom,
        "bottom2_non_ABT_BA_KO": bottom2_other,
        "year_breakdown": year_rows,
        "scenarios": sens_rows,
        "direct_sharpe_verification": {
            "mean_rop": mu,
            "std_rop_ddof0": sd,
            "mean_hold_days": mh,
            "mu_over_sd": mu / sd,
            "sqrt_252_over_h": np.sqrt(252.0 / mh),
            "sharpe_direct": s_direct,
            "sharpe_via_helper": pd_metrics["sharpe"],
            "diff": abs(s_direct - pd_metrics["sharpe"]),
        },
        "post_drop_trades_path": str(OUT_TRADES),
        "post_drop_signals_path": str(OUT_SIGS),
        "n_trades_post_drop": int(len(post_drop_trades)),
        "n_tickers_post_drop": int(post_drop_trades["ticker"].nunique()),
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2, default=str))
    logger.info("Wrote summary.json")

    logger.info("=== DONE ===")


if __name__ == "__main__":
    main()
