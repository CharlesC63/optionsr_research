"""Bucket A Pilot 1 — Triple-barrier baseline measurement.

Walks forward from each of the 558 Pilot 1 B-h=5 gate-firing entries on the
leak-free feature matrix, applying the LOCKED triple-barrier exit rule that
matches the user's discretionary trading specification:

- Anchor:        ema_21 (daily, recomputed each bar — moves with the market)
- ATR lock:      ATR_21 captured at the entry bar (constant per-trade)
- Upper barrier (WIN):   close_k >= ema_21(k) + 3 * ATR_at_entry
- Lower barrier (LOSS):  EITHER
    (1) two-day persistence:
        close_{k-1} < ema_21(k-1) - 1 * ATR_at_entry
        AND close_k  < ema_21(k)   - 1 * ATR_at_entry
    (2) strong close:
        close_k < ema_21(k) - 1.5 * ATR_at_entry
- Vertical barrier (NEUTRAL): exit on bar t+20 close if neither side hit.
- Tie-break:     If a single bar triggers both upper and lower, label LOSS.

Pure measurement: no ML, no tuning. Used to compute the gate-only triple-barrier
baseline that Pilot 3 must beat.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Locked constants — DO NOT modify without an explicit brief amendment.
# ---------------------------------------------------------------------------

UPPER_MULT: float = 3.0           # WIN at ema_21 + 3 * ATR_entry
LOWER_PERSIST_MULT: float = 1.0   # LOSS persistence threshold (two-day)
LOWER_STRONG_MULT: float = 1.5    # LOSS strong-close threshold
VERTICAL_DAYS: int = 20           # NEUTRAL at +20 trading bars

LABEL_WIN: str = "WIN"
LABEL_LOSS: str = "LOSS"
LABEL_NEUTRAL: str = "NEUTRAL"

REASON_WIN_UPPER: str = "WIN_UPPER"
REASON_LOSS_PERSIST: str = "LOSS_LOWER_PERSISTENCE"
REASON_LOSS_STRONG: str = "LOSS_LOWER_STRONG"
REASON_LOSS_TIE: str = "LOSS_TIE"
REASON_NEUTRAL_VERTICAL: str = "NEUTRAL_VERTICAL"
REASON_NEUTRAL_EOD: str = "NEUTRAL_END_OF_DATA"

EXIT_REASONS = (
    REASON_WIN_UPPER,
    REASON_LOSS_PERSIST,
    REASON_LOSS_STRONG,
    REASON_LOSS_TIE,
    REASON_NEUTRAL_VERTICAL,
    REASON_NEUTRAL_EOD,
)


# ---------------------------------------------------------------------------
# Core barrier function
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TripleBarrierExit:
    exit_offset: int      # number of bars after entry (>=1, exit on bar t+offset close)
    exit_close: float
    exit_reason: str      # one of EXIT_REASONS
    label: str            # WIN / LOSS / NEUTRAL


def evaluate_triple_barrier(
    closes: np.ndarray,
    emas: np.ndarray,
    atr_entry: float,
    upper_mult: float = UPPER_MULT,
    lower_persist_mult: float = LOWER_PERSIST_MULT,
    lower_strong_mult: float = LOWER_STRONG_MULT,
    vertical_days: int = VERTICAL_DAYS,
) -> TripleBarrierExit:
    """Apply the locked triple-barrier rule to a forward-bar window.

    Inputs
    ------
    closes : np.ndarray of shape (n,)
        closes[0] is the entry-bar close C_t. closes[1..vertical_days] are the
        forward bars (t+1, t+2, ..., t+vertical_days).
    emas : np.ndarray of shape (n,)
        emas[0] is ema_21 at entry; emas[k] is ema_21 at bar t+k.
    atr_entry : float
        ATR_21 captured at the entry bar. Held constant for the life of the
        trade.
    upper_mult, lower_persist_mult, lower_strong_mult : float
        Barrier multipliers (locked defaults match brief specification).
    vertical_days : int
        Maximum hold in trading bars. Defaults to 20.

    Returns
    -------
    TripleBarrierExit
        exit_offset is the number of bars after entry on which the trade
        exits (>=1). If end-of-data is reached before any barrier, the trade
        exits on the last available bar with reason NEUTRAL_END_OF_DATA.
    """
    if not np.isfinite(atr_entry) or atr_entry <= 0:
        raise ValueError(f"atr_entry must be positive finite, got {atr_entry}")
    if closes.shape != emas.shape:
        raise ValueError("closes and emas must have identical shape")
    n = closes.shape[0]
    if n < 2:
        raise ValueError("Need at least entry bar + 1 forward bar")

    # Max forward bar index reachable in the supplied window
    max_k = min(vertical_days, n - 1)

    # Pre-compute lower-Keltner reference per bar: ema(k) - 1 * ATR_entry.
    lower_persist_ref = emas - lower_persist_mult * atr_entry  # threshold for "below by >=1 ATR"

    for k in range(1, max_k + 1):
        c_k = closes[k]
        e_k = emas[k]

        upper_hit = c_k >= e_k + upper_mult * atr_entry

        # Persistence condition needs both today and prior day below threshold.
        # Prior day is k-1; for k==1 the prior day is the entry bar itself
        # (close_t vs ema_t at entry). The entry bar is INCLUDED in persistence
        # checks per AFML convention: if entry close is already below ema-1ATR
        # and the very next bar also is, that is two consecutive sub-Keltner
        # closes — a LOSS.
        prev_below = closes[k - 1] < lower_persist_ref[k - 1]
        curr_below = closes[k] < lower_persist_ref[k]
        persist_hit = bool(prev_below and curr_below)

        strong_hit = c_k < e_k - lower_strong_mult * atr_entry

        lower_hit = persist_hit or strong_hit

        if upper_hit and lower_hit:
            # Tie-break: conservative AFML default — call it a LOSS.
            return TripleBarrierExit(
                exit_offset=k,
                exit_close=float(c_k),
                exit_reason=REASON_LOSS_TIE,
                label=LABEL_LOSS,
            )
        if upper_hit:
            return TripleBarrierExit(
                exit_offset=k,
                exit_close=float(c_k),
                exit_reason=REASON_WIN_UPPER,
                label=LABEL_WIN,
            )
        if lower_hit:
            # Strong-close takes documentary precedence over persistence when both
            # fire on the same bar (strong is the more severe condition).
            reason = REASON_LOSS_STRONG if strong_hit else REASON_LOSS_PERSIST
            return TripleBarrierExit(
                exit_offset=k,
                exit_close=float(c_k),
                exit_reason=reason,
                label=LABEL_LOSS,
            )

    # No barrier hit within the supplied window.
    if max_k >= vertical_days:
        return TripleBarrierExit(
            exit_offset=vertical_days,
            exit_close=float(closes[vertical_days]),
            exit_reason=REASON_NEUTRAL_VERTICAL,
            label=LABEL_NEUTRAL,
        )
    # End-of-data short circuit.
    return TripleBarrierExit(
        exit_offset=max_k,
        exit_close=float(closes[max_k]),
        exit_reason=REASON_NEUTRAL_EOD,
        label=LABEL_NEUTRAL,
    )


# ---------------------------------------------------------------------------
# Data loading helpers (mirror Pilot 1 baseline conventions)
# ---------------------------------------------------------------------------

def load_close_panel(
    tickers: Iterable[str],
    panel_dirs: Iterable[str],
) -> pd.DataFrame:
    """Load OHLC closes for the supplied tickers, scanning panel_dirs in order."""
    frames = []
    for tkr in tickers:
        for d_root in panel_dirs:
            fp = Path(d_root) / f"{tkr}.parquet"
            if fp.exists():
                d = pd.read_parquet(fp, columns=["ticker", "date", "high", "low", "close"])
                d["date"] = pd.to_datetime(d["date"]).dt.normalize()
                frames.append(d)
                break
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["ticker", "date"]).reset_index(drop=True)


def compute_atr_21(panel: pd.DataFrame) -> pd.DataFrame:
    """Add Wilder ATR_21 to the panel (per-ticker)."""
    parts = []
    for tkr, g in panel.groupby("ticker", sort=False):
        g = g.sort_values("date").copy()
        prev_close = g["close"].shift(1)
        tr = pd.concat(
            [
                (g["high"] - g["low"]).abs(),
                (g["high"] - prev_close).abs(),
                (g["low"] - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        g["atr_21"] = tr.ewm(alpha=1.0 / 21.0, adjust=False, min_periods=21).mean()
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
# Per-entry trade walk
# ---------------------------------------------------------------------------

def walk_trade(
    ticker: str,
    entry_date: pd.Timestamp,
    panel_ticker: pd.DataFrame,
    ema_ticker: pd.DataFrame,
) -> dict | None:
    """Walk a single entry forward and apply the triple barrier.

    `panel_ticker`: per-ticker frame with columns date, close, atr_21 sorted ascending.
    `ema_ticker`:   per-ticker frame with columns date, b3__ema_21 sorted ascending.

    Returns a result dict or None if the entry cannot be resolved (insufficient
    data, missing ATR).
    """
    # Locate entry bar
    p = panel_ticker
    idx_arr = np.flatnonzero(p["date"].values == np.datetime64(entry_date))
    if len(idx_arr) == 0:
        return {
            "skipped": True,
            "skip_reason": "entry_date_not_in_panel",
        }
    i_entry = int(idx_arr[0])
    n_panel = len(p)
    atr_entry = float(p["atr_21"].iloc[i_entry])
    if not np.isfinite(atr_entry) or atr_entry <= 0:
        return {"skipped": True, "skip_reason": "atr_entry_nan_or_nonpos"}

    entry_close = float(p["close"].iloc[i_entry])

    # Window: entry bar plus up to VERTICAL_DAYS forward bars
    end_excl = min(i_entry + VERTICAL_DAYS + 1, n_panel)
    window_dates = p["date"].iloc[i_entry:end_excl].values
    window_closes = p["close"].iloc[i_entry:end_excl].values.astype(float)

    # Pull aligned ema_21 from the matrix for those exact dates.
    em = ema_ticker
    em_idx = em.set_index("date")["b3__ema_21"]
    aligned_emas = em_idx.reindex(pd.DatetimeIndex(window_dates))
    if aligned_emas.isna().any():
        # Fill missing ema bars by reindex-after-sort; if entry ema is NaN, skip.
        if pd.isna(aligned_emas.iloc[0]):
            return {"skipped": True, "skip_reason": "ema_entry_nan"}
        # Forward-fill any tail NaN to avoid spurious barrier-not-hit; this is
        # only relevant if matrix is truncated before panel.
        aligned_emas = aligned_emas.ffill()
    emas = aligned_emas.values.astype(float)

    if len(window_closes) < 2:
        return {"skipped": True, "skip_reason": "no_forward_bars"}

    res = evaluate_triple_barrier(window_closes, emas, atr_entry)

    exit_date = pd.Timestamp(window_dates[res.exit_offset])
    realized_return = (res.exit_close - entry_close) / entry_close

    return {
        "skipped": False,
        "ticker": ticker,
        "entry_ts": pd.Timestamp(entry_date),
        "entry_close": entry_close,
        "entry_atr_21": atr_entry,
        "exit_ts": exit_date,
        "exit_close": res.exit_close,
        "hold_days": int(res.exit_offset),
        "exit_reason": res.exit_reason,
        "realized_return": float(realized_return),
        "label": res.label,
    }


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def summarize(results: pd.DataFrame, n_skipped: int) -> dict:
    n = len(results)
    n_win = int((results["label"] == LABEL_WIN).sum())
    n_loss = int((results["label"] == LABEL_LOSS).sum())
    n_neutral = int((results["label"] == LABEL_NEUTRAL).sum())

    decisive = n_win + n_loss
    win_rate = (n_win / decisive) if decisive > 0 else float("nan")
    win_rate_inclusive = (n_win / n) if n > 0 else float("nan")

    def _mean_hold(mask: pd.Series) -> float:
        s = results.loc[mask, "hold_days"]
        return float(s.mean()) if len(s) > 0 else float("nan")

    mean_hold_overall = _mean_hold(pd.Series([True] * n, index=results.index))
    mean_hold_win = _mean_hold(results["label"] == LABEL_WIN)
    mean_hold_loss = _mean_hold(results["label"] == LABEL_LOSS)
    mean_hold_neutral = _mean_hold(results["label"] == LABEL_NEUTRAL)

    rets = results["realized_return"].values.astype(float)
    mean_ret = float(np.nanmean(rets)) if n > 0 else float("nan")
    median_ret = float(np.nanmedian(rets)) if n > 0 else float("nan")
    return_std = float(np.nanstd(rets, ddof=1)) if n >= 2 else float("nan")

    # Sharpe (annualized) on the realized per-trade returns, scaled by
    # 252 / mean_hold_days_overall (returns are not per-day; they are per-trade
    # over variable hold lengths, so we scale by trades-per-year).
    if n >= 2 and return_std > 0 and mean_hold_overall > 0:
        trades_per_year = 252.0 / mean_hold_overall
        sharpe = float((mean_ret / return_std) * np.sqrt(trades_per_year))
    else:
        sharpe = float("nan")

    exit_reason_counts = {r: int((results["exit_reason"] == r).sum()) for r in EXIT_REASONS}

    return {
        "n_trades": n,
        "n_win": n_win,
        "n_loss": n_loss,
        "n_neutral": n_neutral,
        "n_skipped": int(n_skipped),
        "win_rate": win_rate,
        "win_rate_inclusive": win_rate_inclusive,
        "mean_hold_days_overall": mean_hold_overall,
        "mean_hold_days_win": mean_hold_win,
        "mean_hold_days_loss": mean_hold_loss,
        "mean_hold_days_neutral": mean_hold_neutral,
        "sharpe": sharpe,
        "mean_return": mean_ret,
        "median_return": median_ret,
        "return_std": return_std,
        "exit_reason_breakdown": exit_reason_counts,
    }


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

DEFAULT_ENTRIES = "/home/user/workspace/optionsr_research/bucket_a/pilot_1_hygiene/per_variant/B_N5_h5.parquet"
DEFAULT_MATRIX = "/home/user/workspace/optionsr_research/feature_matrix_v3_regime_expanded_leakfree.parquet"
DEFAULT_PANEL_DIRS = (
    "/home/user/workspace/sleeve_A_30pit_v2/panel_volume_joined",
    "/home/user/workspace/sleeve_A_30pit_v2/panel_volume_joined_expanded",
)
DEFAULT_OUT_DIR = "/home/user/workspace/optionsr_research/bucket_a/pilot_1_triple_barrier"


def run(
    entries_path: str = DEFAULT_ENTRIES,
    matrix_path: str = DEFAULT_MATRIX,
    panel_dirs: Iterable[str] = DEFAULT_PANEL_DIRS,
    out_dir: str = DEFAULT_OUT_DIR,
) -> dict:
    """Execute the full Pilot 1 triple-barrier walk and persist artifacts."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    entries = pd.read_parquet(entries_path)
    entries = entries[["ticker", "date"]].copy()
    entries["date"] = pd.to_datetime(entries["date"]).dt.normalize()
    entries = entries.sort_values(["ticker", "date"]).reset_index(drop=True)

    tickers = sorted(entries["ticker"].unique().tolist())

    panel = load_close_panel(tickers, panel_dirs)
    panel = compute_atr_21(panel)
    matrix = pd.read_parquet(matrix_path, columns=["ticker", "date", "b3__ema_21"])
    matrix["date"] = pd.to_datetime(matrix["date"]).dt.normalize()

    # Per-ticker shards for fast lookups
    panel_by_t = {t: g.reset_index(drop=True) for t, g in panel.groupby("ticker", sort=False)}
    matrix_by_t = {t: g.reset_index(drop=True) for t, g in matrix.groupby("ticker", sort=False)}

    rows = []
    skipped_log = []
    for r in entries.itertuples(index=False):
        tkr = r.ticker
        ed = r.date
        if tkr not in panel_by_t:
            skipped_log.append({"ticker": tkr, "date": ed, "skip_reason": "panel_missing"})
            continue
        if tkr not in matrix_by_t:
            skipped_log.append({"ticker": tkr, "date": ed, "skip_reason": "matrix_missing"})
            continue
        res = walk_trade(tkr, ed, panel_by_t[tkr], matrix_by_t[tkr])
        if res is None:
            skipped_log.append({"ticker": tkr, "date": ed, "skip_reason": "unknown"})
            continue
        if res.get("skipped"):
            skipped_log.append({"ticker": tkr, "date": ed, "skip_reason": res["skip_reason"]})
            continue
        rows.append(res)

    results = pd.DataFrame(rows)
    # Drop the 'skipped' bookkeeping column from the per-trade table
    if "skipped" in results.columns:
        results = results.drop(columns=["skipped"])

    results = results[[
        "entry_ts", "ticker", "entry_close", "entry_atr_21",
        "exit_ts", "exit_close", "hold_days", "exit_reason",
        "realized_return", "label",
    ]]
    results.to_parquet(out_p / "results.parquet", index=False)
    results.to_csv(out_p / "results.csv", index=False)

    summary = summarize(results, n_skipped=len(skipped_log))

    import json
    with open(out_p / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    if skipped_log:
        pd.DataFrame(skipped_log).to_csv(out_p / "skipped_log.csv", index=False)

    return {"results": results, "summary": summary, "skipped": skipped_log, "out_dir": str(out_p)}


if __name__ == "__main__":
    out = run()
    import json
    print(json.dumps(out["summary"], indent=2, default=str))
