"""Universe expansion: re-run locked winning cell B_spr_L15_S30_dte20 on
combined universe (57 original + 49 new = 106 candidate tickers, minus the
universally-dropped ABT/BA/KO).

Imports entry/path logic from locked_spec_backtest_2026_05_12/run_backtest.py
and contract selection logic from instrument_sweep_2026_05_12/run.py — does
not re-implement either.

Output:
  - entry_signals_combined.parquet  (entries on combined universe)
  - trades_path_combined.parquet    (underlying-path simulation per entry)
  - trades_combined.parquet         (the B_spr_L15_S30_dte20 cell priced)
  - per_ticker_audit_combined.csv   (per-ticker metrics + flag)
  - HEADLINE_COMPARISON.md          (pre vs post expansion side-by-side)
"""
from __future__ import annotations

import json
import math
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path("/home/user/workspace/optionsr_research/universe_expansion_2026_05_12")
ROOT.mkdir(parents=True, exist_ok=True)
LOG_PATH = ROOT / "run_combined.log"

WORKING_FRAME_PATH = Path(
    "/home/user/workspace/optionsr_research/bucket_a/pilot_2_8/_working_frame.parquet"
)

# Existing 57-ticker universe (original) — verbatim from
# locked_spec_backtest_2026_05_12/run_backtest.py
ORATS_TICKERS_57 = sorted(set([
    "MU","AMD","INTC","ORCL","NFLX","WMT","CRM","AMAT","LRCX","CVX",
    "QCOM","CAT","BAC","GS","CSCO","GE","C","TXN","INTU","IBM",
    "ADBE","BA","WFC","DELL","VZ","KO","ABT","MS","AXP","MRK",
    "AAPL","ABBV","AMZN","AVGO","BRK_B","COST","GLD","GOOGL","HD","IWM",
    "JNJ","JPM","LLY","MA","META","MSFT","NVDA","PG","QQQ","SPX",
    "SPY","TLT","TSLA","UNH","V","XLF","XOM",
]))

NEW_TICKERS_49 = sorted(set([
    "AMGN","BKNG","BLK","BMY","CMCSA","COIN","CRWD","DDOG","DE","DHR",
    "DIS","EMR","EOG","F","FCX","FTNT","GD","GILD","GM","HON",
    "HPE","ISRG","LMT","MCD","MDT","MMM","MPC","NEM","NKE","NOC",
    "NOW","NXPI","OXY","PANW","PEP","PFE","PLTR","PYPL","RTX","SBUX",
    "SCHW","SLB","T","TMO","TMUS","UBER","UNP","USB","ZTS",
]))

UNIVERSAL_DROPS = {"ABT", "BA", "KO"}

# Locked-spec date window (verbatim from run_backtest.py)
DATE_START = pd.Timestamp("2024-01-04")
DATE_END = pd.Timestamp("2026-05-07")

# Locked entry/exit hyperparams
PROFIT_ATR_MULT = 3.0
STOP_ATR_MULT = 2.0
STOP_CLOSE_DAYS = 2
TIME_STOP_DAYS = 30
DOT_COUNT_MIN = 5
DOT_COLORS = {1, 2, 3}
HIST_COLORS = {0, 3}

# Cell parameters (B_spr_L15_S30_dte20)
CELL_ID = "B_spr_L15_S30_dte20"
LAMBDA_LONG = 1.5
LAMBDA_SHORT = 3.0
DTE_TARGET = 20

# Baseline references for deflated Sharpe
BASELINE_N = 558       # Pilot 1 reference for Sx*sqrt(N/558)
PRE_EXPANSION_TRADES = 314  # post-drop 30-active universe (per task brief)
PRE_EXPANSION_SHARPE = 2.894
PRE_EXPANSION_ACTIVE_TICKERS = 30

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, mode="w"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("run_combined")

# Import contract selectors from instrument_sweep run.py (verbatim — do not redefine)
sys.path.insert(0, "/home/user/workspace/orats_adapter")
sys.path.insert(0, "/home/user/workspace/optionsr_research/instrument_sweep_2026_05_12")
from dispatcher import get_chain  # noqa: E402

# We cannot directly import instrument_sweep.run because importing it runs main()-free
# but pulls in a logger config. Instead, replicate the small subset of helper functions
# by importing them with __name__ guard. The file does have `if __name__ == "__main__": main()`
# so plain import is safe.
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location(
    "_isweep_run",
    "/home/user/workspace/optionsr_research/instrument_sweep_2026_05_12/run.py",
)
_isweep_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_isweep_run)

cached_chain = _isweep_run.cached_chain
select_spread_by_atr = _isweep_run.select_spread_by_atr
chain_mid_for_strike_expir = _isweep_run.chain_mid_for_strike_expir
intrinsic_call = _isweep_run.intrinsic_call

# ---------------------------------------------------------------------------
# Entry table (replicates run_backtest.build_entry_table) — kept local so we
# can pass an arbitrary ticker filter
# ---------------------------------------------------------------------------
def build_combined_entry_table(universe: list[str]) -> tuple[pd.DataFrame, dict]:
    log.info("Loading working frame ...")
    df = pd.read_parquet(WORKING_FRAME_PATH)
    df = df[df["ticker"].isin(universe)].sort_values(["ticker", "date"]).reset_index(drop=True)
    log.info("Working frame filtered to %d tickers: %d rows", df["ticker"].nunique(), len(df))

    df = df[df["date"] <= DATE_END].copy()

    in_sqz = (df["sqz_u__squeeze_type"] >= 1).astype(np.int8)

    def run_len(s: pd.Series) -> pd.Series:
        v = s.to_numpy()
        out = np.zeros_like(v, dtype=np.int32)
        c = 0
        for i, x in enumerate(v):
            c = c + 1 if x == 1 else 0
            out[i] = c
        return pd.Series(out, index=s.index)

    df["sqz_dot_count"] = (
        in_sqz.groupby(df["ticker"], group_keys=False).apply(run_len)
    ).astype(np.int32).values

    base = df[(df["date"] >= DATE_START) & (df["date"] <= DATE_END)].copy()
    n0 = len(base)
    log.info("Bars in entry window: %d", n0)

    regime_ok = base["regime_bucket_a_gate"].fillna(False).astype(bool)
    e8 = base["b3__ema_8"]; e21 = base["b3__ema_21"]; e34 = base["b3__ema_34"]
    e55 = base["b3__ema_55"]; e89 = base["ema_89_derived"]
    ema_ok = (e8 > e21) & (e21 > e34) & (e34 > e55) & (e55 > e89)
    close = base["close"]; atr21 = base["atr_21_derived"]
    zone_ok = (close.subtract(e21).abs() <= 1.0 * atr21)
    sqz_color_ok = base["sqz_u__squeeze_type"].isin(DOT_COLORS)
    dot_count_ok = base["sqz_dot_count"] >= DOT_COUNT_MIN
    hist_ok = base["sqz_u__momentum_color"].isin(HIST_COLORS)

    final_mask = regime_ok & ema_ok & zone_ok & sqz_color_ok & dot_count_ok & hist_ok
    n_final = int(final_mask.sum())
    log.info("Funnel: bars=%d regime=%d ema=%d zone=%d color=%d dots=%d hist=%d FINAL=%d",
             n0,
             int(regime_ok.sum()),
             int((regime_ok & ema_ok).sum()),
             int((regime_ok & ema_ok & zone_ok).sum()),
             int((regime_ok & ema_ok & zone_ok & sqz_color_ok).sum()),
             int((regime_ok & ema_ok & zone_ok & sqz_color_ok & dot_count_ok).sum()),
             int((regime_ok & ema_ok & zone_ok & sqz_color_ok & dot_count_ok & hist_ok).sum()),
             n_final)

    entries = base.loc[final_mask, [
        "ticker", "date", "open", "high", "low", "close",
        "atr_21_derived", "sqz_dot_count", "sqz_u__squeeze_type",
        "sqz_u__momentum_color",
    ]].rename(columns={
        "close": "entry_close",
        "atr_21_derived": "atr_entry",
        "sqz_u__squeeze_type": "dot_color",
        "sqz_u__momentum_color": "hist_color",
    }).reset_index(drop=True)
    return entries, df  # return full df too for path simulation


def simulate_path(df: pd.DataFrame, entries: pd.DataFrame) -> pd.DataFrame:
    """Verbatim port from run_backtest.simulate_path."""
    grouped = {t: g.reset_index(drop=True) for t, g in df.groupby("ticker", sort=False)}
    rows: list[dict] = []
    for t, sub in entries.groupby("ticker", sort=False):
        bars = grouped.get(t)
        if bars is None:
            continue
        idx_of = {d: i for i, d in enumerate(bars["date"].values)}
        close_arr = bars["close"].to_numpy()
        high_arr = bars["high"].to_numpy()
        date_arr = bars["date"].to_numpy()

        for r in sub.itertuples(index=False):
            entry_idx = idx_of.get(r.date)
            if entry_idx is None:
                continue
            entry_close = float(r.entry_close)
            atr = float(r.atr_entry)
            tp = entry_close + PROFIT_ATR_MULT * atr
            stop_lvl = entry_close - STOP_ATR_MULT * atr

            exit_idx = None
            exit_reason = None
            below_run = 0
            for k in range(1, TIME_STOP_DAYS + 1):
                j = entry_idx + k
                if j >= len(bars):
                    break
                if high_arr[j] >= tp:
                    exit_idx = j; exit_reason = "target"; break
                if close_arr[j] <= stop_lvl:
                    below_run += 1
                    if below_run >= STOP_CLOSE_DAYS:
                        exit_idx = j; exit_reason = "stop"; break
                else:
                    below_run = 0
            if exit_idx is None:
                j_max = min(entry_idx + TIME_STOP_DAYS, len(bars) - 1)
                if j_max > entry_idx:
                    exit_idx = j_max; exit_reason = "vertical"
                else:
                    continue
            rows.append({
                "ticker": t,
                "entry_date": r.date,
                "exit_date": date_arr[exit_idx],
                "entry_close": entry_close,
                "exit_close": float(close_arr[exit_idx]),
                "atr_entry": atr,
                "hold_days": exit_idx - entry_idx,
                "exit_reason": exit_reason,
                "dot_count": int(r.sqz_dot_count),
                "dot_color": int(r.dot_color),
                "hist_color": int(r.hist_color),
            })
    return pd.DataFrame(rows)


def price_spread_cell(trades_path: pd.DataFrame) -> pd.DataFrame:
    """Price the B_spr_L15_S30_dte20 cell on the provided trade paths."""
    rows: list[dict] = []
    skip_no_entry = 0
    n = len(trades_path)
    t0 = time.time()
    for i, r in enumerate(trades_path.itertuples(index=False), 1):
        chain_e = cached_chain(r.ticker, pd.Timestamp(r.entry_date))
        sel = select_spread_by_atr(chain_e, r.entry_close, r.atr_entry,
                                   LAMBDA_LONG, LAMBDA_SHORT, DTE_TARGET) if chain_e is not None else None
        if sel is None:
            skip_no_entry += 1
            continue
        chain_x = cached_chain(r.ticker, pd.Timestamp(r.exit_date))
        long_mid_x = chain_mid_for_strike_expir(chain_x, sel["long_strike"], sel["expir"], "call")
        short_mid_x = chain_mid_for_strike_expir(chain_x, sel["short_strike"], sel["expir"], "call")
        if np.isfinite(long_mid_x) and np.isfinite(short_mid_x):
            exit_spread = long_mid_x - short_mid_x
        else:
            long_intr = intrinsic_call(r.exit_close, sel["long_strike"])
            short_intr = intrinsic_call(r.exit_close, sel["short_strike"])
            exit_spread = max(0.0, long_intr - short_intr)
        pnl = exit_spread - sel["spread_cost"]
        rop = pnl / sel["spread_cost"] if sel["spread_cost"] > 0 else np.nan
        rows.append({
            "cell_id": CELL_ID,
            "ticker": r.ticker,
            "entry_date": r.entry_date,
            "exit_date": r.exit_date,
            "hold_days": r.hold_days,
            "exit_reason": r.exit_reason,
            "long_strike": sel["long_strike"],
            "short_strike": sel["short_strike"],
            "expir": sel["expir"],
            "dte_at_entry": sel["dte_at_entry"],
            "entry_long_mid": sel["long_mid"],
            "entry_short_mid": sel["short_mid"],
            "entry_spread_cost": sel["spread_cost"],
            "exit_spread_mid": exit_spread,
            "pnl": pnl,
            "return_on_premium": rop,
        })
        if i % 250 == 0:
            log.info("  priced %d/%d  elapsed=%.1fs  skip_no_entry=%d",
                     i, n, time.time() - t0, skip_no_entry)
    log.info("Priced cell %s: N=%d skip_no_entry=%d", CELL_ID, len(rows), skip_no_entry)
    return pd.DataFrame(rows)


def cell_metrics(trades: pd.DataFrame) -> dict:
    rop = trades["return_on_premium"].dropna()
    n = len(rop)
    if n == 0:
        return dict(n=0)
    mean_rop = float(rop.mean())
    std_rop = float(rop.std(ddof=0))
    mean_hold = float(trades["hold_days"].mean())
    win_rate = float((rop > 0).mean())
    sharpe = (mean_rop / std_rop) * math.sqrt(252.0 / mean_hold) if std_rop > 0 and mean_hold > 0 else np.nan
    sx_deflated = sharpe * math.sqrt(n / BASELINE_N) if np.isfinite(sharpe) else np.nan
    cumret = rop.cumsum().values
    peak = np.maximum.accumulate(cumret)
    dd = cumret - peak
    max_dd = float(dd.min())
    total_pnl = float(trades["pnl"].sum())
    return {
        "n": int(n),
        "win_rate": win_rate,
        "mean_rop": mean_rop,
        "std_rop": std_rop,
        "mean_hold_days": mean_hold,
        "sharpe": sharpe,
        "sx_deflated_558": sx_deflated,
        "max_dd": max_dd,
        "total_pnl": total_pnl,
    }


def per_ticker_audit(trades: pd.DataFrame, new_ticker_set: set[str]) -> pd.DataFrame:
    rows = []
    for tk, g in trades.groupby("ticker"):
        n = len(g)
        if n < 5:
            continue
        rop = g["return_on_premium"].dropna()
        n_eff = len(rop)
        mean_rop = float(rop.mean()) if n_eff > 0 else np.nan
        std_rop = float(rop.std(ddof=0)) if n_eff > 0 else np.nan
        mean_hold = float(g["hold_days"].mean())
        win_rate = float((rop > 0).mean()) if n_eff > 0 else np.nan
        sharpe = (mean_rop / std_rop) * math.sqrt(252.0 / mean_hold) \
            if std_rop and std_rop > 0 and mean_hold > 0 and np.isfinite(mean_rop) else np.nan
        total_pnl = float(g["pnl"].sum())
        cumret = rop.cumsum().values
        if len(cumret):
            peak = np.maximum.accumulate(cumret)
            dd = cumret - peak
            max_dd = float(dd.min())
        else:
            max_dd = np.nan
        is_new = tk in new_ticker_set
        flag = bool(is_new and np.isfinite(sharpe) and sharpe < 0 and total_pnl < 0)
        rows.append({
            "ticker": tk,
            "is_new": is_new,
            "n_trades": n,
            "hit_rate": win_rate,
            "mean_rop": mean_rop,
            "std_rop": std_rop,
            "mean_hold_days": mean_hold,
            "sharpe": sharpe,
            "total_pnl": total_pnl,
            "max_dd": max_dd,
            "flagged_drop_candidate": flag,
        })
    return pd.DataFrame(rows).sort_values(["is_new", "sharpe"], ascending=[False, True])


def main():
    t_start = datetime.utcnow()
    log.info("=" * 72)
    log.info("UNIVERSE EXPANSION COMBINED RUN  start=%s", t_start.isoformat())
    log.info("=" * 72)

    universe_all = sorted(set(ORATS_TICKERS_57) | set(NEW_TICKERS_49))
    universe_active = [t for t in universe_all if t not in UNIVERSAL_DROPS]
    log.info("Universe full=%d active(after ABT/BA/KO drop)=%d  new=%d",
             len(universe_all), len(universe_active), len(NEW_TICKERS_49))

    # Entries + path on combined active universe
    entries, df_full = build_combined_entry_table(universe_active)
    log.info("Entries on combined universe: %d", len(entries))
    entries.to_parquet(ROOT / "entry_signals_combined.parquet", index=False)

    trades_path = simulate_path(df_full, entries)
    log.info("Trade paths (post path-sim): %d", len(trades_path))
    trades_path.to_parquet(ROOT / "trades_path_combined.parquet", index=False)

    # Price the B_spr_L15_S30_dte20 cell
    trades = price_spread_cell(trades_path)
    trades.to_parquet(ROOT / "trades_combined.parquet", index=False)
    log.info("Wrote trades_combined.parquet: %d rows", len(trades))

    # Headline metrics on full combined universe (no new drops)
    metrics = cell_metrics(trades)
    log.info("Headline metrics: %s", metrics)

    # Per-ticker audit
    new_set = set(NEW_TICKERS_49) - UNIVERSAL_DROPS
    audit = per_ticker_audit(trades, new_set)
    audit.to_csv(ROOT / "per_ticker_audit_combined.csv", index=False)
    log.info("Per-ticker audit rows: %d", len(audit))

    # Flagged new tickers
    flagged = audit[audit["flagged_drop_candidate"]].copy()
    log.info("Flagged net-negative new tickers (n=%d): %s",
             len(flagged), flagged["ticker"].tolist())

    # Coverage report
    n_tickers_with_trades = trades["ticker"].nunique()
    n_new_tickers_with_trades = trades[trades["ticker"].isin(new_set)]["ticker"].nunique()
    log.info("Combined trades: N=%d  tickers_with_trades=%d  new_tickers_with_trades=%d",
             len(trades), n_tickers_with_trades, n_new_tickers_with_trades)

    # Write summary JSON
    summary = {
        "cell_id": CELL_ID,
        "universe_size_full": len(universe_all),
        "universe_size_active_post_drops": len(universe_active),
        "new_tickers_count": len(NEW_TICKERS_49),
        "universal_drops": sorted(UNIVERSAL_DROPS),
        "date_window": [str(DATE_START.date()), str(DATE_END.date())],
        "entries_total": int(len(entries)),
        "trade_paths_total": int(len(trades_path)),
        "trades_priced": int(len(trades)),
        "tickers_with_trades": int(n_tickers_with_trades),
        "new_tickers_with_trades": int(n_new_tickers_with_trades),
        "headline": metrics,
        "flagged_new_negative": flagged["ticker"].tolist(),
        "started_utc": t_start.isoformat(),
        "elapsed_s": (datetime.utcnow() - t_start).total_seconds(),
    }
    (ROOT / "summary_combined.json").write_text(json.dumps(summary, indent=2, default=str))
    log.info("Wrote summary_combined.json")

    # Headline comparison MD
    write_headline_md(metrics, summary)
    log.info("DONE")


def write_headline_md(metrics: dict, summary: dict):
    pre_n = PRE_EXPANSION_TRADES
    pre_sx = PRE_EXPANSION_SHARPE
    pre_active = PRE_EXPANSION_ACTIVE_TICKERS

    sharpe = metrics.get("sharpe", float("nan"))
    n = metrics.get("n", 0)
    sx_def = metrics.get("sx_deflated_558", float("nan"))
    hit = metrics.get("win_rate", float("nan"))
    mean_hold = metrics.get("mean_hold_days", float("nan"))
    mean_rop = metrics.get("mean_rop", float("nan"))
    max_dd = metrics.get("max_dd", float("nan"))

    delta_sharpe = sharpe - pre_sx if isinstance(sharpe, float) and not math.isnan(sharpe) else float("nan")
    delta_n = n - pre_n
    direction = "preserves" if abs(delta_sharpe) < 0.25 else ("improves" if delta_sharpe > 0 else "degrades")

    md = f"""# Headline comparison — B_spr_L15_S30_dte20

Date: 2026-05-12 (post-expansion run, combined universe)

| Metric | Pre-expansion (post-drop 30 active) | Post-expansion (combined active 103) |
|---|---:|---:|
| Active tickers | {pre_active} | {summary['universe_size_active_post_drops']} |
| Total trades (N) | {pre_n} | {n} |
| Sharpe (mean/std × sqrt(252/mean_hold)) | {pre_sx:.3f} | {sharpe:.3f} |
| Deflated Sharpe (Sx × sqrt(N/558)) | {pre_sx * math.sqrt(pre_n/558):.3f} | {sx_def:.3f} |
| Max drawdown (cum ROP units) | n/a | {max_dd:.3f} |
| Hit rate | n/a | {hit:.3f} |
| Mean hold days | n/a | {mean_hold:.2f} |
| Mean return on premium | n/a | {mean_rop:.3f} |

## Verdict

The expansion {direction} the cell.  Sharpe shifted by {delta_sharpe:+.3f}
({sharpe:.3f} vs {pre_sx:.3f}), and trade count moved by {delta_n:+d}
({n} vs {pre_n}). With deflation by sqrt(N/{BASELINE_N}), the post-expansion
S× = {sx_def:.3f} vs pre-expansion S× = {pre_sx * math.sqrt(pre_n/558):.3f}.

Flagged net-negative new tickers (Sharpe < 0 AND total P&L < 0, ≥5 trades):
{", ".join(summary['flagged_new_negative']) or "(none)"}

Halt before AFML gates and held-out CV, per task spec.
"""
    (ROOT / "HEADLINE_COMPARISON.md").write_text(md)


if __name__ == "__main__":
    main()
