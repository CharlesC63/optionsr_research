"""Bucket A Pilot 1 baseline IC measurement.

Computes baseline information coefficient, win-rate, and ten other diagnostic
metrics for the locked Bucket A setup across four entry-trigger variants and
three forward-return horizons. No ML, no tuning — pure signal measurement.

Locked Bucket A hard gate (all must be true on the entry bar):
    1. EMA stack ascending: ema_8 > ema_21 > ema_34 > ema_55 > ema_89
    2. Spot inside Keltner pullback zone: |close - ema_21| <= 1.0 * ATR_21
    3. Regime gate: regime_bucket_a_gate == True
    4. Squeeze compression active: sqz_u__squeeze_type >= 2 AND
       sqz_u__is_squeeze_over == 0

Variant triggers layered on top of the hard gate:
    A: sqz_u__entered_mid_squeeze == 1 OR sqz_u__entered_high_squeeze == 1
    B: sqz_u__squeeze_type >= 2 for >= N consecutive bars AND
       sqz_u__momentum_increasing == 1 (test N in {3, 5, 8})
    C: Within last 3 bars close < ema_21 then current close > ema_21
    D: (A trigger OR B trigger with N=5) AND (ten_x__signal == 1 OR
       momcont__signal == 1)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


# Default paths
DEFAULT_MATRIX = "/home/user/workspace/optionsr_research/feature_matrix_v3_regime_clean.parquet"
DEFAULT_PANEL_DIR = "/home/user/workspace/sleeve_A_30pit_v2/panel_volume_joined"
DEFAULT_PANEL_DIR_EXTRA = "/home/user/workspace/sleeve_A_30pit_v2/panel_volume_joined_expanded"
DEFAULT_OUT = "/home/user/workspace/optionsr_research/bucket_a/pilot_1/"

# IC measurement window (post-warmup, regime gate active)
IC_START = pd.Timestamp("2024-01-02")
IC_END = pd.Timestamp("2026-05-08")

# ORATS-covered cohort (27 tickers with full 371-col feature coverage).
# The complementary cohort is all other matrix tickers (equity-only, 37 ORATS
# option columns are NaN by design).
ORATS_27_TICKERS = frozenset({
    "AAPL", "ABBV", "AMZN", "AVGO", "BRK_B", "COST", "GLD", "GOOGL", "HD",
    "IWM", "JNJ", "JPM", "LLY", "MA", "META", "MSFT", "NVDA", "PG", "QQQ",
    "SPX", "SPY", "TLT", "TSLA", "UNH", "V", "XLF", "XOM",
})


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_close_panel(
    tickers: Iterable[str],
    panel_dir: str = DEFAULT_PANEL_DIR,
    panel_dir_extra: str | None = None,
) -> pd.DataFrame:
    """Load OHLC close+high+low panel for the supplied tickers.

    Scans `panel_dir` first; if a ticker is not found there and `panel_dir_extra`
    is supplied, scans `panel_dir_extra` as a fallback. This supports the
    expanded universe where the 27 ORATS-covered names live in the original
    panel directory and the 79 added equity-only names live in the expanded
    panel directory.

    Returns a long DataFrame with columns ticker, date, open, high, low, close.
    """
    frames = []
    extras = [d for d in [panel_dir, panel_dir_extra] if d]
    for tkr in tickers:
        loaded = False
        for d_root in extras:
            fp = Path(d_root) / f"{tkr}.parquet"
            if fp.exists():
                d = pd.read_parquet(fp, columns=["ticker", "date", "open", "high", "low", "close"])
                d["date"] = pd.to_datetime(d["date"]).dt.normalize()
                frames.append(d)
                loaded = True
                break
        # silently skip if not found in any source
        _ = loaded
    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values(["ticker", "date"]).reset_index(drop=True)
    return out


def derive_ema_89_and_atr_21(panel: pd.DataFrame) -> pd.DataFrame:
    """Add ema_89 (ewm span=89, adjust=False) and ATR_21 (Wilder true range) per ticker."""
    parts = []
    for tkr, g in panel.groupby("ticker", sort=False):
        g = g.sort_values("date").copy()
        # EMA 89
        g["ema_89_derived"] = g["close"].ewm(span=89, adjust=False).mean()
        # True range
        prev_close = g["close"].shift(1)
        tr = pd.concat(
            [
                (g["high"] - g["low"]).abs(),
                (g["high"] - prev_close).abs(),
                (g["low"] - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        # Wilder ATR with span 21 (alpha = 1/21)
        g["atr_21_derived"] = tr.ewm(alpha=1.0 / 21.0, adjust=False, min_periods=21).mean()
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def build_working_frame(
    matrix_path: str = DEFAULT_MATRIX,
    panel_dir: str = DEFAULT_PANEL_DIR,
    panel_dir_extra: str | None = None,
) -> pd.DataFrame:
    """Join the feature matrix with raw OHLC and derived ema_89 / ATR_21.

    `panel_dir_extra` is used as a fallback panel root for tickers not present
    in `panel_dir` (expanded universe support).
    """
    fm = pd.read_parquet(matrix_path)
    fm["date"] = pd.to_datetime(fm["date"]).dt.normalize()
    tickers = sorted(fm["ticker"].unique())
    panel = load_close_panel(tickers, panel_dir=panel_dir, panel_dir_extra=panel_dir_extra)
    panel = derive_ema_89_and_atr_21(panel)
    merged = fm.merge(panel[["ticker", "date", "open", "high", "low", "close", "ema_89_derived", "atr_21_derived"]],
                      on=["ticker", "date"], how="left")
    merged = merged.sort_values(["ticker", "date"]).reset_index(drop=True)
    return merged


# ---------------------------------------------------------------------------
# Setup filter (hard gate)
# ---------------------------------------------------------------------------

def hard_gate(df: pd.DataFrame) -> pd.Series:
    """Boolean mask of the locked Bucket A hard gate."""
    ema_stack = (
        (df["b3__ema_8"] > df["b3__ema_21"]) &
        (df["b3__ema_21"] > df["b3__ema_34"]) &
        (df["b3__ema_34"] > df["b3__ema_55"]) &
        (df["b3__ema_55"] > df["ema_89_derived"])
    )
    keltner_zone = (df["close"] - df["b3__ema_21"]).abs() <= 1.0 * df["atr_21_derived"]
    regime = df["regime_bucket_a_gate"].fillna(False).astype(bool)
    squeeze = (df["sqz_u__squeeze_type"] >= 2) & (df["sqz_u__is_squeeze_over"] == 0)
    return (ema_stack & keltner_zone & regime & squeeze).fillna(False)


# ---------------------------------------------------------------------------
# Trigger variants
# ---------------------------------------------------------------------------

def variant_a_trigger(df: pd.DataFrame) -> pd.Series:
    """First bar of mid- or high-compression entry."""
    a = (df["sqz_u__entered_mid_squeeze"] == 1) | (df["sqz_u__entered_high_squeeze"] == 1)
    return a.fillna(False)


def variant_b_trigger(df: pd.DataFrame, n_bars: int = 5) -> pd.Series:
    """Squeeze type >= 2 for >= n_bars consecutive bars, and momentum increasing now."""
    in_sqz = (df["sqz_u__squeeze_type"] >= 2).astype(int)

    def run_len(g):
        # Per-ticker rolling run-length of consecutive 1s.
        v = g.values
        out = np.zeros_like(v, dtype=int)
        c = 0
        for i, x in enumerate(v):
            c = c + 1 if x == 1 else 0
            out[i] = c
        return pd.Series(out, index=g.index)

    rl = in_sqz.groupby(df["ticker"]).transform(run_len)
    mature = rl >= n_bars
    mom_up = (df["sqz_u__momentum_increasing"] == 1).fillna(False)
    return (mature & mom_up).fillna(False)


def variant_c_trigger(df: pd.DataFrame) -> pd.Series:
    """Keltner dip-buy: close < ema_21 within last 3 bars, then close > ema_21 now."""
    below = (df["close"] < df["b3__ema_21"]).astype(int)
    # any below in t-1, t-2, t-3 (exclusive of current bar)
    def any_below(g):
        return (g.shift(1).fillna(0) + g.shift(2).fillna(0) + g.shift(3).fillna(0)) > 0
    recent_dip = below.groupby(df["ticker"]).transform(any_below)
    now_above = df["close"] > df["b3__ema_21"]
    return (recent_dip & now_above).fillna(False)


def variant_d_trigger(df: pd.DataFrame, n_bars_for_b: int = 5) -> pd.Series:
    """A OR B(N=5), AND (ten_x__signal == 1 OR momcont__signal == 1)."""
    a = variant_a_trigger(df)
    b = variant_b_trigger(df, n_bars=n_bars_for_b)
    cross_conf = ((df["ten_x__signal"] == 1) | (df["momcont__signal"] == 1)).fillna(False)
    return ((a | b) & cross_conf).fillna(False)


def trigger_mask(df: pd.DataFrame, variant: str, n_bars: int = 5) -> pd.Series:
    """Returns the boolean trigger mask for the named variant, applied after hard gate."""
    if variant == "A":
        return variant_a_trigger(df)
    if variant == "B":
        return variant_b_trigger(df, n_bars=n_bars)
    if variant == "C":
        return variant_c_trigger(df)
    if variant == "D":
        return variant_d_trigger(df, n_bars_for_b=n_bars)
    raise ValueError(f"Unknown variant: {variant}")


# ---------------------------------------------------------------------------
# Forward returns and triple-barrier
# ---------------------------------------------------------------------------

def attach_forward_returns(df: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    """Add fwd_ret_h and forward close prices per horizon h in horizons (per-ticker)."""
    out = df.copy()
    for h in horizons:
        out[f"fwd_close_{h}"] = out.groupby("ticker")["close"].shift(-h)
        out[f"fwd_ret_{h}"] = out[f"fwd_close_{h}"] / out["close"] - 1.0
    return out


def triple_barrier_hit(df: pd.DataFrame, h: int, pt_mult: float = 1.0, sl_mult: float = 1.0) -> pd.DataFrame:
    """Observational triple-barrier: from each row, scan next h bars for first
    touch of close +/- pt_mult * ATR_21. Returns columns hit_target, hit_stop,
    days_to_target.
    """
    g_rows = []
    for tkr, g in df.groupby("ticker", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        close = g["close"].values
        high = g["high"].values
        low = g["low"].values
        atr = g["atr_21_derived"].values
        n = len(g)
        hit_t = np.zeros(n, dtype=bool)
        hit_s = np.zeros(n, dtype=bool)
        d2t = np.full(n, np.nan)
        for i in range(n):
            a = atr[i]
            if not np.isfinite(a) or a <= 0:
                continue
            up = close[i] + pt_mult * a
            dn = close[i] - sl_mult * a
            end = min(i + h, n - 1)
            target_day = None
            stop_day = None
            for j in range(i + 1, end + 1):
                if high[j] >= up and target_day is None:
                    target_day = j - i
                if low[j] <= dn and stop_day is None:
                    stop_day = j - i
                if target_day is not None or stop_day is not None:
                    break
            if target_day is not None and (stop_day is None or target_day <= stop_day):
                hit_t[i] = True
                d2t[i] = target_day
            elif stop_day is not None:
                hit_s[i] = True
        gout = g[["ticker", "date"]].copy()
        gout[f"hit_target_{h}"] = hit_t
        gout[f"hit_stop_{h}"] = hit_s
        gout[f"days_to_target_{h}"] = d2t
        g_rows.append(gout)
    return pd.concat(g_rows, ignore_index=True)


# ---------------------------------------------------------------------------
# Metric cell computation
# ---------------------------------------------------------------------------

def compute_cell_metrics(
    df_in: pd.DataFrame,
    in_setup: pd.Series,
    h: int,
    triple_barrier_df: pd.DataFrame,
) -> dict:
    """Compute the 10-metric suite plus diagnostics for one variant-horizon cell."""
    df = df_in.copy()
    df["in_setup"] = in_setup.astype(int).values
    df = df.merge(triple_barrier_df, on=["ticker", "date"], how="left")

    # Restrict to IC measurement window
    in_win = (df["date"] >= IC_START) & (df["date"] <= IC_END)
    df = df[in_win].reset_index(drop=True)

    # Drop rows lacking forward return (end-of-sample)
    has_fwd = df[f"fwd_ret_{h}"].notna()
    df_valid = df[has_fwd].copy()

    trades = df_valid[df_valid["in_setup"] == 1].copy()
    n_trades = int(len(trades))

    if n_trades == 0:
        return {
            "trade_count": 0,
            "win_rate": np.nan,
            "mean_fwd_ret_ann": np.nan,
            "median_fwd_ret": np.nan,
            "path_ic": np.nan,
            "tb_hit_rate": np.nan,
            "avg_days_to_target": np.nan,
            "sharpe": np.nan,
            "max_drawdown": np.nan,
            "regime_cell_top": "(none)",
            "regime_cell_counts": {},
            "per_ticker": {},
            "per_year_ic": {},
        }

    # 1. Trade count (already n_trades)
    # 2. Win rate
    win_rate = float((trades[f"fwd_ret_{h}"] > 0).mean())
    # 3. Mean forward return, annualized (252 trading days)
    mean_ret = float(trades[f"fwd_ret_{h}"].mean())
    mean_ret_ann = mean_ret * (252.0 / h)
    # 4. Median
    median_ret = float(trades[f"fwd_ret_{h}"].median())
    # 5. Path-IC: Spearman across all panel rows in window
    panel = df_valid[["in_setup", f"fwd_ret_{h}"]].dropna()
    if panel["in_setup"].nunique() < 2 or len(panel) < 5:
        path_ic = np.nan
    else:
        rho, _ = spearmanr(panel["in_setup"].values, panel[f"fwd_ret_{h}"].values)
        path_ic = float(rho) if rho is not None and not np.isnan(rho) else np.nan
    # 6. Triple-barrier hit rate (target before stop within h bars)
    tb_hit_rate = float(trades[f"hit_target_{h}"].mean()) if f"hit_target_{h}" in trades.columns else np.nan
    # 7. Avg days to target
    d2t = trades[f"days_to_target_{h}"].dropna()
    avg_d2t = float(d2t.mean()) if len(d2t) > 0 else np.nan
    # 8. Sharpe of equal-weighted strategy (per-trade return / std * sqrt(252/h))
    rets = trades[f"fwd_ret_{h}"].values
    if len(rets) >= 2 and np.nanstd(rets, ddof=1) > 0:
        sharpe = float(np.nanmean(rets) / np.nanstd(rets, ddof=1) * np.sqrt(252.0 / h))
    else:
        sharpe = np.nan
    # 9. Max drawdown of cumulative equal-weight P&L
    trades_sorted = trades.sort_values("date")
    # Group simultaneous entries by date and average their returns
    daily = trades_sorted.groupby("date")[f"fwd_ret_{h}"].mean()
    cum = (1.0 + daily).cumprod()
    if len(cum) > 0:
        peak = cum.cummax()
        dd = (cum / peak) - 1.0
        max_dd = float(dd.min())
    else:
        max_dd = np.nan
    # 10. Regime cell distribution
    if {"regime_vol_level", "regime_trajectory", "regime_trend"}.issubset(trades.columns):
        rc = trades.groupby(["regime_vol_level", "regime_trajectory", "regime_trend"]).size()
        rc = rc.sort_values(ascending=False)
        regime_cell_counts = {f"{a}|{b}|{c}": int(v) for (a, b, c), v in rc.items()}
        top_cell = next(iter(regime_cell_counts.keys()), "(none)") if regime_cell_counts else "(none)"
    else:
        regime_cell_counts = {}
        top_cell = "(none)"
    # Per-ticker breakdown
    pt = trades.groupby("ticker").agg(
        trades=("in_setup", "size"),
        win_rate=(f"fwd_ret_{h}", lambda s: float((s > 0).mean())),
        mean_ret=(f"fwd_ret_{h}", "mean"),
    )
    per_ticker = pt.to_dict("index")
    # Per-ticker IC (Spearman across all panel rows per ticker)
    per_ticker_ic = {}
    for tkr, g in df_valid.groupby("ticker"):
        gg = g[["in_setup", f"fwd_ret_{h}"]].dropna()
        if gg["in_setup"].nunique() < 2 or len(gg) < 10:
            continue
        r, _ = spearmanr(gg["in_setup"].values, gg[f"fwd_ret_{h}"].values)
        if r is not None and not np.isnan(r):
            per_ticker_ic[tkr] = float(r)
    # Per-year IC
    df_valid["_year"] = df_valid["date"].dt.year
    per_year_ic = {}
    for yr, g in df_valid.groupby("_year"):
        gg = g[["in_setup", f"fwd_ret_{h}"]].dropna()
        if gg["in_setup"].nunique() < 2 or len(gg) < 5:
            per_year_ic[int(yr)] = np.nan
            continue
        r, _ = spearmanr(gg["in_setup"].values, gg[f"fwd_ret_{h}"].values)
        per_year_ic[int(yr)] = float(r) if (r is not None and not np.isnan(r)) else np.nan

    return {
        "trade_count": n_trades,
        "win_rate": win_rate,
        "mean_fwd_ret_ann": mean_ret_ann,
        "median_fwd_ret": median_ret,
        "path_ic": path_ic,
        "tb_hit_rate": tb_hit_rate,
        "avg_days_to_target": avg_d2t,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "regime_cell_top": top_cell,
        "regime_cell_counts": regime_cell_counts,
        "per_ticker": per_ticker,
        "per_ticker_ic": per_ticker_ic,
        "per_year_ic": per_year_ic,
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def cohort_label(ticker: str) -> str:
    """Return the cohort label for a ticker: 'orats27' or 'equity79'."""
    return "orats27" if ticker in ORATS_27_TICKERS else "equity79"


def run_pilot_1(
    matrix_path: str = DEFAULT_MATRIX,
    panel_dir: str = DEFAULT_PANEL_DIR,
    panel_dir_extra: str | None = None,
    horizons: list[int] = [5, 10, 20],
    variants: list[str] = ["A", "B", "C", "D"],
    n_maturity_bars: list[int] = [3, 5, 8],
    out_dir: str = DEFAULT_OUT,
    cohort_partition: bool = True,
) -> dict:
    """Compute the variant grid and write results to out_dir/results.parquet.

    With `n_maturity_bars=[5]` only, variant B is reported at N=5 alone, giving
    a 4 variant x 3 horizon = 12-cell grid (the rerun configuration).

    `cohort_partition=True` additionally splits the winning-cell metrics by
    cohort (ORATS-27 vs equity-only-79) and persists the partition as
    `cohort_breakdown.csv` in `out_dir`.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "per_variant").mkdir(parents=True, exist_ok=True)

    df = build_working_frame(matrix_path=matrix_path, panel_dir=panel_dir,
                             panel_dir_extra=panel_dir_extra)
    df["cohort"] = df["ticker"].map(cohort_label)
    df = attach_forward_returns(df, horizons=horizons)

    # Hard gate first — applied uniformly. The trigger variants additionally
    # restrict entries among hard-gate-true rows.
    hg = hard_gate(df)
    df["_hg"] = hg

    # Pre-compute triple-barrier per horizon (heavy but only needed once).
    tb_by_h = {}
    for h in horizons:
        tb_by_h[h] = triple_barrier_hit(df, h=h, pt_mult=1.0, sl_mult=1.0)

    # Build the full result grid
    rows = []
    detail_paths: dict[tuple, str] = {}

    # Determine variant configurations: A, C, D run with their natural triggers
    # only at a single N. Variant B is reported at all three N values.
    configs: list[tuple] = []
    for v in variants:
        if v == "B":
            for n in n_maturity_bars:
                configs.append((v, n))
        else:
            configs.append((v, 5))  # default N=5 for D's internal B step

    for variant, n in configs:
        for h in horizons:
            trig = trigger_mask(df, variant=variant, n_bars=n)
            in_setup = (hg & trig)
            metrics = compute_cell_metrics(df, in_setup, h=h, triple_barrier_df=tb_by_h[h])
            row = {
                "variant": variant,
                "n_maturity": n,
                "horizon": h,
                **{k: v for k, v in metrics.items() if k not in
                   ("regime_cell_counts", "per_ticker", "per_ticker_ic", "per_year_ic")},
            }
            # Stringify regime cell counts compactly
            top3 = list(metrics["regime_cell_counts"].items())[:3]
            row["regime_top3"] = "; ".join(f"{k}={v}" for k, v in top3)
            row["per_year_ic_2024"] = metrics["per_year_ic"].get(2024, np.nan)
            row["per_year_ic_2025"] = metrics["per_year_ic"].get(2025, np.nan)
            row["per_year_ic_2026"] = metrics["per_year_ic"].get(2026, np.nan)
            # Per-ticker IC sigma flag
            if metrics["per_ticker_ic"]:
                pti = pd.Series(metrics["per_ticker_ic"])
                pmean = float(pti.mean())
                pstd = float(pti.std(ddof=0)) if len(pti) > 1 else 0.0
                row["per_ticker_ic_mean"] = pmean
                row["per_ticker_ic_std"] = pstd
                if pstd > 0:
                    flagged = pti[(pti - pmean).abs() > 3 * pstd]
                    row["ticker_ic_outliers"] = ", ".join(f"{t}({v:+.3f})" for t, v in flagged.items())
                else:
                    row["ticker_ic_outliers"] = ""
            else:
                row["per_ticker_ic_mean"] = np.nan
                row["per_ticker_ic_std"] = np.nan
                row["ticker_ic_outliers"] = ""
            rows.append(row)
            # Persist per-trade detail
            in_win = (df["date"] >= IC_START) & (df["date"] <= IC_END)
            detail = df[in_win & in_setup][["ticker", "date", "close", "regime_vol_level",
                                            "regime_trajectory", "regime_trend",
                                            f"fwd_ret_{h}"]].copy()
            detail["variant"] = variant
            detail["n_maturity"] = n
            detail["horizon"] = h
            tag = f"{variant}_N{n}_h{h}" if variant == "B" else f"{variant}_h{h}"
            dpath = out_path / "per_variant" / f"{tag}.parquet"
            detail.to_parquet(dpath, index=False)
            detail_paths[(variant, n, h)] = str(dpath)

    results = pd.DataFrame(rows)
    results.to_parquet(out_path / "results.parquet", index=False)
    results.to_csv(out_path / "results.csv", index=False)

    # Persist enriched grids of per-ticker and per-year IC for the winner
    # Winner by Sharpe (handle NaN by treating as -inf); require minimum 10
    # trades to avoid degenerate Sharpe values from 2-3-trade cells.
    valid = results.dropna(subset=["sharpe"])
    valid_floor = valid[valid["trade_count"] >= 10]
    if len(valid_floor) > 0:
        winner_idx = valid_floor["sharpe"].idxmax()
    elif len(valid) > 0:
        winner_idx = valid["sharpe"].idxmax()
    else:
        winner_idx = None
    winner = results.loc[winner_idx].to_dict() if winner_idx is not None else {}

    # Cohort partition for the winning cell.
    cohort_rows: list[dict] = []
    if cohort_partition and winner:
        w_variant = winner.get("variant")
        w_n = int(winner.get("n_maturity")) if winner.get("n_maturity") is not None else 5
        w_h = int(winner.get("horizon"))
        trig = trigger_mask(df, variant=w_variant, n_bars=w_n)
        in_setup = (hg & trig)
        in_win = (df["date"] >= IC_START) & (df["date"] <= IC_END)
        scope = df[in_win].copy()
        scope["in_setup"] = in_setup[in_win].astype(int).values
        scope = scope.merge(tb_by_h[w_h], on=["ticker", "date"], how="left")
        has_fwd = scope[f"fwd_ret_{w_h}"].notna()
        scope_v = scope[has_fwd].copy()
        for cohort_name, cohort_mask in [
            ("orats27", scope_v["cohort"] == "orats27"),
            ("equity79", scope_v["cohort"] == "equity79"),
            ("combined", pd.Series(True, index=scope_v.index)),
        ]:
            sub = scope_v[cohort_mask]
            trades = sub[sub["in_setup"] == 1]
            n_tr = int(len(trades))
            rets = trades[f"fwd_ret_{w_h}"].values
            if n_tr == 0:
                cohort_rows.append({
                    "cohort": cohort_name, "trade_count": 0,
                    "win_rate": np.nan, "path_ic": np.nan,
                    "sharpe": np.nan, "mean_fwd_ret_ann": np.nan,
                    "max_drawdown": np.nan,
                })
                continue
            wr = float((rets > 0).mean())
            mean_ann = float(np.nanmean(rets)) * (252.0 / w_h)
            if len(rets) >= 2 and np.nanstd(rets, ddof=1) > 0:
                shp = float(np.nanmean(rets) / np.nanstd(rets, ddof=1) * np.sqrt(252.0 / w_h))
            else:
                shp = np.nan
            panel_ic = sub[["in_setup", f"fwd_ret_{w_h}"]].dropna()
            if panel_ic["in_setup"].nunique() < 2 or len(panel_ic) < 5:
                pic = np.nan
            else:
                r, _ = spearmanr(panel_ic["in_setup"].values, panel_ic[f"fwd_ret_{w_h}"].values)
                pic = float(r) if r is not None and not np.isnan(r) else np.nan
            # Max drawdown on daily-aggregated cumulative equity
            ts = trades.sort_values("date").groupby("date")[f"fwd_ret_{w_h}"].mean()
            cum = (1.0 + ts).cumprod()
            if len(cum) > 0:
                peak = cum.cummax()
                dd = float(((cum / peak) - 1.0).min())
            else:
                dd = np.nan
            cohort_rows.append({
                "cohort": cohort_name, "trade_count": n_tr,
                "win_rate": wr, "path_ic": pic, "sharpe": shp,
                "mean_fwd_ret_ann": mean_ann, "max_drawdown": dd,
            })
        cohort_df = pd.DataFrame(cohort_rows)
        cohort_df.to_csv(out_path / "cohort_breakdown.csv", index=False)
        cohort_df.to_parquet(out_path / "cohort_breakdown.parquet", index=False)
    else:
        cohort_df = pd.DataFrame()

    return {
        "results_df": results,
        "winner": winner,
        "detail_paths": detail_paths,
        "out_dir": str(out_path),
        "cohort_breakdown": cohort_df,
    }
