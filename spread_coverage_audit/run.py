"""Spread Strike Coverage Audit (2026-05-12).

Investigates the 201/382 missing-strike trades in Backtest 3 of the locked
spec. Computes selection bias, characterizes the missing subset, and tests
relaxed strike-selection rules to recover coverage without diluting Sharpe.

Inputs:
  - entry_signals.parquet (382 rows)
  - backtest3_spread.parquet (181 rows)
  - backtest1_directional.parquet (382 rows w/ label)
  - ORATS dispatcher.get_chain(ticker, date)

Outputs:
  - missing_trades.parquet                    (201 rows, characterized)
  - relaxed_backtests.parquet                 (v1..v4 trade-level)
  - run.log
  - SPREAD_STRIKE_COVERAGE_AUDIT_2026_05_12.md (synthesis md is written separately)

Sharpe formula (canonical):
  (rop.mean() / rop.std(ddof=0)) * sqrt(252 / mean_hold_days)
"""
from __future__ import annotations

import json
import logging
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/user/workspace/orats_adapter")
from dispatcher import get_chain  # noqa: E402

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
LSBT = Path("/home/user/workspace/optionsr_research/locked_spec_backtest_2026_05_12")
OUT = Path("/home/user/workspace/optionsr_research/spread_coverage_audit")
OUT.mkdir(parents=True, exist_ok=True)
LOG_PATH = OUT / "run.log"

DTE_MIN_SPREAD = 20

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, mode="w"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("spread_coverage_audit")


# ---------------------------------------------------------------------------
# 1. Load inputs
# ---------------------------------------------------------------------------
def load_inputs():
    entries = pd.read_parquet(LSBT / "entry_signals.parquet")
    bt3 = pd.read_parquet(LSBT / "backtest3_spread.parquet")
    bt1 = pd.read_parquet(LSBT / "backtest1_directional.parquet")

    entries["date"] = pd.to_datetime(entries["date"])
    entries = entries.rename(columns={"date": "entry_date"})
    bt3["entry_date"] = pd.to_datetime(bt3["entry_date"])
    bt1["entry_date"] = pd.to_datetime(bt1["entry_date"])

    log.info("entries=%d  bt3=%d  bt1=%d", len(entries), len(bt3), len(bt1))
    return entries, bt3, bt1


# ---------------------------------------------------------------------------
# 2. Identify the 201 missing
# ---------------------------------------------------------------------------
def identify_missing(entries: pd.DataFrame, bt3: pd.DataFrame) -> pd.DataFrame:
    done_keys = set(zip(bt3["ticker"], bt3["entry_date"]))
    missing_mask = ~entries.apply(
        lambda r: (r["ticker"], r["entry_date"]) in done_keys, axis=1
    )
    missing = entries.loc[missing_mask].copy().reset_index(drop=True)
    log.info("missing trades: %d (expected 201)", len(missing))
    return missing


# ---------------------------------------------------------------------------
# 3. Characterize missing trades (per-trade chain probe)
# ---------------------------------------------------------------------------
def _chain_features_for_signal(ticker: str, entry_date: pd.Timestamp,
                                entry_close: float, atr: float) -> dict:
    """Probe ORATS chain at signal date; return diagnostic features.

    Returns NaNs / flags if chain is missing or sparse.
    """
    out = {
        "chain_rows": 0,
        "chain_present": False,
        "n_dte_ge_20": 0,
        "n_expirations_dte_ge_20": 0,
        "strike_grid_min_spacing": np.nan,   # finest non-zero adjacent-strike gap among DTE>=20 expirations
        "strike_grid_median_spacing": np.nan,
        "n_strikes_in_long_window_any": 0,   # strikes in [long_min, long_min*1.05) across DTE>=20 best expir
        "n_strikes_short_above_long": 0,
        "iv_atm_avg": np.nan,                # avg of callMidIv/putMidIv on near-ATM strike, nearest DTE>=20
        "shortest_dte": np.nan,
    }
    chain = get_chain(ticker, pd.Timestamp(entry_date))
    if chain is None or len(chain) == 0:
        return out
    out["chain_rows"] = int(len(chain))
    out["chain_present"] = True
    c = chain.dropna(subset=["dte", "strike"]).copy()
    c = c[c["dte"] >= DTE_MIN_SPREAD]
    if c.empty:
        return out
    out["n_dte_ge_20"] = int(len(c))
    out["n_expirations_dte_ge_20"] = int(c["expirDate"].nunique())
    out["shortest_dte"] = float(c["dte"].min())

    # Compute strike spacing on the nearest-DTE expiration with DTE >= 20
    nearest_exp = c.sort_values("dte").iloc[0]["expirDate"]
    grp = c[c["expirDate"] == nearest_exp].sort_values("strike")
    strikes = grp["strike"].unique()
    if len(strikes) > 1:
        gaps = np.diff(np.sort(strikes))
        gaps = gaps[gaps > 0]
        if len(gaps) > 0:
            out["strike_grid_min_spacing"] = float(np.min(gaps))
            out["strike_grid_median_spacing"] = float(np.median(gaps))

    # How many strikes lie in [long_min, short_max] window? above long_min?
    long_min = entry_close + 2.0 * atr
    short_max = entry_close + 3.0 * atr
    # Across all DTE>=20 expirations, pick the one with the most strikes inside the window
    best_in = 0
    best_above = 0
    for expir, g in c.groupby("expirDate"):
        sset = g["strike"].unique()
        in_win = ((sset >= long_min) & (sset <= short_max)).sum()
        if in_win > best_in:
            best_in = int(in_win)
        # strikes strictly > long_min (any short candidate) where long candidate exists
        long_cands = sset[sset >= long_min]
        if len(long_cands) > 0:
            l0 = long_cands.min()
            sh_cands = sset[(sset > l0) & (sset <= short_max)]
            if len(sh_cands) > best_above:
                best_above = int(len(sh_cands))
    out["n_strikes_in_long_window_any"] = best_in
    out["n_strikes_short_above_long"] = best_above

    # ATM IV proxy (callMidIv on strike nearest entry_close, nearest expir DTE>=20)
    atm_grp = grp.iloc[(grp["strike"] - entry_close).abs().argsort()[:1]]
    if not atm_grp.empty:
        row = atm_grp.iloc[0]
        ivs = []
        for col in ["callMidIv", "putMidIv", "callBidIv", "callAskIv"]:
            v = row.get(col, np.nan)
            if pd.notna(v) and v > 0:
                ivs.append(float(v))
        if ivs:
            out["iv_atm_avg"] = float(np.mean(ivs))
    return out


def characterize_missing(missing: pd.DataFrame) -> pd.DataFrame:
    log.info("Probing chains for %d missing signals...", len(missing))
    feats = []
    for i, r in missing.iterrows():
        f = _chain_features_for_signal(r["ticker"], r["entry_date"],
                                       float(r["entry_close"]), float(r["atr_entry"]))
        f["atr_pct_of_close"] = float(r["atr_entry"]) / float(r["entry_close"])
        f["long_min"] = float(r["entry_close"]) + 2.0 * float(r["atr_entry"])
        f["short_max"] = float(r["entry_close"]) + 3.0 * float(r["atr_entry"])
        f["window_width_dollars"] = f["short_max"] - f["long_min"]  # = 1 ATR
        feats.append(f)
        if (i + 1) % 50 == 0:
            log.info("  ... %d/%d", i + 1, len(missing))
    fdf = pd.DataFrame(feats)
    return pd.concat([missing.reset_index(drop=True), fdf], axis=1)


# ---------------------------------------------------------------------------
# 4. Selection bias from BT1 directional labels
# ---------------------------------------------------------------------------
def selection_bias(entries: pd.DataFrame, bt3: pd.DataFrame, bt1: pd.DataFrame) -> dict:
    done_keys = set(zip(bt3["ticker"], bt3["entry_date"]))
    bt1 = bt1.copy()
    bt1["in_181"] = bt1.apply(lambda r: (r["ticker"], r["entry_date"]) in done_keys, axis=1)
    # label uses NaN for vertical; restrict to labeled subset for hit rate
    labeled = bt1.dropna(subset=["label"]).copy()
    bias = {}
    for grp_name, mask in [("strike_available_181", labeled["in_181"]),
                           ("missing_201",          ~labeled["in_181"])]:
        sub = labeled[mask]
        bias[grp_name] = {
            "n_total": int((bt1["in_181"] if grp_name.startswith("strike") else ~bt1["in_181"]).sum()),
            "n_labeled": int(len(sub)),
            "n_target": int((sub["label"] == 1).sum()),
            "n_stop": int((sub["label"] == 0).sum()),
            "win_rate": float(sub["label"].mean()) if len(sub) > 0 else np.nan,
            "mean_hold_target": float(sub.loc[sub["label"] == 1, "hold_days"].mean()) if (sub["label"] == 1).any() else np.nan,
            "mean_hold_stop": float(sub.loc[sub["label"] == 0, "hold_days"].mean()) if (sub["label"] == 0).any() else np.nan,
        }
    log.info("Selection bias: strike_available_181 win_rate=%.4f  missing_201 win_rate=%.4f",
             bias["strike_available_181"]["win_rate"], bias["missing_201"]["win_rate"])
    return bias


# ---------------------------------------------------------------------------
# 5. Relaxed spread selection rules
# ---------------------------------------------------------------------------
def _row_mid(row, side="call") -> float:
    if side == "call":
        b, a = row.get("callBidPrice"), row.get("callAskPrice")
    else:
        b, a = row.get("putBidPrice"), row.get("putAskPrice")
    if pd.isna(b) or pd.isna(a):
        return np.nan
    mid = 0.5 * (float(b) + float(a))
    return mid if mid > 0 and np.isfinite(mid) else np.nan


def _intrinsic(spot: float, strike: float) -> float:
    return max(0.0, spot - strike)


def _select_strict_v1(chain, entry_close, atr):
    """v1 (current): long >= spot+2ATR (smallest such), short <= spot+3ATR (largest such > long).

    Matches original BT3 selector control flow: if a pair exists but spread_cost <= 0
    or mids are unavailable, continue to the next expiration rather than abort.
    """
    long_min = entry_close + 2.0 * atr
    short_max = entry_close + 3.0 * atr
    c = chain.dropna(subset=["dte", "strike"]).copy()
    c = c[c["dte"] >= DTE_MIN_SPREAD]
    if c.empty:
        return None
    for expir, grp in c.sort_values("dte").groupby("expirDate", sort=False):
        strikes = np.sort(grp["strike"].unique())
        lc = strikes[strikes >= long_min]
        if len(lc) == 0:
            continue
        ls = float(lc[0])
        sc = strikes[(strikes <= short_max) & (strikes > ls)]
        if len(sc) == 0:
            continue
        ss = float(sc[-1])
        pair = _build_pair(grp, ls, ss, expir)
        if pair is not None:
            return pair
    return None


def _select_v2(chain, entry_close, atr):
    """v2: long >= spot + 1.75 ATR; short = next available strike where short-long >= 1.0 ATR.

    SANITY GUARD: reject when long_strike > spot + 5 ATR (chain misalignment).
    """
    long_min = entry_close + 1.75 * atr
    width_min = 1.0 * atr
    upper_long_cap = entry_close + 5.0 * atr
    c = chain.dropna(subset=["dte", "strike"]).copy()
    c = c[c["dte"] >= DTE_MIN_SPREAD]
    if c.empty:
        return None
    for expir, grp in c.sort_values("dte").groupby("expirDate", sort=False):
        strikes = np.sort(grp["strike"].unique())
        lc = strikes[(strikes >= long_min) & (strikes <= upper_long_cap)]
        if len(lc) == 0:
            continue
        ls = float(lc[0])
        sc = strikes[(strikes >= ls + width_min)]
        if len(sc) == 0:
            continue
        ss = float(sc[0])  # smallest short that satisfies width
        pair = _build_pair(grp, ls, ss, expir)
        if pair is not None:
            return pair
    return None


def _select_v3(chain, entry_close, atr):
    """v3: long = closest strike to spot+2ATR; short = closest strike to spot+3ATR (no inequality).

    SANITY GUARD: reject pair if |long_strike - (spot+2ATR)| > 1.5 ATR.
    This catches working-frame vs ORATS chain split-adjustment mismatches
    (e.g., LRCX 10:1 split Oct 2024, NFLX panel anomaly) where the panel
    price is back-adjusted but ORATS strikes are not.
    """
    long_tgt = entry_close + 2.0 * atr
    short_tgt = entry_close + 3.0 * atr
    c = chain.dropna(subset=["dte", "strike"]).copy()
    c = c[c["dte"] >= DTE_MIN_SPREAD]
    if c.empty:
        return None
    for expir, grp in c.sort_values("dte").groupby("expirDate", sort=False):
        strikes = np.sort(grp["strike"].unique())
        if len(strikes) < 2:
            continue
        ls = float(strikes[np.argmin(np.abs(strikes - long_tgt))])
        if abs(ls - long_tgt) > 1.5 * atr:
            continue  # chain not aligned with spot — skip this expir
        # short must be > long; among strikes > ls, pick closest to short_tgt
        sc = strikes[strikes > ls]
        if len(sc) == 0:
            continue
        ss = float(sc[np.argmin(np.abs(sc - short_tgt))])
        pair = _build_pair(grp, ls, ss, expir)
        if pair is not None:
            return pair
    return None


def _select_v4(chain, entry_close, atr):
    """v4: long = closest strike to spot+2ATR; short = strike 1-2 ticks above long.

    'tick' = native strike-grid spacing (the smallest non-zero gap on that expir).
    Pick short = next strike above long (1 tick). If no strike above long, skip.

    SANITY GUARD: same |long_strike - (spot+2ATR)| <= 1.5 ATR as v3.
    """
    long_tgt = entry_close + 2.0 * atr
    c = chain.dropna(subset=["dte", "strike"]).copy()
    c = c[c["dte"] >= DTE_MIN_SPREAD]
    if c.empty:
        return None
    for expir, grp in c.sort_values("dte").groupby("expirDate", sort=False):
        strikes = np.sort(grp["strike"].unique())
        if len(strikes) < 2:
            continue
        ls = float(strikes[np.argmin(np.abs(strikes - long_tgt))])
        if abs(ls - long_tgt) > 1.5 * atr:
            continue  # chain not aligned with spot
        sc = strikes[strikes > ls]
        if len(sc) == 0:
            continue
        # 1 tick above long
        ss = float(sc[0])
        pair = _build_pair(grp, ls, ss, expir)
        if pair is not None:
            return pair
    return None


def _build_pair(grp, ls, ss, expir):
    long_row = grp[grp["strike"] == ls].iloc[0]
    short_row = grp[grp["strike"] == ss].iloc[0]
    long_mid = _row_mid(long_row, "call")
    short_mid = _row_mid(short_row, "call")
    if not (np.isfinite(long_mid) and np.isfinite(short_mid)):
        return None
    cost = long_mid - short_mid
    if cost <= 0:
        return None
    return {
        "long_strike": ls,
        "short_strike": ss,
        "expir": pd.Timestamp(expir),
        "dte_at_entry": float(grp["dte"].iloc[0]),
        "long_mid": long_mid,
        "short_mid": short_mid,
        "spread_cost": cost,
    }


def _exit_value(chain_x, ls, ss, expir, exit_close) -> float:
    if chain_x is not None and len(chain_x) > 0:
        expir_n = pd.Timestamp(expir).normalize()
        sub_l = chain_x[(chain_x["strike"] == ls) &
                        (pd.to_datetime(chain_x["expirDate"]).dt.normalize() == expir_n)]
        sub_s = chain_x[(chain_x["strike"] == ss) &
                        (pd.to_datetime(chain_x["expirDate"]).dt.normalize() == expir_n)]
        if not sub_l.empty and not sub_s.empty:
            lm = _row_mid(sub_l.iloc[0], "call")
            sm = _row_mid(sub_s.iloc[0], "call")
            if np.isfinite(lm) and np.isfinite(sm):
                return lm - sm
    li = _intrinsic(exit_close, ls)
    si = _intrinsic(exit_close, ss)
    return max(0.0, li - si)


def run_relaxed_backtest(version_name: str, selector, entries: pd.DataFrame,
                         bt1: pd.DataFrame) -> pd.DataFrame:
    """Run a spread backtest using `selector` on all 382 entries.

    Reuses BT1's exit_date / exit_close / hold_days / exit_reason for path.
    """
    log.info("Running relaxed backtest: %s", version_name)
    # Map (ticker, entry_date) -> bt1 row for path info
    bt1_idx = bt1.set_index(["ticker", "entry_date"])
    rows = []
    skipped_no_chain = 0
    skipped_no_pair = 0
    for i, r in entries.iterrows():
        key = (r["ticker"], r["entry_date"])
        if key not in bt1_idx.index:
            continue
        path = bt1_idx.loc[key]
        chain_e = get_chain(r["ticker"], pd.Timestamp(r["entry_date"]))
        if chain_e is None or len(chain_e) == 0:
            skipped_no_chain += 1
            continue
        sel = selector(chain_e, float(r["entry_close"]), float(r["atr_entry"]))
        if sel is None:
            skipped_no_pair += 1
            continue
        chain_x = get_chain(r["ticker"], pd.Timestamp(path["exit_date"]))
        exit_val = _exit_value(chain_x, sel["long_strike"], sel["short_strike"],
                               sel["expir"], float(path["exit_close"]))
        pnl = exit_val - sel["spread_cost"]
        rop = pnl / sel["spread_cost"]
        rows.append({
            "version": version_name,
            "ticker": r["ticker"],
            "entry_date": r["entry_date"],
            "exit_date": path["exit_date"],
            "entry_close": r["entry_close"],
            "exit_close": path["exit_close"],
            "atr_entry": r["atr_entry"],
            "hold_days": int(path["hold_days"]),
            "exit_reason": path["exit_reason"],
            "long_strike": sel["long_strike"],
            "short_strike": sel["short_strike"],
            "expir": sel["expir"],
            "dte_at_entry": sel["dte_at_entry"],
            "entry_long_mid": sel["long_mid"],
            "entry_short_mid": sel["short_mid"],
            "entry_spread_cost": sel["spread_cost"],
            "exit_spread_mid": exit_val,
            "pnl": pnl,
            "return_on_premium": rop,
        })
        if (i + 1) % 100 == 0:
            log.info("  %s ... %d/%d", version_name, i + 1, len(entries))
    log.info("[%s] N=%d, skipped_no_chain=%d, skipped_no_pair=%d",
             version_name, len(rows), skipped_no_chain, skipped_no_pair)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, version: str, n_entries: int = 382) -> dict:
    rop = df["return_on_premium"].dropna()
    n = len(rop)
    win_rate = float((rop > 0).mean()) if n > 0 else np.nan
    mean_rop = float(rop.mean()) if n > 0 else np.nan
    std_rop = float(rop.std(ddof=0)) if n > 0 else np.nan
    mean_hold = float(df["hold_days"].mean()) if n > 0 else np.nan
    sharpe = (mean_rop / std_rop) * math.sqrt(252.0 / max(mean_hold, 1.0)) if (std_rop and std_rop > 0) else np.nan
    coverage = n / n_entries
    return {
        "version": version,
        "n_trades": n,
        "coverage_fraction": coverage,
        "win_rate": win_rate,
        "mean_rop": mean_rop,
        "std_rop": std_rop,
        "mean_hold_days": mean_hold,
        "sharpe": sharpe,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    log.info("=" * 70)
    log.info("Spread Strike Coverage Audit START")
    log.info("=" * 70)

    entries, bt3, bt1 = load_inputs()

    # Task 1
    missing = identify_missing(entries, bt3)

    # Task 2 — characterize
    miss_char = characterize_missing(missing)
    miss_char.to_parquet(OUT / "missing_trades.parquet", index=False)
    log.info("Saved missing_trades.parquet (%d rows)", len(miss_char))

    # Task 2 aggregate stats
    char_summary = {
        "n_missing": int(len(miss_char)),
        "by_ticker": miss_char["ticker"].value_counts().to_dict(),
        "by_year": miss_char["entry_date"].dt.year.value_counts().sort_index().to_dict(),
        "by_month": miss_char["entry_date"].dt.to_period("M").astype(str).value_counts().sort_index().to_dict(),
        "atr_dollar_mean": float(miss_char["atr_entry"].mean()),
        "atr_dollar_median": float(miss_char["atr_entry"].median()),
        "atr_pct_close_mean": float(miss_char["atr_pct_of_close"].mean()),
        "atr_pct_close_median": float(miss_char["atr_pct_of_close"].median()),
        "entry_close_mean": float(miss_char["entry_close"].mean()),
        "entry_close_median": float(miss_char["entry_close"].median()),
        "window_width_dollars_mean": float(miss_char["window_width_dollars"].mean()),
        "window_width_dollars_median": float(miss_char["window_width_dollars"].median()),
        "strike_grid_min_spacing_mean": float(miss_char["strike_grid_min_spacing"].mean(skipna=True)),
        "strike_grid_min_spacing_median": float(miss_char["strike_grid_min_spacing"].median(skipna=True)),
        "strike_grid_median_spacing_mean": float(miss_char["strike_grid_median_spacing"].mean(skipna=True)),
        "iv_atm_avg_mean": float(miss_char["iv_atm_avg"].mean(skipna=True)),
        "n_chain_absent": int((~miss_char["chain_present"]).sum()),
        "n_chain_no_dte_ge_20": int(((miss_char["chain_present"]) & (miss_char["n_dte_ge_20"] == 0)).sum()),
        "n_window_too_narrow": int((miss_char["window_width_dollars"] < miss_char["strike_grid_min_spacing"]).sum()),
    }

    # For the 181 strike-available subset, compute same characterizations for comparison
    bt3_keys = set(zip(bt3["ticker"], pd.to_datetime(bt3["entry_date"])))
    avail = entries[entries.apply(lambda r: (r["ticker"], r["entry_date"]) in bt3_keys, axis=1)].copy()
    avail["atr_pct_of_close"] = avail["atr_entry"] / avail["entry_close"]
    avail["window_width_dollars"] = avail["atr_entry"]
    avail_summary = {
        "n_available": int(len(avail)),
        "by_ticker": avail["ticker"].value_counts().to_dict(),
        "atr_dollar_mean": float(avail["atr_entry"].mean()),
        "atr_dollar_median": float(avail["atr_entry"].median()),
        "atr_pct_close_mean": float(avail["atr_pct_of_close"].mean()),
        "atr_pct_close_median": float(avail["atr_pct_of_close"].median()),
        "entry_close_mean": float(avail["entry_close"].mean()),
        "entry_close_median": float(avail["entry_close"].median()),
        "window_width_dollars_mean": float(avail["window_width_dollars"].mean()),
        "window_width_dollars_median": float(avail["window_width_dollars"].median()),
    }

    # Task 3 — selection bias
    bias = selection_bias(entries, bt3, bt1)

    # Task 4 — relaxed backtests
    selectors = [
        ("v1_strict",             _select_strict_v1),
        ("v2_175_widthATR",       _select_v2),
        ("v3_closest_to_2_3ATR",  _select_v3),
        ("v4_closest_2ATR_1tick", _select_v4),
    ]
    all_trades = []
    summaries = []
    for name, sel in selectors:
        df = run_relaxed_backtest(name, sel, entries, bt1)
        if not df.empty:
            df["version"] = name
            all_trades.append(df)
        summaries.append(summarize(df, name, n_entries=len(entries)))
    combined = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    combined.to_parquet(OUT / "relaxed_backtests.parquet", index=False)
    log.info("Saved relaxed_backtests.parquet rows=%d", len(combined))

    # Per-version summary table
    sum_df = pd.DataFrame(summaries)
    sum_df.to_csv(OUT / "relaxed_summary.csv", index=False)
    log.info("Relaxed summary:\n%s", sum_df.to_string(index=False))

    # Bundle the JSON
    big = {
        "missing_chars": char_summary,
        "available_chars": avail_summary,
        "selection_bias": bias,
        "relaxed_summary": summaries,
    }
    with open(OUT / "audit_summary.json", "w") as f:
        json.dump(big, f, indent=2, default=str)
    log.info("Saved audit_summary.json")

    log.info("=" * 70)
    log.info("Audit END")
    log.info("=" * 70)
    return big


if __name__ == "__main__":
    main()
