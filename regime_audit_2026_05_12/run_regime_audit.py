"""Task 2 — Regime filter ablation backtest.

Pilot 4 SHIP combo LOCKED: spr_L15_S25_dte20_exit_atr3_touch
  long_atr = 1.5, short_atr = 2.5, dte_target = 20, exit_policy = atr3_touch

Approach (importlib lifts, no copy-paste):
  1) Build entries with NO regime gate (superset of all family A/B/C cells)
  2) Annotate every (ticker, date) with regime sub-axes + raf__k2_regime +
     b3__sp_ema8_gt_sma200 + b3__sp_ema21_gt_sma50 from the feature matrix
  3) Path-simulate atr3_touch for the union entry set
  4) Price spread (lam_long=1.5, lam_short=2.5, dte_target=20) for the union
  5) For each cell, mask priced trades by cell-specific regime predicate, emit
     trades parquet + summary JSON
  6) Sanity check: ctrl_locked_regime reproduces SHIP exactly (N=972, Sharpe
     1.4641, Sx_def 1.9324)
  7) Write leaderboard.csv sorted by Sx_def_558
"""
from __future__ import annotations

import importlib.util
import json
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
ROOT = Path("/home/user/workspace/optionsr_research/regime_audit_2026_05_12")
TRADES_DIR = ROOT / "trades_per_cell"
SUMMARY_DIR = ROOT / "summary_per_cell"
LOG_PATH = ROOT / "run_regime_audit.log"
for d in (TRADES_DIR, SUMMARY_DIR):
    d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.FileHandler(LOG_PATH, mode="w"), logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("regime_audit")

BASELINE_N = 558
DATE_START = pd.Timestamp("2024-01-04")
DATE_END = pd.Timestamp("2026-05-07")

DOT_COUNT_MIN = 5
DOT_COLORS = {1, 2, 3}
HIST_COLORS = {0, 3}

SPREAD_LONG_ATR = 1.5
SPREAD_SHORT_ATR = 2.5
DTE_TARGET = 20

WORKING_FRAME_PATH = Path(
    "/home/user/workspace/optionsr_research/bucket_a/pilot_2_8/_working_frame.parquet"
)
FEATURE_MATRIX = Path(
    "/home/user/workspace/optionsr_research/feature_matrix_v3_regime_expanded_leakfree_plus_volume.parquet"
)

# Pilot 4 SHIP headline numbers for sanity
SHIP_HEADLINE = {
    "n": 972,
    "sharpe": 1.4641019475307808,
    "sx_def": 1.9323569403228038,
    "hit": 0.5277777777777778,
}

# ---------------------------------------------------------------------------
# Module lifts (no copy-paste)
# ---------------------------------------------------------------------------
sys.path.insert(0, "/home/user/workspace/orats_adapter")
sys.path.insert(0, "/home/user/workspace/optionsr_research/instrument_sweep_2026_05_12")


def _import(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_combined = _import(
    "_combined",
    "/home/user/workspace/optionsr_research/universe_expansion_2026_05_12/run_combined.py",
)
_isweep = _import(
    "_isweep",
    "/home/user/workspace/optionsr_research/instrument_sweep_2026_05_12/run.py",
)
exit_pol = _import(
    "_exit_policies",
    "/home/user/workspace/optionsr_research/pilot_4_2026_05_12/exit_policies.py",
)

ORATS_TICKERS_57 = _combined.ORATS_TICKERS_57
NEW_TICKERS_49 = _combined.NEW_TICKERS_49
DROPPED_TICKERS = {"ABT", "BA", "KO"}
UNIVERSE_ACTIVE = sorted(
    (set(ORATS_TICKERS_57) | set(NEW_TICKERS_49)) - DROPPED_TICKERS
)
log.info("Universe size active=%d", len(UNIVERSE_ACTIVE))

cached_chain = _isweep.cached_chain
select_spread_by_atr = _isweep.select_spread_by_atr
chain_mid_for_strike_expir = _isweep.chain_mid_for_strike_expir
intrinsic_call = _isweep.intrinsic_call


# ---------------------------------------------------------------------------
# Step 1 — Entries with NO regime gate (superset for all cells)
# ---------------------------------------------------------------------------
def build_no_regime_entries():
    log.info("Loading working frame ...")
    df = pd.read_parquet(WORKING_FRAME_PATH)
    df = df[df["ticker"].isin(UNIVERSE_ACTIVE)].sort_values(["ticker", "date"]).reset_index(drop=True)
    df = df[df["date"] <= DATE_END].copy()
    log.info("Working frame filtered: %d rows %d tickers", len(df), df["ticker"].nunique())

    # consecutive in-squeeze run length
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
    log.info("Bars in window: %d", n0)

    # NO regime filter
    e8 = base["b3__ema_8"]; e21 = base["b3__ema_21"]; e34 = base["b3__ema_34"]
    e55 = base["b3__ema_55"]; e89 = base["ema_89_derived"]
    ema_ok = (e8 > e21) & (e21 > e34) & (e34 > e55) & (e55 > e89)
    close = base["close"]; atr21 = base["atr_21_derived"]
    zone_ok = (close.subtract(e21).abs() <= 1.0 * atr21)
    sqz_color_ok = base["sqz_u__squeeze_type"].isin(DOT_COLORS)
    dot_count_ok = base["sqz_dot_count"] >= DOT_COUNT_MIN
    hist_ok = base["sqz_u__momentum_color"].isin(HIST_COLORS)
    final_mask = ema_ok & zone_ok & sqz_color_ok & dot_count_ok & hist_ok
    n_no_regime = int(final_mask.sum())
    log.info("No-regime entries (superset): %d", n_no_regime)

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
    return entries, df


# ---------------------------------------------------------------------------
# Step 2 — Annotate entries with regime sub-axes + alt classifiers
# ---------------------------------------------------------------------------
REGIME_COLS = [
    "regime_trend", "regime_vol_level", "regime_trajectory",
    "regime_bucket_a_gate", "raf__k2_regime",
    "b3__sp_ema8_gt_sma200", "b3__sp_ema21_gt_sma50",
]


def annotate_regime(entries: pd.DataFrame) -> pd.DataFrame:
    log.info("Loading feature matrix slim view: %d cols", len(REGIME_COLS) + 2)
    fm = pd.read_parquet(
        FEATURE_MATRIX,
        columns=["ticker", "date"] + REGIME_COLS,
    )
    fm["date"] = pd.to_datetime(fm["date"])
    entries = entries.copy()
    entries["date"] = pd.to_datetime(entries["date"])
    out = entries.merge(fm, on=["ticker", "date"], how="left", validate="m:1")
    miss = out[REGIME_COLS].isna().sum()
    log.info("Annotation missing counts:\n%s", miss.to_string())
    return out


# ---------------------------------------------------------------------------
# Step 3 — Path simulation under atr3_touch
# ---------------------------------------------------------------------------
def simulate_path_atr3(df_full: pd.DataFrame, entries: pd.DataFrame) -> pd.DataFrame:
    fn = exit_pol.EXIT_POLICIES["atr3_touch"]
    extras_cols = exit_pol.policy_extras("atr3_touch")
    grouped = {t: g.reset_index(drop=True) for t, g in df_full.groupby("ticker", sort=False)}
    rows: list[dict] = []
    for t, sub in entries.groupby("ticker", sort=False):
        bars = grouped.get(t)
        if bars is None:
            continue
        idx_of = {d: i for i, d in enumerate(bars["date"].values)}
        close_arr = bars["close"].to_numpy()
        high_arr = bars["high"].to_numpy()
        date_arr = bars["date"].to_numpy()
        extras_arrs = {col: bars[col].to_numpy() for col in extras_cols}
        for r in sub.itertuples(index=False):
            entry_idx = idx_of.get(r.date)
            if entry_idx is None:
                continue
            entry_close = float(r.entry_close)
            atr = float(r.atr_entry)
            end = min(entry_idx + exit_pol.TIME_STOP_DAYS, len(bars) - 1)
            if end <= entry_idx:
                continue
            fwd_high = high_arr[entry_idx + 1 : end + 1]
            fwd_close = close_arr[entry_idx + 1 : end + 1]
            extra = {}
            if "b3__ema_21" in extras_cols:
                extra["ema21_arr"] = extras_arrs["b3__ema_21"][entry_idx + 1 : end + 1]
            if "sqz_u__squeeze_type" in extras_cols:
                extra["squeeze_type_arr"] = extras_arrs["sqz_u__squeeze_type"][entry_idx + 1 : end + 1]
            if "sqz_u__momentum_color" in extras_cols:
                extra["hist_color_arr"] = extras_arrs["sqz_u__momentum_color"][entry_idx + 1 : end + 1]
            k, why = fn(entry_close, atr, fwd_high, fwd_close, extra=extra)
            if k is None:
                continue
            exit_pos = entry_idx + 1 + k
            rows.append({
                "ticker": t,
                "entry_date": r.date,
                "exit_date": date_arr[exit_pos],
                "entry_close": entry_close,
                "exit_close": float(close_arr[exit_pos]),
                "atr_entry": atr,
                "hold_days": exit_pos - entry_idx,
                "exit_reason": why,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Step 4 — Price spreads for path
# ---------------------------------------------------------------------------
def price_spread_for_path(trades_path: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    skip = 0
    n = len(trades_path)
    t0 = time.time()
    for i, r in enumerate(trades_path.itertuples(index=False), 1):
        chain_e = cached_chain(r.ticker, pd.Timestamp(r.entry_date))
        sel = (
            select_spread_by_atr(chain_e, r.entry_close, r.atr_entry,
                                 SPREAD_LONG_ATR, SPREAD_SHORT_ATR, DTE_TARGET)
            if chain_e is not None else None
        )
        if sel is None:
            skip += 1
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
            "ticker": r.ticker,
            "entry_date": r.entry_date,
            "exit_date": r.exit_date,
            "entry_close": r.entry_close,
            "exit_close": r.exit_close,
            "atr_entry": r.atr_entry,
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
        if i % 500 == 0:
            log.info("  priced %d/%d skip=%d elapsed=%.0fs", i, n, skip, time.time() - t0)
    log.info("Total priced: %d / %d  skip=%d", len(rows), n, skip)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Step 5 — Metrics
# ---------------------------------------------------------------------------
def compute_metrics(trades: pd.DataFrame) -> dict:
    rop = trades["return_on_premium"].dropna()
    n = len(rop)
    if n == 0:
        return {
            "n": 0, "sharpe": None, "sx_deflated_558": None, "hit": None,
            "mean_rop": None, "std_rop": None, "mean_hold": None,
            "max_dd": None, "total_pnl": None,
            "exit_reason_breakdown": {},
        }
    mean_rop = float(rop.mean())
    std_rop = float(rop.std(ddof=0))
    mean_hold = float(trades["hold_days"].mean())
    win_rate = float((rop > 0).mean())
    sharpe = ((mean_rop / std_rop) * math.sqrt(252.0 / mean_hold)
              if std_rop > 0 and mean_hold > 0 else float("nan"))
    sx_def = sharpe * math.sqrt(n / BASELINE_N) if np.isfinite(sharpe) else float("nan")
    cumret = rop.cumsum().values
    peak = np.maximum.accumulate(cumret)
    max_dd = float((cumret - peak).min())
    total_pnl = float(trades["pnl"].sum())
    exit_dist = trades["exit_reason"].value_counts().to_dict()
    return {
        "n": int(n),
        "sharpe": float(sharpe) if np.isfinite(sharpe) else None,
        "sx_deflated_558": float(sx_def) if np.isfinite(sx_def) else None,
        "hit": win_rate,
        "mean_rop": mean_rop,
        "std_rop": std_rop,
        "mean_hold": mean_hold,
        "max_dd": max_dd,
        "total_pnl": total_pnl,
        "exit_reason_breakdown": {str(k): int(v) for k, v in exit_dist.items()},
    }


# ---------------------------------------------------------------------------
# Step 6 — Cell predicates
# ---------------------------------------------------------------------------
def cell_masks(priced: pd.DataFrame, full_bars: pd.DataFrame) -> list[dict]:
    """Return a list of cell dicts: {name, family, mask_priced, mask_universe_bars}.

    mask_priced operates on the priced trades dataframe.
    mask_universe_bars operates on the full window bars (used to compute
    gate_activation_rate). Both use the SAME predicate logic.
    """
    def _gate_for_row(df, pred):
        return pred(df)

    cells = []
    # ----- CONTROL: locked regime
    cells.append(dict(
        name="ctrl_locked_regime",
        family="control",
        pred=lambda d: d["regime_bucket_a_gate"].fillna(False).astype(bool),
        desc="regime_bucket_a_gate == True",
    ))
    # ----- FAMILY A: remove / loosen
    cells.append(dict(
        name="A1_no_regime",
        family="A_remove",
        pred=lambda d: pd.Series(True, index=d.index),
        desc="no regime filter at all",
    ))
    cells.append(dict(
        name="A2_trend_up_only",
        family="A_remove",
        pred=lambda d: d["regime_trend"].astype(str).eq("UP"),
        desc="regime_trend == UP",
    ))
    cells.append(dict(
        name="A3_trend_up_or_sideways",
        family="A_remove",
        pred=lambda d: d["regime_trend"].astype(str).isin(["UP", "SIDEWAYS"]),
        desc="regime_trend in {UP, SIDEWAYS}",
    ))
    cells.append(dict(
        name="A4_not_down",
        family="A_remove",
        pred=lambda d: d["regime_trend"].astype(str).ne("DOWN"),
        desc="regime_trend != DOWN",
    ))
    cells.append(dict(
        name="A5_not_stress",
        family="A_remove",
        pred=lambda d: d["regime_vol_level"].astype(str).ne("STRESS"),
        desc="regime_vol_level != STRESS",
    ))
    # ----- FAMILY B: tighten
    cells.append(dict(
        name="B1_trend_up_only_low_vol",
        family="B_tighten",
        pred=lambda d: (
            d["regime_trend"].astype(str).eq("UP")
            & d["regime_vol_level"].astype(str).isin(["LOW", "MID"])
        ),
        desc="trend==UP AND vol in {LOW,MID}",
    ))
    cells.append(dict(
        name="B2_trend_up_only_stable_traj",
        family="B_tighten",
        pred=lambda d: (
            d["regime_trend"].astype(str).eq("UP")
            & d["regime_trajectory"].astype(str).isin(["STABLE", "COMPRESSING"])
        ),
        desc="trend==UP AND traj in {STABLE,COMPRESSING}",
    ))
    cells.append(dict(
        name="B3_trend_up_only_all",
        family="B_tighten",
        pred=lambda d: (
            d["regime_trend"].astype(str).eq("UP")
            & d["regime_vol_level"].astype(str).isin(["LOW", "MID"])
            & d["regime_trajectory"].astype(str).isin(["STABLE", "COMPRESSING"])
        ),
        desc="strictest: trend==UP AND vol in {LOW,MID} AND traj in {STABLE,COMPRESSING}",
    ))
    cells.append(dict(
        name="B4_no_warmup",
        family="B_tighten",
        pred=lambda d: (
            d["regime_bucket_a_gate"].fillna(False).astype(bool)
            & d["regime_trend"].astype(str).ne("WARMUP")
            & d["regime_vol_level"].astype(str).ne("WARMUP")
            & d["regime_trajectory"].astype(str).ne("WARMUP")
        ),
        desc="locked gate AND none of trend/vol/traj is WARMUP",
    ))
    # ----- FAMILY C: alternative classifiers
    cells.append(dict(
        name="C1_raf_k2_bull",
        family="C_alt",
        pred=lambda d: d["raf__k2_regime"].fillna(0).astype(float).eq(1.0),
        desc="raf__k2_regime == 1",
    ))
    cells.append(dict(
        name="C2_sp_ema8_gt_sma200",
        family="C_alt",
        pred=lambda d: d["b3__sp_ema8_gt_sma200"].fillna(0).astype(float).eq(1.0),
        desc="b3__sp_ema8_gt_sma200 == 1",
    ))
    cells.append(dict(
        name="C3_sp_ema21_gt_sma50",
        family="C_alt",
        pred=lambda d: d["b3__sp_ema21_gt_sma50"].fillna(0).astype(float).eq(1.0),
        desc="b3__sp_ema21_gt_sma50 == 1",
    ))
    return cells


def compute_gate_activation_rate(full_bars: pd.DataFrame, pred) -> float:
    mask = pred(full_bars).fillna(False).astype(bool) if hasattr(pred(full_bars), "fillna") else pred(full_bars)
    return float(mask.mean())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    log.info("=" * 70)
    log.info("REGIME AUDIT START — Pilot 4 SHIP combo: spr_L15_S25_dte20_exit_atr3_touch")
    log.info("=" * 70)

    # Step 1: entries (no regime gate)
    entries_no_regime, df_full = build_no_regime_entries()
    log.info("Entries (no regime): %d", len(entries_no_regime))

    # Step 2: annotate
    entries_ann = annotate_regime(entries_no_regime)
    log.info("Annotated entries: %d cols", entries_ann.shape[1])
    # Save
    entries_ann.to_parquet(ROOT / "entries_no_regime_annotated.parquet", index=False)

    # Build full-window bars annotated for gate activation rate calculation
    log.info("Building universe-bars annotation for gate_activation_rate")
    bars_window = df_full[(df_full["date"] >= DATE_START) & (df_full["date"] <= DATE_END)].copy()
    fm_for_bars = pd.read_parquet(
        FEATURE_MATRIX, columns=["ticker", "date"] + REGIME_COLS,
    )
    fm_for_bars["date"] = pd.to_datetime(fm_for_bars["date"])
    # Drop any overlapping regime cols from bars_window to avoid suffix collisions
    drop_overlap = [c for c in REGIME_COLS if c in bars_window.columns]
    if drop_overlap:
        bars_window = bars_window.drop(columns=drop_overlap)
    bars_window = bars_window.merge(
        fm_for_bars, on=["ticker", "date"], how="left", validate="m:1"
    )
    log.info("bars_window annotated: %d rows", len(bars_window))

    # Step 3: path simulation under atr3_touch (one pass, no regime)
    log.info("Simulating atr3_touch paths over no-regime entries ...")
    t1 = time.time()
    path = simulate_path_atr3(df_full, entries_ann[[
        "ticker", "date", "entry_close", "atr_entry",
    ]])
    log.info("Paths: %d  elapsed=%.0fs", len(path), time.time() - t1)
    path.to_parquet(ROOT / "trades_path_no_regime_atr3.parquet", index=False)

    # Step 4: price spread for each path
    log.info("Warming chain cache for %d path rows ...", len(path))
    t2 = time.time()
    unique_keys = set()
    for r in path.itertuples(index=False):
        unique_keys.add((r.ticker, pd.Timestamp(r.entry_date).normalize()))
        unique_keys.add((r.ticker, pd.Timestamp(r.exit_date).normalize()))
    log.info("Unique chain lookups: %d", len(unique_keys))
    for i, (tk, d) in enumerate(sorted(unique_keys), 1):
        cached_chain(tk, d)
        if i % 500 == 0:
            log.info("  cache %d/%d  elapsed=%.0fs", i, len(unique_keys), time.time() - t2)
    log.info("Cache warmed in %.0fs", time.time() - t2)

    log.info("Pricing spread for %d paths ...", len(path))
    priced = price_spread_for_path(path)
    log.info("Priced: %d", len(priced))
    priced.to_parquet(ROOT / "priced_no_regime_atr3_L15S25_dte20.parquet", index=False)

    # Annotate priced with regime fields (merge on ticker+entry_date)
    fm_slim = pd.read_parquet(
        FEATURE_MATRIX, columns=["ticker", "date"] + REGIME_COLS,
    )
    fm_slim["date"] = pd.to_datetime(fm_slim["date"])
    priced["entry_date"] = pd.to_datetime(priced["entry_date"])
    priced_ann = priced.merge(
        fm_slim.rename(columns={"date": "entry_date"}),
        on=["ticker", "entry_date"], how="left", validate="m:1",
    )
    log.info("Annotated priced: cols=%d rows=%d", priced_ann.shape[1], len(priced_ann))

    # Step 5: run each cell
    log.info("=" * 70)
    log.info("Running cells")
    log.info("=" * 70)

    n_no_regime = len(priced_ann)
    all_summaries = []
    cells = cell_masks(priced_ann, bars_window)

    for cell in cells:
        name = cell["name"]
        pred = cell["pred"]
        mask = pred(priced_ann)
        if hasattr(mask, "fillna"):
            mask = mask.fillna(False)
        mask = mask.astype(bool)
        sub = priced_ann.loc[mask].copy()
        sub["cell_id"] = name
        sub.to_parquet(TRADES_DIR / f"{name}.parquet", index=False)

        # universe-bars activation rate
        mask_bars = pred(bars_window)
        if hasattr(mask_bars, "fillna"):
            mask_bars = mask_bars.fillna(False)
        mask_bars = mask_bars.astype(bool)
        gate_rate = float(mask_bars.mean())

        metrics = compute_metrics(sub)
        retention = (
            metrics["n"] / n_no_regime if n_no_regime > 0 else None
        ) if metrics["n"] is not None else None
        summary = {
            "cell_name": name,
            "family": cell["family"],
            "filter_desc": cell["desc"],
            **metrics,
            "gate_activation_rate": gate_rate,
            "retention_pct": retention,
            "n_no_regime_reference": n_no_regime,
        }
        with open(SUMMARY_DIR / f"{name}.json", "w") as f:
            json.dump(summary, f, indent=2, default=str)
        all_summaries.append(summary)
        log.info(
            "  %-32s N=%-4d Sharpe=%6.3f Sx_def=%6.3f hit=%.3f max_dd=%7.2f gate=%.3f retention=%.3f",
            name,
            metrics["n"] if metrics["n"] is not None else -1,
            metrics["sharpe"] if metrics["sharpe"] is not None else float("nan"),
            metrics["sx_deflated_558"] if metrics["sx_deflated_558"] is not None else float("nan"),
            metrics["hit"] if metrics["hit"] is not None else float("nan"),
            metrics["max_dd"] if metrics["max_dd"] is not None else float("nan"),
            gate_rate,
            retention if retention is not None else float("nan"),
        )

    # Sanity check: ctrl_locked_regime reproduces SHIP
    ctrl = next(s for s in all_summaries if s["cell_name"] == "ctrl_locked_regime")
    ok_n = ctrl["n"] == SHIP_HEADLINE["n"]
    ok_sr = abs(ctrl["sharpe"] - SHIP_HEADLINE["sharpe"]) < 1e-6
    ok_sx = abs(ctrl["sx_deflated_558"] - SHIP_HEADLINE["sx_def"]) < 1e-6
    log.info("=" * 70)
    log.info("CONTROL SANITY: N match=%s Sharpe match=%s Sx_def match=%s",
             ok_n, ok_sr, ok_sx)
    log.info("  got: N=%d Sharpe=%.6f Sx=%.6f", ctrl["n"], ctrl["sharpe"], ctrl["sx_deflated_558"])
    log.info("  SHIP: N=%d Sharpe=%.6f Sx=%.6f", SHIP_HEADLINE["n"], SHIP_HEADLINE["sharpe"], SHIP_HEADLINE["sx_def"])

    # Leaderboard
    df = pd.DataFrame(all_summaries)
    cols = [
        "cell_name", "family", "n", "sharpe", "sx_deflated_558",
        "hit", "max_dd", "total_pnl", "gate_activation_rate",
        "retention_pct", "mean_rop", "std_rop", "mean_hold",
        "filter_desc",
    ]
    lb = df[cols].rename(
        columns={"sx_deflated_558": "Sx_def", "sharpe": "Sharpe", "n": "N"}
    ).sort_values("Sx_def", ascending=False, na_position="last")
    lb.to_csv(ROOT / "leaderboard.csv", index=False)
    log.info("Wrote leaderboard.csv with %d rows", len(lb))
    log.info("Top 5 by Sx_def:\n%s", lb.head(5).to_string(index=False))

    log.info("Done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
