"""Bucket A Pilot 2.8 — Parameter Permutation Sweep.

Sweeps 500 random combinations of entry- and exit-axis parameters across the
leak-free feature matrix, measuring Sharpe / Sortino / win-rate / mean-hold per
combination. Combo #1 is locked to the user's discretionary settings; combos
2-500 are random samples from the Cartesian product of the locked grid using
numpy.random.default_rng(seed=20260512).

Pure measurement: no ML, no tuning. Adapts the Pilot 1 triple-barrier
walk-forward logic to be parameter-driven across two exit types
(fixed_barrier, trailing_keltner_pullback) and tunable stop-persistence.

Locked always-on gate components:
    - EMA stack: b3__ema_8 > b3__ema_21 > b3__ema_34 > b3__ema_55 > ema_89_derived
    - Regime: regime_bucket_a_gate == True
    - Squeeze compressed and not yet fired: sqz_u__squeeze_type >= 2
      AND sqz_u__is_squeeze_over == 0

Swept entry axes (applied on top of always-on gate):
    - entry_zone_atr_mult: |close - ema_21| <= mult * ATR_21
    - momentum_color_filter: list of allowed sqz_u__momentum_color values (or None)
    - require_momentum_increasing: bool (sqz_u__momentum_increasing == 1)
    - squeeze_compression_bbkc_threshold: sqz_u__bb_kc_ratio <= threshold

Swept exit axes:
    - target_atr_mult: WIN target = ema_21(k) + target_atr_mult * ATR_at_entry
    - target_exit_type: {fixed_barrier, trailing_keltner_pullback}
    - stop_atr_mult: stop threshold = ema_21(k) - stop_atr_mult * ATR_at_entry
    - stop_persistence_days: required consecutive sub-stop closes
    - vertical_days: max hold; on hit, label by sign of realized return vs
      0.005 * ATR_at_entry threshold

Tie-break: if a single bar hits target AND stop, label LOSS (AFML conservative).
"""

from __future__ import annotations

import itertools
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Locked grid (per brief)
# ---------------------------------------------------------------------------

ENTRY_ZONE_ATR_MULT_VALUES = (0.5, 0.75, 1.0, 1.25)
# None = no filter; otherwise a sorted tuple of momentum_color values to allow
MOMENTUM_COLOR_FILTER_VALUES = (
    None,
    (0,),
    (3,),
    (0, 3),
    (0, 2, 3),
    (2, 3),  # brief writes [3,2]; treated as a set
)
REQUIRE_MOMENTUM_INCREASING_VALUES = (True, False)
SQUEEZE_BBKC_THRESHOLD_VALUES = (0.6, 0.7, 0.8, 0.9, 1.0)

TARGET_ATR_MULT_VALUES = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
TARGET_EXIT_TYPE_VALUES = ("fixed_barrier", "trailing_keltner_pullback")
STOP_ATR_MULT_VALUES = (1.5, 2.0, 2.5)
STOP_PERSISTENCE_DAYS_VALUES = (1, 2, 3)
VERTICAL_DAYS_VALUES = (10, 15, 20, 30)

GRID = {
    "entry_zone_atr_mult": ENTRY_ZONE_ATR_MULT_VALUES,
    "momentum_color_filter": MOMENTUM_COLOR_FILTER_VALUES,
    "require_momentum_increasing": REQUIRE_MOMENTUM_INCREASING_VALUES,
    "squeeze_compression_bbkc_threshold": SQUEEZE_BBKC_THRESHOLD_VALUES,
    "target_atr_mult": TARGET_ATR_MULT_VALUES,
    "target_exit_type": TARGET_EXIT_TYPE_VALUES,
    "stop_atr_mult": STOP_ATR_MULT_VALUES,
    "stop_persistence_days": STOP_PERSISTENCE_DAYS_VALUES,
    "vertical_days": VERTICAL_DAYS_VALUES,
}

DISCRETIONARY_SEED = {
    "entry_zone_atr_mult": 1.0,
    "momentum_color_filter": (0, 3),
    "require_momentum_increasing": True,
    "squeeze_compression_bbkc_threshold": 1.0,
    "target_atr_mult": 3.0,
    "target_exit_type": "trailing_keltner_pullback",
    "stop_atr_mult": 2.0,
    "stop_persistence_days": 2,
    "vertical_days": 20,
}

RNG_SEED = 20260512
N_COMBOS_DEFAULT = 500
MIN_TRADES_FOR_LEADERBOARD = 100

LABEL_WIN = "WIN"
LABEL_LOSS = "LOSS"
LABEL_NEUTRAL = "NEUTRAL"


# ---------------------------------------------------------------------------
# Working-frame builder
# ---------------------------------------------------------------------------

DEFAULT_MATRIX = "/home/user/workspace/optionsr_research/feature_matrix_v3_regime_expanded_leakfree.parquet"
DEFAULT_PANEL_DIRS = (
    "/home/user/workspace/sleeve_A_30pit_v2/panel_volume_joined",
    "/home/user/workspace/sleeve_A_30pit_v2/panel_volume_joined_expanded",
)
DEFAULT_OUT_DIR = "/home/user/workspace/optionsr_research/bucket_a/pilot_2_8"
DEFAULT_WORKING_CACHE = "/home/user/workspace/optionsr_research/bucket_a/pilot_2_8/_working_frame.parquet"


def _load_close_panel(tickers: Iterable[str], panel_dirs: Iterable[str]) -> pd.DataFrame:
    frames = []
    for tkr in tickers:
        for d_root in panel_dirs:
            fp = Path(d_root) / f"{tkr}.parquet"
            if fp.exists():
                d = pd.read_parquet(fp, columns=["ticker", "date", "open", "high", "low", "close"])
                d["date"] = pd.to_datetime(d["date"]).dt.normalize()
                frames.append(d)
                break
    return pd.concat(frames, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)


def _derive_ema_89_and_atr_21(panel: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for tkr, g in panel.groupby("ticker", sort=False):
        g = g.sort_values("date").copy()
        g["ema_89_derived"] = g["close"].ewm(span=89, adjust=False).mean()
        prev_close = g["close"].shift(1)
        tr = pd.concat(
            [
                (g["high"] - g["low"]).abs(),
                (g["high"] - prev_close).abs(),
                (g["low"] - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        g["atr_21_derived"] = tr.ewm(alpha=1.0 / 21.0, adjust=False, min_periods=21).mean()
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def build_working_frame(
    matrix_path: str = DEFAULT_MATRIX,
    panel_dirs: Iterable[str] = DEFAULT_PANEL_DIRS,
    cache_path: str | None = DEFAULT_WORKING_CACHE,
) -> pd.DataFrame:
    """Join the leak-free matrix with raw OHLC and derived ema_89, ATR_21.

    Cached at cache_path for fast re-runs.
    """
    if cache_path is not None:
        p = Path(cache_path)
        if p.exists():
            return pd.read_parquet(p)

    fm_cols_needed = [
        "ticker", "date",
        "b3__ema_8", "b3__ema_21", "b3__ema_34", "b3__ema_55",
        "regime_bucket_a_gate",
        "sqz_u__squeeze_type", "sqz_u__is_squeeze_over",
        "sqz_u__momentum_color", "sqz_u__momentum_increasing",
        "sqz_u__bb_kc_ratio",
    ]
    fm = pd.read_parquet(matrix_path, columns=fm_cols_needed)
    fm["date"] = pd.to_datetime(fm["date"]).dt.normalize()
    tickers = sorted(fm["ticker"].unique())
    panel = _load_close_panel(tickers, panel_dirs)
    panel = _derive_ema_89_and_atr_21(panel)
    df = fm.merge(
        panel[["ticker", "date", "open", "high", "low", "close", "ema_89_derived", "atr_21_derived"]],
        on=["ticker", "date"],
        how="left",
    )
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)
    return df


# ---------------------------------------------------------------------------
# Gate masks (vectorized)
# ---------------------------------------------------------------------------

def always_on_gate(df: pd.DataFrame) -> pd.Series:
    ema_stack = (
        (df["b3__ema_8"] > df["b3__ema_21"]) &
        (df["b3__ema_21"] > df["b3__ema_34"]) &
        (df["b3__ema_34"] > df["b3__ema_55"]) &
        (df["b3__ema_55"] > df["ema_89_derived"])
    )
    regime = df["regime_bucket_a_gate"].fillna(False).astype(bool)
    sqz_not_fired = (df["sqz_u__squeeze_type"] >= 2) & (df["sqz_u__is_squeeze_over"] == 0)
    atr_ok = df["atr_21_derived"].notna() & (df["atr_21_derived"] > 0)
    close_ok = df["close"].notna()
    return (ema_stack & regime & sqz_not_fired & atr_ok & close_ok).fillna(False)


def entry_gate(df: pd.DataFrame, always_on: pd.Series, params: dict) -> pd.Series:
    """Apply swept entry filters on top of the always-on gate."""
    keltner = (df["close"] - df["b3__ema_21"]).abs() <= params["entry_zone_atr_mult"] * df["atr_21_derived"]
    mcf = params["momentum_color_filter"]
    if mcf is None:
        mom_col = pd.Series(True, index=df.index)
    else:
        mom_col = df["sqz_u__momentum_color"].isin(list(mcf))
    if params["require_momentum_increasing"]:
        mom_inc = (df["sqz_u__momentum_increasing"] == 1).fillna(False)
    else:
        mom_inc = pd.Series(True, index=df.index)
    bbkc = (df["sqz_u__bb_kc_ratio"] <= params["squeeze_compression_bbkc_threshold"]).fillna(False)
    return (always_on & keltner & mom_col & mom_inc & bbkc).fillna(False)


# ---------------------------------------------------------------------------
# Walk-forward exit evaluator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExitResult:
    exit_offset: int
    exit_close: float
    exit_reason: str
    label: str


def evaluate_exit(
    closes: np.ndarray,         # closes[0] = entry close; closes[k] for k>=1 are forward bars
    emas: np.ndarray,           # emas[k] = ema_21 at bar t+k
    atr_entry: float,
    target_atr_mult: float,
    target_exit_type: str,
    stop_atr_mult: float,
    stop_persistence_days: int,
    vertical_days: int,
) -> ExitResult:
    """Apply parameter-driven exit logic.

    fixed_barrier: WIN at first k>=1 where close[k] >= ema[k] + target_atr_mult*ATR.
    trailing_keltner_pullback: ARM at first such k; after ARM, WIN at first
        k'>k where close[k'] < ema[k'] + 1*ATR.
    LOSS: stop_persistence_days consecutive (sliding) closes < ema - stop*ATR.
        Exit on the last bar that completes the run.
    NEUTRAL_VERTICAL: neither hit by t+vertical_days. Exit at vertical close.
        Re-label by sign of realized return vs 0.005*ATR threshold:
            WIN if return > +0.005*ATR / entry_close
            LOSS if return < -0.005*ATR / entry_close
            else NEUTRAL.
    Tie-break: single bar hits target AND stop -> LOSS.
    """
    if not np.isfinite(atr_entry) or atr_entry <= 0:
        raise ValueError(f"atr_entry must be positive finite, got {atr_entry}")
    if closes.shape != emas.shape:
        raise ValueError("closes and emas must share shape")
    n = closes.shape[0]
    if n < 2:
        raise ValueError("need entry + >=1 forward bar")

    max_k = min(vertical_days, n - 1)
    entry_close = closes[0]
    stop_thresh = emas - stop_atr_mult * atr_entry  # per-bar dynamic stop
    target_thresh = emas + target_atr_mult * atr_entry
    trail_thresh = emas + 1.0 * atr_entry  # only used when trailing

    consecutive_below = 0
    armed = False

    for k in range(1, max_k + 1):
        c_k = closes[k]

        # Stop side: persistence counter on consecutive sub-stop closes
        if c_k < stop_thresh[k]:
            consecutive_below += 1
        else:
            consecutive_below = 0
        stop_hit = consecutive_below >= stop_persistence_days

        # Target side
        if target_exit_type == "fixed_barrier":
            target_hit = c_k >= target_thresh[k]
            if target_hit and stop_hit:
                # Tie-break LOSS
                return ExitResult(k, float(c_k), "LOSS_TIE", LABEL_LOSS)
            if target_hit:
                return ExitResult(k, float(c_k), "WIN_TARGET", LABEL_WIN)
            if stop_hit:
                return ExitResult(k, float(c_k), "LOSS_STOP_PERSIST", LABEL_LOSS)
        elif target_exit_type == "trailing_keltner_pullback":
            if not armed:
                arm_hit = c_k >= target_thresh[k]
                if arm_hit and stop_hit:
                    return ExitResult(k, float(c_k), "LOSS_TIE", LABEL_LOSS)
                if arm_hit:
                    armed = True
                    # Continue to next bar without exiting; check trail next iter
                elif stop_hit:
                    return ExitResult(k, float(c_k), "LOSS_STOP_PERSIST", LABEL_LOSS)
            else:
                # Armed: monitor pullback below trail_thresh
                pullback_hit = c_k < trail_thresh[k]
                if pullback_hit and stop_hit:
                    return ExitResult(k, float(c_k), "LOSS_TIE", LABEL_LOSS)
                if pullback_hit:
                    return ExitResult(k, float(c_k), "WIN_TRAIL_PULLBACK", LABEL_WIN)
                if stop_hit:
                    return ExitResult(k, float(c_k), "LOSS_STOP_PERSIST", LABEL_LOSS)
        else:
            raise ValueError(f"Unknown target_exit_type: {target_exit_type}")

    # Vertical hit
    exit_close = float(closes[max_k])
    realized_return = (exit_close - entry_close) / entry_close
    threshold_ret = 0.005 * atr_entry / entry_close
    if realized_return > threshold_ret:
        label = LABEL_WIN
        reason = "NEUTRAL_VERTICAL_POS"
    elif realized_return < -threshold_ret:
        label = LABEL_LOSS
        reason = "NEUTRAL_VERTICAL_NEG"
    else:
        label = LABEL_NEUTRAL
        reason = "NEUTRAL_VERTICAL_FLAT"
    return ExitResult(max_k, exit_close, reason, label)


# ---------------------------------------------------------------------------
# Vectorized per-combo trade-walking
# ---------------------------------------------------------------------------

@dataclass
class TickerArrays:
    """Precomputed numpy arrays for a single ticker, ordered by date ascending."""
    ticker: str
    dates: np.ndarray         # datetime64[ns]
    close: np.ndarray         # float64
    ema_21: np.ndarray        # float64
    atr_21: np.ndarray        # float64


def build_ticker_arrays(df: pd.DataFrame) -> dict[str, TickerArrays]:
    out = {}
    for tkr, g in df.groupby("ticker", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        out[tkr] = TickerArrays(
            ticker=tkr,
            dates=g["date"].values,
            close=g["close"].values.astype(np.float64),
            ema_21=g["b3__ema_21"].values.astype(np.float64),
            atr_21=g["atr_21_derived"].values.astype(np.float64),
        )
    return out


def build_global_index(df: pd.DataFrame) -> tuple[np.ndarray, dict[str, int]]:
    """Per-row, give each row a per-ticker position index, so a boolean mask
    over `df` can be turned directly into (ticker, position) pairs.
    """
    # Use a stable cumulative count
    pos = df.groupby("ticker", sort=False).cumcount().values.astype(np.int64)
    return pos, {}


def walk_combo_trades(
    gate_mask: np.ndarray,            # boolean over rows of df (sorted by ticker, date)
    tickers_array: np.ndarray,        # string per row
    positions_in_ticker: np.ndarray,  # per-row position within ticker (0..len(ticker)-1)
    ticker_arrays: dict[str, TickerArrays],
    params: dict,
) -> tuple[int, list[dict]]:
    """Walk every gate firing forward and label. Returns (n_gate, trade_rows)."""
    idxs = np.flatnonzero(gate_mask)
    n_gate = int(idxs.size)
    rows: list[dict] = []
    vertical_days = int(params["vertical_days"])
    target_atr_mult = float(params["target_atr_mult"])
    target_exit_type = str(params["target_exit_type"])
    stop_atr_mult = float(params["stop_atr_mult"])
    stop_persistence_days = int(params["stop_persistence_days"])

    for i in idxs:
        tkr = tickers_array[i]
        pos = int(positions_in_ticker[i])
        ta = ticker_arrays.get(tkr)
        if ta is None:
            continue
        n_panel = ta.close.shape[0]
        if pos + 1 >= n_panel:
            # no forward bars
            continue
        atr_entry = ta.atr_21[pos]
        if not np.isfinite(atr_entry) or atr_entry <= 0:
            continue
        end_excl = min(pos + vertical_days + 1, n_panel)
        closes = ta.close[pos:end_excl]
        emas = ta.ema_21[pos:end_excl]
        if closes.shape[0] < 2:
            continue
        if not np.isfinite(closes[0]) or not np.isfinite(emas[0]):
            continue
        # If forward bars contain NaN ema, forward-fill defensively
        if np.isnan(emas).any():
            # tail NaNs -> ffill
            mask = np.isnan(emas)
            if mask[0]:
                continue
            last = emas[0]
            for j in range(emas.shape[0]):
                if np.isnan(emas[j]):
                    emas[j] = last
                else:
                    last = emas[j]
        try:
            res = evaluate_exit(
                closes=closes,
                emas=emas,
                atr_entry=float(atr_entry),
                target_atr_mult=target_atr_mult,
                target_exit_type=target_exit_type,
                stop_atr_mult=stop_atr_mult,
                stop_persistence_days=stop_persistence_days,
                vertical_days=vertical_days,
            )
        except ValueError:
            continue
        entry_close = float(closes[0])
        realized_return = (res.exit_close - entry_close) / entry_close
        rows.append({
            "ticker": tkr,
            "entry_ts": ta.dates[pos],
            "exit_ts": ta.dates[pos + res.exit_offset],
            "entry_close": entry_close,
            "exit_close": res.exit_close,
            "entry_atr_21": float(atr_entry),
            "hold_days": int(res.exit_offset),
            "exit_reason": res.exit_reason,
            "realized_return": float(realized_return),
            "label": res.label,
        })
    return n_gate, rows


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate_metrics(trade_rows: list[dict]) -> dict:
    """Compute per-combo aggregate metrics from a list of trade rows."""
    n = len(trade_rows)
    if n == 0:
        return {
            "n_trades": 0,
            "n_win": 0,
            "n_loss": 0,
            "n_neutral": 0,
            "win_rate": float("nan"),
            "win_rate_inclusive": float("nan"),
            "mean_hold": float("nan"),
            "mean_return": float("nan"),
            "median_return": float("nan"),
            "return_std": float("nan"),
            "downside_std": float("nan"),
            "sharpe": float("nan"),
            "sortino": float("nan"),
            "sharpe_x_sqrtN_ratio": float("nan"),
        }
    df = pd.DataFrame(trade_rows)
    n_win = int((df["label"] == LABEL_WIN).sum())
    n_loss = int((df["label"] == LABEL_LOSS).sum())
    n_neutral = int((df["label"] == LABEL_NEUTRAL).sum())
    decisive = n_win + n_loss
    win_rate = (n_win / decisive) if decisive > 0 else float("nan")
    win_rate_inc = (n_win / n) if n > 0 else float("nan")
    mean_hold = float(df["hold_days"].mean())
    rets = df["realized_return"].values.astype(np.float64)
    mean_ret = float(np.nanmean(rets))
    median_ret = float(np.nanmedian(rets))
    std_ret = float(np.nanstd(rets, ddof=1)) if n >= 2 else float("nan")
    # Downside deviation: penalize only returns < 0 vs 0 baseline
    neg = rets[rets < 0.0]
    if neg.size >= 2:
        downside_std = float(np.sqrt(np.mean(neg ** 2)))
    elif neg.size == 1:
        downside_std = float(abs(neg[0]))
    else:
        downside_std = float("nan")
    if n >= 2 and std_ret > 0 and mean_hold > 0:
        trades_per_year = 252.0 / mean_hold
        sharpe = float((mean_ret / std_ret) * np.sqrt(trades_per_year))
    else:
        sharpe = float("nan")
    if n >= 2 and downside_std and downside_std > 0 and mean_hold > 0:
        trades_per_year = 252.0 / mean_hold
        sortino = float((mean_ret / downside_std) * np.sqrt(trades_per_year))
    else:
        sortino = float("nan")
    sharpe_x_sqrtN = sharpe * float(np.sqrt(n / 558.0)) if np.isfinite(sharpe) else float("nan")
    return {
        "n_trades": n,
        "n_win": n_win,
        "n_loss": n_loss,
        "n_neutral": n_neutral,
        "win_rate": win_rate,
        "win_rate_inclusive": win_rate_inc,
        "mean_hold": mean_hold,
        "mean_return": mean_ret,
        "median_return": median_ret,
        "return_std": std_ret,
        "downside_std": downside_std,
        "sharpe": sharpe,
        "sortino": sortino,
        "sharpe_x_sqrtN_ratio": sharpe_x_sqrtN,
    }


# ---------------------------------------------------------------------------
# Combo sampling
# ---------------------------------------------------------------------------

def sample_combinations(
    n: int = N_COMBOS_DEFAULT,
    seed: int = RNG_SEED,
    seed_point: dict | None = None,
) -> list[dict]:
    """Return n combination dicts. Combo #1 is seed_point if provided; the rest
    are random uniform samples from the locked grid using
    numpy.random.default_rng(seed).
    """
    rng = np.random.default_rng(seed)
    combos = []
    if seed_point is not None:
        combos.append(dict(seed_point))
    target = n
    while len(combos) < target:
        combo = {
            "entry_zone_atr_mult": float(rng.choice(ENTRY_ZONE_ATR_MULT_VALUES)),
            "momentum_color_filter": MOMENTUM_COLOR_FILTER_VALUES[rng.integers(len(MOMENTUM_COLOR_FILTER_VALUES))],
            "require_momentum_increasing": bool(REQUIRE_MOMENTUM_INCREASING_VALUES[rng.integers(len(REQUIRE_MOMENTUM_INCREASING_VALUES))]),
            "squeeze_compression_bbkc_threshold": float(rng.choice(SQUEEZE_BBKC_THRESHOLD_VALUES)),
            "target_atr_mult": float(rng.choice(TARGET_ATR_MULT_VALUES)),
            "target_exit_type": str(TARGET_EXIT_TYPE_VALUES[rng.integers(len(TARGET_EXIT_TYPE_VALUES))]),
            "stop_atr_mult": float(rng.choice(STOP_ATR_MULT_VALUES)),
            "stop_persistence_days": int(rng.choice(STOP_PERSISTENCE_DAYS_VALUES)),
            "vertical_days": int(rng.choice(VERTICAL_DAYS_VALUES)),
        }
        combos.append(combo)
    return combos[:target]


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def _serialize_param(v):
    if isinstance(v, tuple):
        return list(v)
    return v


def run_sweep(
    matrix_path: str = DEFAULT_MATRIX,
    panel_dirs: Iterable[str] = DEFAULT_PANEL_DIRS,
    out_dir: str = DEFAULT_OUT_DIR,
    n_combos: int = N_COMBOS_DEFAULT,
    seed: int = RNG_SEED,
    save_per_combo_trades: bool = False,
    cache_working_frame: bool = True,
    verbose: bool = True,
) -> dict:
    """Execute the full Pilot 2.8 sweep and persist all deliverables."""
    t0 = time.time()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"[t={time.time() - t0:6.1f}s] Building working frame...")
    df = build_working_frame(
        matrix_path=matrix_path,
        panel_dirs=panel_dirs,
        cache_path=str(out_p / "_working_frame.parquet") if cache_working_frame else None,
    )
    if verbose:
        print(f"[t={time.time() - t0:6.1f}s] Working frame: shape={df.shape}")

    # Precompute always-on gate
    always = always_on_gate(df).values
    tickers_arr = df["ticker"].values
    positions = df.groupby("ticker", sort=False).cumcount().values.astype(np.int64)
    ticker_arrays = build_ticker_arrays(df)

    combos = sample_combinations(n=n_combos, seed=seed, seed_point=DISCRETIONARY_SEED)
    if verbose:
        print(f"[t={time.time() - t0:6.1f}s] Sampled {len(combos)} combos (seed={seed})")

    results_rows = []
    n_skipped_below_min = 0
    errors_log = []

    # Precompute the per-row columns we will reuse
    close_v = df["close"].values
    ema21_v = df["b3__ema_21"].values
    atr_v = df["atr_21_derived"].values
    mom_col_v = df["sqz_u__momentum_color"].values
    mom_inc_v = df["sqz_u__momentum_increasing"].values
    bbkc_v = df["sqz_u__bb_kc_ratio"].values

    # For mom_inc / bbkc / mom_col handle NaN
    mom_inc_eq1 = (mom_inc_v == 1)
    # bbkc may contain NaN; comparison returns False if NaN
    # mom_col_v is non-nan int

    for ci, params in enumerate(combos, start=1):
        ct0 = time.time()
        try:
            # Vectorized gate
            kel = np.abs(close_v - ema21_v) <= params["entry_zone_atr_mult"] * atr_v
            mcf = params["momentum_color_filter"]
            if mcf is None:
                mc = np.ones(close_v.shape[0], dtype=bool)
            else:
                mc = np.isin(mom_col_v, list(mcf))
            if params["require_momentum_increasing"]:
                mi = mom_inc_eq1
            else:
                mi = np.ones(close_v.shape[0], dtype=bool)
            bbk = bbkc_v <= params["squeeze_compression_bbkc_threshold"]
            # NaN safety
            kel = np.where(np.isnan(close_v) | np.isnan(ema21_v) | np.isnan(atr_v), False, kel)
            bbk = np.where(np.isnan(bbkc_v), False, bbk)
            gate = always & kel & mc & mi & bbk

            n_gate, trade_rows = walk_combo_trades(
                gate_mask=gate,
                tickers_array=tickers_arr,
                positions_in_ticker=positions,
                ticker_arrays=ticker_arrays,
                params=params,
            )

            agg = aggregate_metrics(trade_rows)
            row = {
                "combo_id": ci,
                "is_discretionary_seed": (ci == 1),
                "n_gate_firings": int(n_gate),
                **{k: _serialize_param(v) for k, v in params.items()},
                **agg,
                "wall_clock_sec": float(time.time() - ct0),
                "error": "",
            }
            if agg["n_trades"] < MIN_TRADES_FOR_LEADERBOARD:
                n_skipped_below_min += 1
                row["skipped_below_min"] = True
            else:
                row["skipped_below_min"] = False
            results_rows.append(row)

            if save_per_combo_trades and ci == 1:
                # Save the seed combo's per-trade table for inspection
                pd.DataFrame(trade_rows).to_parquet(out_p / "seed_combo_trades.parquet", index=False)

            if verbose and (ci <= 3 or ci % 50 == 0 or ci == len(combos)):
                print(
                    f"[t={time.time() - t0:6.1f}s] combo {ci}/{len(combos)} "
                    f"n_gate={n_gate} n_trades={agg['n_trades']} "
                    f"sharpe={agg['sharpe']:.3f} sortino={agg['sortino']:.3f} "
                    f"win_rate={agg['win_rate']:.3f} "
                    f"({(time.time() - ct0):.2f}s)"
                )
        except Exception as e:  # pragma: no cover — defensive
            errors_log.append({"combo_id": ci, "error": repr(e), "params": params})
            results_rows.append({
                "combo_id": ci,
                "is_discretionary_seed": (ci == 1),
                **{k: _serialize_param(v) for k, v in params.items()},
                "n_gate_firings": 0,
                "n_trades": 0,
                "sharpe": float("nan"),
                "sortino": float("nan"),
                "sharpe_x_sqrtN_ratio": float("nan"),
                "skipped_below_min": True,
                "error": repr(e),
                "wall_clock_sec": float(time.time() - ct0),
            })
            if verbose:
                print(f"[t={time.time() - t0:6.1f}s] combo {ci} ERROR: {e!r}")

    # Build results DataFrame
    results = pd.DataFrame(results_rows)
    # Add leaderboard ranks (1 = best)
    qualifying = results[~results["skipped_below_min"]].copy()
    for metric in ("sharpe", "sortino", "sharpe_x_sqrtN_ratio"):
        rank_col = f"rank_{metric}"
        results[rank_col] = np.nan
        if not qualifying.empty:
            ranks = qualifying[metric].rank(method="min", ascending=False)
            results.loc[qualifying.index, rank_col] = ranks.values

    # Persist results
    results_path = out_p / "results.parquet"
    results.to_parquet(results_path, index=False)
    results.to_csv(out_p / "results.csv", index=False)

    # Build leaderboards
    def _topN(metric: str, n: int = 10) -> list[dict]:
        q = qualifying.sort_values(metric, ascending=False).head(n)
        cols = [
            "combo_id", "is_discretionary_seed", "n_gate_firings", "n_trades",
            "win_rate", "mean_hold", "sharpe", "sortino", "sharpe_x_sqrtN_ratio",
            "entry_zone_atr_mult", "momentum_color_filter",
            "require_momentum_increasing", "squeeze_compression_bbkc_threshold",
            "target_atr_mult", "target_exit_type", "stop_atr_mult",
            "stop_persistence_days", "vertical_days",
        ]
        return q[cols].to_dict(orient="records")

    leaderboards = {
        "by_sharpe": _topN("sharpe", 10),
        "by_sortino": _topN("sortino", 10),
        "by_sharpe_x_sqrtN": _topN("sharpe_x_sqrtN_ratio", 10),
        "seed": int(seed),
        "n_combos": int(len(combos)),
        "n_qualifying": int(len(qualifying)),
    }
    with open(out_p / "leaderboard_top_10.json", "w") as f:
        json.dump(leaderboards, f, indent=2, default=str)

    # Discretionary seed rank
    seed_row = results[results["combo_id"] == 1].iloc[0].to_dict()
    seed_rank = {
        "combo_id": 1,
        "params": {k: _serialize_param(v) for k, v in DISCRETIONARY_SEED.items()},
        "n_gate_firings": int(seed_row["n_gate_firings"]),
        "n_trades": int(seed_row["n_trades"]),
        "win_rate": float(seed_row["win_rate"]) if pd.notna(seed_row["win_rate"]) else None,
        "mean_hold": float(seed_row["mean_hold"]) if pd.notna(seed_row["mean_hold"]) else None,
        "sharpe": float(seed_row["sharpe"]) if pd.notna(seed_row["sharpe"]) else None,
        "sortino": float(seed_row["sortino"]) if pd.notna(seed_row["sortino"]) else None,
        "sharpe_x_sqrtN_ratio": float(seed_row["sharpe_x_sqrtN_ratio"]) if pd.notna(seed_row["sharpe_x_sqrtN_ratio"]) else None,
        "rank_sharpe": (int(seed_row["rank_sharpe"]) if pd.notna(seed_row.get("rank_sharpe")) else None),
        "rank_sortino": (int(seed_row["rank_sortino"]) if pd.notna(seed_row.get("rank_sortino")) else None),
        "rank_sharpe_x_sqrtN": (int(seed_row["rank_sharpe_x_sqrtN_ratio"]) if pd.notna(seed_row.get("rank_sharpe_x_sqrtN_ratio")) else None),
        "skipped_below_min": bool(seed_row["skipped_below_min"]),
    }
    with open(out_p / "discretionary_seed_rank.json", "w") as f:
        json.dump(seed_rank, f, indent=2, default=str)

    # Parameter sensitivity: one-way ANOVA-style group means for each axis,
    # restricted to qualifying combos, regressed against sharpe.
    sensitivity = {}
    if not qualifying.empty:
        for axis in [
            "entry_zone_atr_mult", "momentum_color_filter",
            "require_momentum_increasing", "squeeze_compression_bbkc_threshold",
            "target_atr_mult", "target_exit_type", "stop_atr_mult",
            "stop_persistence_days", "vertical_days",
        ]:
            grp = qualifying.groupby(qualifying[axis].astype(str), dropna=False)["sharpe"]
            means = grp.mean().to_dict()
            sizes = grp.size().to_dict()
            stds = grp.std(ddof=1).to_dict()
            # F-stat one-way ANOVA
            overall_mean = qualifying["sharpe"].mean()
            ss_between = float(sum(sizes[k] * (means[k] - overall_mean) ** 2 for k in means))
            ss_within = float(sum(
                ((qualifying.loc[qualifying[axis].astype(str) == k, "sharpe"] - means[k]) ** 2).sum()
                for k in means
            ))
            k_groups = len(means)
            n_total = int(qualifying.shape[0])
            df_b = max(k_groups - 1, 1)
            df_w = max(n_total - k_groups, 1)
            ms_b = ss_between / df_b if df_b > 0 else float("nan")
            ms_w = ss_within / df_w if df_w > 0 else float("nan")
            f_stat = float(ms_b / ms_w) if ms_w and ms_w > 0 else float("nan")
            sensitivity[axis] = {
                "group_mean_sharpe": {k: (float(v) if pd.notna(v) else None) for k, v in means.items()},
                "group_size": {k: int(v) for k, v in sizes.items()},
                "group_std": {k: (float(v) if pd.notna(v) else None) for k, v in stds.items()},
                "f_statistic": f_stat,
            }

    # Best Sharpe / Sortino values
    best_sharpe = float(qualifying["sharpe"].max()) if not qualifying.empty else float("nan")
    best_sortino = float(qualifying["sortino"].max()) if not qualifying.empty else float("nan")
    best_sxsqn = float(qualifying["sharpe_x_sqrtN_ratio"].max()) if not qualifying.empty else float("nan")

    summary = {
        "rng_seed": int(seed),
        "n_combos_run": int(len(combos)),
        "n_combos_skipped_below_min_trades": int(n_skipped_below_min),
        "min_trades_threshold": int(MIN_TRADES_FOR_LEADERBOARD),
        "n_qualifying": int(len(qualifying)),
        "best_sharpe": best_sharpe,
        "best_sortino": best_sortino,
        "best_sharpe_x_sqrtN": best_sxsqn,
        "discretionary_seed": {k: _serialize_param(v) for k, v in DISCRETIONARY_SEED.items()},
        "discretionary_seed_metrics": {
            "n_trades": seed_rank["n_trades"],
            "sharpe": seed_rank["sharpe"],
            "sortino": seed_rank["sortino"],
            "sharpe_x_sqrtN_ratio": seed_rank["sharpe_x_sqrtN_ratio"],
            "rank_sharpe": seed_rank["rank_sharpe"],
            "rank_sortino": seed_rank["rank_sortino"],
            "rank_sharpe_x_sqrtN": seed_rank["rank_sharpe_x_sqrtN"],
        },
        "parameter_sensitivity_anova_on_sharpe": sensitivity,
        "n_errors": int(len(errors_log)),
        "total_wall_clock_sec": float(time.time() - t0),
    }
    with open(out_p / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    if errors_log:
        with open(out_p / "errors_log.json", "w") as f:
            json.dump(errors_log, f, indent=2, default=str)

    if verbose:
        print(f"[t={time.time() - t0:6.1f}s] DONE. Best Sharpe={best_sharpe:.3f} "
              f"(qualifying={len(qualifying)}/{len(combos)}, skipped={n_skipped_below_min})")

    return {
        "results": results,
        "summary": summary,
        "leaderboards": leaderboards,
        "seed_rank": seed_rank,
        "out_dir": str(out_p),
    }


if __name__ == "__main__":
    out = run_sweep()
    print(json.dumps(out["summary"], indent=2, default=str))
