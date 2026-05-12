"""EMA Fib Stack — TOS-faithful + tiered restoration.

Per `EMA_FIB_STACK_RESTORATION_SPEC.md` (LOCKED, Option C — tiered).

TOS canonical fib stack is 5 EMAs: [8, 21, 34, 55, 89] (note: NO 13 — fib skips it).
We additionally compute a fast 3-EMA stack [8, 13, 21] mirroring Squeeze Ultra's
internal logic, plus regime-caveat flags encoding the April 1 2026 caveat.

Defects fixed (vs prior port):
- F1: Split 6-EMA mash into FAST_LOOKBACKS + FIB_LOOKBACKS.
- F2: Drop `close > EMA8` requirement (TOS uses pure ordering).
- F3: Drop slope/rising AND-gate (kept as auxiliary research columns).
- F4: Add SPW/SNW warning states (4 TOS states + neutral).
- F5: Expose 5-level `stack_state_full` and 3-level `stack_state_fast`.

Exposes 14 sub-parts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._helpers import ema


FAST_LOOKBACKS = (8, 13, 21)
FIB_LOOKBACKS = (8, 21, 34, 55, 89)
ALL_LOOKBACKS = sorted(set(FAST_LOOKBACKS) | set(FIB_LOOKBACKS))  # [8,13,21,34,55,89]
BREAKOUT_LOOKBACK = 21


def compute(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"].astype(float)

    # Compute all six EMAs once
    emas = {n: ema(close, n) for n in ALL_LOOKBACKS}

    # --- A. Fast stack [8, 13, 21] (3 sub-parts)
    fast_bull = (emas[8] > emas[13]) & (emas[13] > emas[21])
    fast_bear = (emas[8] < emas[13]) & (emas[13] < emas[21])
    stack_state_fast = pd.Series(
        np.select([fast_bull, fast_bear], [1, -1], default=0),
        index=close.index, dtype="int8",
    )

    # --- B. Full fib stack [8, 21, 34, 55, 89] (5 sub-parts)
    # TOS SP/SN/SPW/SNW (lines 21-24)
    sp_full_b = (
        (emas[8] > emas[21]) & (emas[21] > emas[34])
        & (emas[34] > emas[55]) & (emas[55] > emas[89])
    )
    sn_full_b = (
        (emas[8] < emas[21]) & (emas[21] < emas[34])
        & (emas[34] < emas[55]) & (emas[55] < emas[89])
    )
    # NOTE: TOS warning defs check only EMA34>EMA55>EMA89 in slow stack (EMA21 omitted intentionally)
    spw_raw = (emas[8] < emas[21]) & (emas[34] > emas[55]) & (emas[55] > emas[89])
    snw_raw = (emas[8] > emas[21]) & (emas[34] < emas[55]) & (emas[55] < emas[89])

    sp_state = sp_full_b.fillna(False).astype("int8")
    sn_state = sn_full_b.fillna(False).astype("int8")
    # Mask warnings to avoid overlap with full stacks
    spw_state = (spw_raw & ~sp_full_b & ~sn_full_b).fillna(False).astype("int8")
    snw_state = (snw_raw & ~sp_full_b & ~sn_full_b).fillna(False).astype("int8")

    # 5-level consolidated state
    stack_state_full = pd.Series(
        np.select(
            [sp_state == 1, sn_state == 1, spw_state == 1, snw_state == 1],
            [2, -2, 1, -1],
            default=0,
        ),
        index=close.index, dtype="int8",
    )

    # --- C. Continuous proxies (2)
    ema_dispersion_full = ((emas[8] - emas[89]) / close.replace(0.0, np.nan)).astype("float32")

    # Spearman rho of EMA values vs canonical ascending order (longest lookback last)
    # If perfectly bullish (EMA8 high → EMA89 low), the EMA values DEcrease as lookback grows,
    # giving rho = -1 against ascending-by-lookback. Flip sign so bull = +1.
    fib_arr = np.array([emas[n].to_numpy() for n in FIB_LOOKBACKS])  # shape (5, n_bars)
    n_bars = fib_arr.shape[1]
    rank_corr = np.full(n_bars, np.nan)
    canonical_ranks = np.arange(1, 6)
    canonical_centered = canonical_ranks - canonical_ranks.mean()
    canon_denom = np.sqrt((canonical_centered ** 2).sum())
    for i in range(n_bars):
        col = fib_arr[:, i]
        if np.any(np.isnan(col)):
            continue
        # Rank EMAs ascending by value
        order = np.argsort(col)
        ranks = np.empty(5)
        ranks[order] = np.arange(1, 6)
        r_centered = ranks - ranks.mean()
        num = (canonical_centered * r_centered).sum()
        denom = canon_denom * np.sqrt((r_centered ** 2).sum())
        if denom == 0:
            rank_corr[i] = 0
        else:
            # negate so full-bull (EMA8 highest, EMA89 lowest) → +1
            rank_corr[i] = -num / denom
    rank_correlation_full = pd.Series(rank_corr, index=close.index, dtype="float32")

    # --- D. Slope auxiliaries (2)
    fib_diffs = pd.DataFrame({n: emas[n].diff() for n in FIB_LOOKBACKS}, index=close.index)
    all_rising_full = (fib_diffs > 0).all(axis=1).fillna(False).astype("int8")
    all_falling_full = (fib_diffs < 0).all(axis=1).fillna(False).astype("int8")

    # --- E. Regime caveat flags (2)
    recent_high_21 = close.rolling(BREAKOUT_LOOKBACK, min_periods=BREAKOUT_LOOKBACK).max().shift(1)
    breaking_new_high = (close > recent_high_21)
    stack_state_unreliable = (
        breaking_new_high & (stack_state_full != 2)
    ).fillna(False).astype("int8")

    fast_full_disagree = (
        ((stack_state_fast == 1) & (stack_state_full <= 0))
        | ((stack_state_fast == -1) & (stack_state_full >= 0))
    ).astype("int8")

    return pd.DataFrame({
        # A. Fast
        "fast_bull": fast_bull.fillna(False).astype("int8"),
        "fast_bear": fast_bear.fillna(False).astype("int8"),
        "stack_state_fast": stack_state_fast,
        # B. Full fib
        "sp_state": sp_state,
        "sn_state": sn_state,
        "spw_state": spw_state,
        "snw_state": snw_state,
        "stack_state_full": stack_state_full,
        # C. Continuous
        "ema_dispersion_full": ema_dispersion_full,
        "rank_correlation_full": rank_correlation_full,
        # D. Slope auxiliaries
        "all_rising_full": all_rising_full,
        "all_falling_full": all_falling_full,
        # E. Regime caveat
        "stack_state_unreliable": stack_state_unreliable,
        "fast_full_disagree": fast_full_disagree,
    }, index=df.index)


PRIMARY_FEATURES = [
    "fast_bull", "fast_bear", "stack_state_fast",
    "sp_state", "sn_state", "spw_state", "snw_state", "stack_state_full",
    "ema_dispersion_full", "rank_correlation_full",
    "all_rising_full", "all_falling_full",
    "stack_state_unreliable", "fast_full_disagree",
]
