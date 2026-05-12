"""Pilot 4 exit policies (per BUCKET_A_LOCKED_SPEC_2026_05_12.md sweep dimension #4).

Four exit policies — each returns (exit_idx, exit_reason) where exit_idx is the
positional index (>0) within the per-ticker forward bar window, and exit_reason
is one of {policy, stop, time, none}.

Shared hard stop / time stop (locked):
  - Stop: 2 consecutive daily closes <= entry_close - 2.0 * ATR_entry
  - Time stop: 30 trading days after entry; exit at the time-stop day close
  - If price triggers policy or stop, use that bar; otherwise hit time stop.

The forward bar arrays passed in are 1..30 (one row per forward bar) — caller
slices df_bars[entry_idx+1 : entry_idx+TIME_STOP_DAYS+1].
"""
from __future__ import annotations

import numpy as np
from typing import Callable

STOP_ATR_MULT = 2.0
STOP_CLOSE_DAYS = 2
TIME_STOP_DAYS = 30


def _hard_stop_check(close_arr: np.ndarray, stop_lvl: float, k: int, below_run: int) -> tuple[int, bool]:
    """Returns (new_below_run, stop_triggered_this_bar)."""
    if close_arr[k] <= stop_lvl:
        below_run += 1
        if below_run >= STOP_CLOSE_DAYS:
            return below_run, True
    else:
        below_run = 0
    return below_run, False


def exit_atr3_touch(
    entry_close: float,
    atr: float,
    high_arr: np.ndarray,
    close_arr: np.ndarray,
    *,
    extra: dict | None = None,
) -> tuple[int | None, str]:
    """Locked baseline. Policy = first bar with high >= entry + 3 * ATR."""
    tp = entry_close + 3.0 * atr
    stop_lvl = entry_close - STOP_ATR_MULT * atr
    n = len(high_arr)
    below_run = 0
    horizon = min(n, TIME_STOP_DAYS)
    for k in range(horizon):
        if high_arr[k] >= tp:
            return k, "policy"
        below_run, stopped = _hard_stop_check(close_arr, stop_lvl, k, below_run)
        if stopped:
            return k, "stop"
    if horizon > 0:
        return horizon - 1, "time"
    return None, "none"


def exit_trailing(
    entry_close: float,
    atr: float,
    high_arr: np.ndarray,
    close_arr: np.ndarray,
    *,
    extra: dict | None = None,
) -> tuple[int | None, str]:
    """Trailing stop: activate after one close >= entry + 1.5*ATR. Once activated,
    track highest_close_since_entry and exit on first close <=
    highest_close_since_entry - 1.5 * ATR.
    """
    activation_level = entry_close + 1.5 * atr
    stop_lvl = entry_close - STOP_ATR_MULT * atr
    n = len(high_arr)
    below_run = 0
    activated = False
    highest_close = entry_close
    horizon = min(n, TIME_STOP_DAYS)
    for k in range(horizon):
        c = close_arr[k]
        # Hard stop check first (close-based) — uses 2-consecutive-close rule
        below_run, stopped = _hard_stop_check(close_arr, stop_lvl, k, below_run)
        if stopped:
            return k, "stop"
        # Activation
        if not activated and c >= activation_level:
            activated = True
            highest_close = c
        elif activated:
            if c > highest_close:
                highest_close = c
            trailing_lvl = highest_close - 1.5 * atr
            if c <= trailing_lvl:
                return k, "policy"
    if horizon > 0:
        return horizon - 1, "time"
    return None, "none"


def exit_ema_cross(
    entry_close: float,
    atr: float,
    high_arr: np.ndarray,
    close_arr: np.ndarray,
    *,
    extra: dict | None = None,
) -> tuple[int | None, str]:
    """Exit on close < ema_21 after first close >= entry + 1.0 ATR. Needs
    `extra["ema21_arr"]` = forward bars' ema_21 series (length n).
    """
    if extra is None or "ema21_arr" not in extra:
        raise ValueError("ema_cross requires extra['ema21_arr']")
    ema21 = extra["ema21_arr"]
    activation_level = entry_close + 1.0 * atr
    stop_lvl = entry_close - STOP_ATR_MULT * atr
    n = len(high_arr)
    below_run = 0
    activated = False
    horizon = min(n, TIME_STOP_DAYS)
    for k in range(horizon):
        c = close_arr[k]
        below_run, stopped = _hard_stop_check(close_arr, stop_lvl, k, below_run)
        if stopped:
            return k, "stop"
        if not activated and c >= activation_level:
            activated = True
        elif activated:
            if c < ema21[k]:
                return k, "policy"
    if horizon > 0:
        return horizon - 1, "time"
    return None, "none"


def exit_squeeze_ultra(
    entry_close: float,
    atr: float,
    high_arr: np.ndarray,
    close_arr: np.ndarray,
    *,
    extra: dict | None = None,
) -> tuple[int | None, str]:
    """Exit on first squeeze fire (squeeze_type transitions to 0) OR histogram
    color flips to {1, 2}. Needs extras: squeeze_type_arr, hist_color_arr.
    """
    if extra is None or "squeeze_type_arr" not in extra or "hist_color_arr" not in extra:
        raise ValueError("squeeze_ultra_exit requires extras squeeze_type_arr and hist_color_arr")
    sqz = extra["squeeze_type_arr"]
    hist = extra["hist_color_arr"]
    stop_lvl = entry_close - STOP_ATR_MULT * atr
    n = len(high_arr)
    below_run = 0
    horizon = min(n, TIME_STOP_DAYS)
    for k in range(horizon):
        below_run, stopped = _hard_stop_check(close_arr, stop_lvl, k, below_run)
        if stopped:
            return k, "stop"
        if int(sqz[k]) == 0:
            return k, "policy"
        if int(hist[k]) in (1, 2):
            return k, "policy"
    if horizon > 0:
        return horizon - 1, "time"
    return None, "none"


EXIT_POLICIES: dict[str, Callable] = {
    "atr3_touch": exit_atr3_touch,
    "trailing": exit_trailing,
    "ema_cross": exit_ema_cross,
    "squeeze_ultra_exit": exit_squeeze_ultra,
}


def policy_extras(policy: str) -> list[str]:
    """List of extra arrays this policy requires from the bars frame."""
    if policy == "ema_cross":
        return ["b3__ema_21"]
    if policy == "squeeze_ultra_exit":
        return ["sqz_u__squeeze_type", "sqz_u__momentum_color"]
    return []
