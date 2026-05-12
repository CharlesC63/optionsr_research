"""Ready Aim Fire Pro (TOS-faithful restoration).

Per `RAF_RESTORATION_SPEC.md` (LOCKED 2026-05-11):
- R1: Stochastic returns FullK (first plot), NOT FullD.
- R2: Expose hhsig (ADX 2-bar accel) and hh_down (savgstate-conflict bear flag); add hh_up extension.
- R3: SC crossing symmetric inequalities.
- R4: Fisher transform uses atanh_term WITHOUT 0.5 multiplier; smoothing via ewm(alpha=0.5).
- R5: MajorBuy/Sell fires on slope-sign change (trough/peak), NOT on threshold.

Exposes 22 sub-parts total (17 primary + 2 state + 2 fisher auxiliary + 1 derived).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._helpers import (
    atr, compute_dmi_adx, stochastic_full, tema,
)


PRO_LENGTH = 28
OVERBOUGHT_OVERSOLD = 1.2
EPS = 1e-9


def _stoch_normalized(high, low, close, k, slowing):
    """k1v / k2v / k3v: FullK normalized to [-1, +1].

    TOS: Max(-100, Min(100, FullK)) - 50) / 50.01
    Clip is cosmetic (FullK is bounded 0..100).
    """
    full_k, _ = stochastic_full(
        high, low, close,
        k_period=k, d_period=10, slowing=slowing,
        average_type="ema",
    )
    return (full_k.clip(lower=0, upper=100) - 50.0) / 50.01


def _sc_accumulator(k1v: pd.Series, k2v: pd.Series) -> tuple[pd.Series, pd.Series]:
    """TOS SC compound accumulator.

    Two regimes (k2v > 0 vs not). Per-regime SC accumulates count_chg,
    clamped to non-positive when in OB regime (k2v > 0) and non-negative otherwise.

    Returns (sc_series, count_chg_series).
    """
    k1_prev = k1v.shift(1)
    k2_prev = k2v.shift(1)

    # OB regime (k2v > 0): -1 on bearish stoch cross (k1 falls below k2)
    sell_cross = (k1_prev > k2_prev) & (k1v <= k2v) & (k2_prev > 0) & (k2v > 0)
    # OS regime (k2v <= 0): +1 on bullish stoch cross (k1 rises above k2)
    buy_cross = (k1_prev < k2_prev) & (k1v >= k2v) & (k2_prev <= 0) & ~(k2v > 0)

    count_chg = pd.Series(0, index=k1v.index, dtype="int8")
    count_chg = count_chg.where(~sell_cross, -1)
    count_chg = count_chg.where(~buy_cross, 1)

    # Stateful accumulator (loop over rows for clarity; n is typically small per chart).
    sc_vals = np.zeros(len(k1v), dtype=np.int32)
    in_ob_arr = (k2v > 0).fillna(False).to_numpy()
    cc_arr = count_chg.to_numpy().astype(np.int32)
    sc_prev = 0
    for i in range(len(sc_vals)):
        if in_ob_arr[i]:
            # min(0, sc_prev) + cc, then keep clamp behavior
            sc_now = min(0, sc_prev) + cc_arr[i]
        else:
            sc_now = max(0, sc_prev) + cc_arr[i]
        sc_vals[i] = sc_now
        sc_prev = sc_now
    sc = pd.Series(sc_vals, index=k1v.index, dtype="int32")
    return sc, count_chg


def _fisher_transform(x: pd.Series) -> pd.Series:
    """TOS f3 recursion: f3[i] = 0.5 * (atanh_term[i] + f3[i-1]).

    atanh_term = log((1 + x) / (1 - x)) — note this is 2 * arctanh(x), NOT arctanh alone.
    Multiplier of 0.5 lives in the ewm, not in the input (R4 fix).
    """
    clipped = x.clip(lower=-1.0 + EPS, upper=1.0 - EPS)
    atanh_term = np.log((1.0 + clipped) / (1.0 - clipped))
    # NaN-skip recursion: ewm with alpha=0.5 on atanh_term gives exactly f3[i] = 0.5*atanh + 0.5*f3[-1]
    return atanh_term.ewm(alpha=0.5, adjust=False).mean()


def compute(df: pd.DataFrame, pro_length: int = PRO_LENGTH) -> pd.DataFrame:
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)

    # --- A. Stochastic family (R1 fix: read FullK, not FullD)
    k1 = _stoch_normalized(high, low, close, k=5, slowing=3)
    k2 = _stoch_normalized(high, low, close, k=8, slowing=5)
    k3 = _stoch_normalized(high, low, close, k=17, slowing=5)
    k2_regime = pd.Series(np.where(k2 > 0, 1, -1), index=close.index, dtype="int8")

    # --- B. SC accumulator (R3 fix: symmetric inequalities)
    sc, count_chg = _sc_accumulator(k1, k2)
    sc_regime_change = (k2_regime != k2_regime.shift(1)).fillna(False).astype("int8")

    # --- C. TEMA band & state
    tavg = tema(close, pro_length)
    # TOS: savg = GetValue(tavg, Floor(ProLength/2)) — pulls value from `Floor(ProLength/2)` bars ago
    savg = tavg.shift(pro_length // 2)
    matr = 0.5 * atr(high, low, close, 10)
    cond_up = low > (savg + matr)
    cond_dn = high < (savg - matr)
    tema_state = pd.Series(
        np.select([cond_up, cond_dn], [1, -1], default=0),
        index=close.index, dtype="int8",
    )
    tema_distance = ((close - savg) / matr.replace(0.0, np.nan)).astype("float32")
    matr_value = matr.astype("float32")

    # --- D. ADX accel (R2 fix)
    _, _, adx_val = compute_dmi_adx(high, low, close, period=14)
    adx_now = adx_val
    adx_prev = adx_val.shift(1)
    adx_prev2 = adx_val.shift(2)
    # hhsig fires on bar where ADX rises today AND was NOT rising yesterday.
    adx_rising_now = adx_now > adx_prev
    adx_was_not_rising = adx_prev <= adx_prev2
    hhsig = (adx_rising_now & adx_was_not_rising).fillna(False).astype("int8")
    hh_down = (hhsig.astype(bool) & (tema_state == -1)).astype("int8")
    hh_up = (hhsig.astype(bool) & (tema_state == 1)).astype("int8")  # research extension

    # --- E. Fisher transform + slope-sign-change MajorBuy/Sell (R4, R5)
    fisher = _fisher_transform(k3).astype("float32")
    slope_now = np.sign(fisher - fisher.shift(1))
    slope_prev = np.sign(fisher.shift(1) - fisher.shift(2))
    major_buy_event = (slope_now > slope_prev).fillna(False).astype("int8")
    major_sell_event = (slope_now < slope_prev).fillna(False).astype("int8")
    major_buy_value = pd.Series(
        np.where(major_buy_event == 1, fisher.shift(1), np.nan),
        index=close.index, dtype="float32",
    )
    major_sell_value = pd.Series(
        np.where(major_sell_event == 1, fisher.shift(1), np.nan),
        index=close.index, dtype="float32",
    )

    # --- F. Fisher extremes (auxiliary)
    fisher_extreme_overbought = (fisher >= OVERBOUGHT_OVERSOLD).astype("int8")
    fisher_extreme_oversold = (fisher <= -OVERBOUGHT_OVERSOLD).astype("int8")

    # --- G. Derived state machine — signed READY/AIM/FIRE intensity.
    # AIM when |SC| > 1, READY when |SC| == 1, FIRE on major event same bar.
    state = pd.Series(0, index=close.index, dtype="int8")
    state = state.where(sc < 2, 2)
    state = state.where(sc > -2, -2)
    state = state.where(~((sc == 1)), 1)
    state = state.where(~((sc == -1)), -1)
    # Boost to FIRE (±3) on major events
    state = state.where(~(major_buy_event.astype(bool)), 3)
    state = state.where(~(major_sell_event.astype(bool)), -3)
    abs_state = state.abs().astype("int8")

    return pd.DataFrame({
        # A. Stoch
        "stoch_fast": k1.astype("float32"),
        "stoch_med": k2.astype("float32"),
        "stoch_slow": k3.astype("float32"),
        "k2_regime": k2_regime,
        # B. SC
        "sc_value": sc,
        "sc_count_chg": count_chg,
        "sc_regime_change": sc_regime_change,
        # C. TEMA
        "tema_state": tema_state,
        "tema_distance": tema_distance,
        "matr_value": matr_value,
        # D. ADX
        "adx_value": adx_val.astype("float32"),
        "hhsig": hhsig,
        "hh_down": hh_down,
        "hh_up": hh_up,
        # E. Fisher / Major
        "fisher": fisher,
        "major_buy_event": major_buy_event,
        "major_sell_event": major_sell_event,
        "major_buy_value": major_buy_value,
        "major_sell_value": major_sell_value,
        # F. Fisher extremes
        "fisher_extreme_overbought": fisher_extreme_overbought,
        "fisher_extreme_oversold": fisher_extreme_oversold,
        # G. Derived state
        "state": state,
        "abs_state": abs_state,
    }, index=df.index)


# 22 features per spec (17 primary + 2 state + 2 fisher aux + 1 derived)
PRIMARY_FEATURES = [
    "stoch_fast", "stoch_med", "stoch_slow", "k2_regime",
    "sc_value", "sc_count_chg", "sc_regime_change",
    "tema_state", "tema_distance", "matr_value",
    "adx_value", "hhsig", "hh_down", "hh_up",
    "fisher", "major_buy_event", "major_sell_event",
    "major_buy_value", "major_sell_value",
    "fisher_extreme_overbought", "fisher_extreme_oversold",
    "state", "abs_state",
]
