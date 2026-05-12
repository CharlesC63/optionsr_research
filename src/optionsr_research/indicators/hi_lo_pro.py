"""Hi/Lo Pro — TOS-faithful FULL REWRITE.

Per `HI_LO_PRO_RESTORATION_SPEC.md` (LOCKED).

TOS Hi/Lo Pro is a 20-channel stochastic cross detector on a single
`StochasticFull(P1, 3, 3, EMA)`, with K-period and 20 OB/OS thresholds that
auto-switch by aggregation period.

Defects fixed (full rewrite):
- Wrong indicator entirely: prior port had two unrelated stochastics + 5 bands.
- Adds 20 channel cross events (10 OS up + 10 OB down).
- Auto-switches P1 ∈ {50, 55, 100} by freq_regime.
- Exposes major (green) up channels {1, 6, 8} and red down channels {6-10} aggregates.

Exposes 28 sub-parts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._helpers import stochastic_full


# LOCKED threshold tables per spec
HILOPRO_PARAMS = {
    "intraday": {
        "P1": 55,
        "OB": [54, 60, 64, 69, 73, 49, 45, 38, 34, 30],
        "OS": [66, 61, 46, 36, 31, 71, 40, 75, 51, 55],
    },
    "daily": {
        "P1": 100,
        "OB": [47, 58, 62, 64, 70, 45, 43, 38, 35, 31],
        "OS": [66, 62, 54, 46, 40, 69, 36, 75, 48, 52],
    },
    "aboveday": {
        "P1": 50,
        "OB": [59, 54, 64, 70, 75, 47, 43, 39, 34, 29],
        "OS": [72, 61, 51, 25, 30, 66, 36, 75, 40, 56],
    },
}
MAJOR_UP_CHANNELS = {1, 6, 8}
RED_DOWN_CHANNELS = {6, 7, 8, 9, 10}

# Map freq string → regime
_FREQ_REGIME_NUM = {"intraday": 0, "daily": 1, "aboveday": 2}


def _classify_freq(bar_freq: str) -> str:
    bf = bar_freq.lower().strip()
    if bf in {"day", "1d", "d", "daily"}:
        return "daily"
    if bf in {"week", "1w", "w", "weekly", "month", "1mo", "1m_month", "m", "monthly"}:
        return "aboveday"
    return "intraday"


def compute(df: pd.DataFrame, bar_freq: str = "day") -> pd.DataFrame:
    freq_regime = _classify_freq(bar_freq)
    params = HILOPRO_PARAMS[freq_regime]
    P1 = params["P1"]
    OB = params["OB"]
    OS = params["OS"]

    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)

    # Single stochastic full, EMA averaging (TOS averageType=EXPONENTIAL)
    slow_k, slow_d = stochastic_full(
        high, low, close,
        k_period=P1, d_period=3, slowing=3,
        average_type="ema",
    )

    out = {
        "slow_k": slow_k.astype("float32"),
        "slow_d": slow_d.astype("float32"),
        "slow_d_minus_50": (slow_d - 50.0).astype("float32"),
        "p1_used": pd.Series(P1, index=df.index, dtype="int8"),
        "freq_regime": pd.Series(_FREQ_REGIME_NUM[freq_regime], index=df.index, dtype="int8"),
    }

    d_prev = slow_d.shift(1)
    up_signals_sum = pd.Series(0, index=df.index, dtype="int8")
    dn_signals_sum = pd.Series(0, index=df.index, dtype="int8")
    up_major = pd.Series(False, index=df.index)
    dn_red = pd.Series(False, index=df.index)

    for i in range(1, 11):
        os_lvl = OS[i - 1]
        ob_lvl = OB[i - 1]
        up_sig = (d_prev <= os_lvl) & (slow_d > os_lvl)
        dn_sig = (d_prev >= ob_lvl) & (slow_d < ob_lvl)
        up_sig = up_sig.fillna(False)
        dn_sig = dn_sig.fillna(False)
        out[f"up_signal_{i}"] = up_sig.astype("int8")
        out[f"down_signal_{i}"] = dn_sig.astype("int8")
        up_signals_sum = up_signals_sum + up_sig.astype("int8")
        dn_signals_sum = dn_signals_sum + dn_sig.astype("int8")
        if i in MAJOR_UP_CHANNELS:
            up_major = up_major | up_sig
        if i in RED_DOWN_CHANNELS:
            dn_red = dn_red | dn_sig

    out["up_signal_any_major"] = up_major.astype("int8")
    out["down_signal_any_red"] = dn_red.astype("int8")
    out["net_signal"] = (up_signals_sum - dn_signals_sum).astype("int8")

    return pd.DataFrame(out, index=df.index)


PRIMARY_FEATURES = [
    "slow_k", "slow_d", "slow_d_minus_50", "p1_used", "freq_regime",
    *[f"up_signal_{i}" for i in range(1, 11)],
    *[f"down_signal_{i}" for i in range(1, 11)],
    "up_signal_any_major", "down_signal_any_red", "net_signal",
]
