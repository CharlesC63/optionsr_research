"""Regime Tuple v0 — deterministic 3-axis regime classifier.

Implements OptionsR Regime Agent Spec v1.1 §3.1 / §4.4, deterministic
subset only:
    - vol_level      (LOW / MID / HIGH / STRESS) from VIX 252d percentile
    - trajectory     (COMPRESSING / STABLE / EXPANDING) from SPX 20d realized
                     vol, 10d delta, 252d tercile rank
    - trend          (UP / SIDEWAYS / DOWN) from SPX EMA20 vs EMA50 plus
                     5-day EMA20 slope

The HMM ensemble and term_structure axis from the full spec are deliberately
excluded. The Bucket A market gate predicate is derived from the three
deterministic axes only.

Warm-up: the first 252 trading days emit categorical sentinel "WARMUP" and
gate=False until both the percentile window and the trajectory tercile
window have filled.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WARMUP_DAYS = 252

VOL_LEVELS = ("LOW", "MID", "HIGH", "STRESS", "WARMUP")
TRAJECTORIES = ("COMPRESSING", "STABLE", "EXPANDING", "WARMUP")
TRENDS = ("UP", "SIDEWAYS", "DOWN", "WARMUP")


def _rolling_pctile_rank(s: pd.Series, window: int = WARMUP_DAYS) -> pd.Series:
    """Rolling percentile rank of the current value within the trailing
    `window` observations. Result in [0, 1]. NaN until window full.
    """
    def _rank(arr: np.ndarray) -> float:
        cur = arr[-1]
        # strict-less plus 0.5 ties so a value sitting at the bottom of a
        # tied block does not snap to 0.0
        n = arr.size
        less = np.sum(arr < cur)
        equal = np.sum(arr == cur)
        return (less + 0.5 * equal) / n

    return s.rolling(window, min_periods=window).apply(_rank, raw=True)


def _rolling_tercile(s: pd.Series, window: int = WARMUP_DAYS) -> pd.Series:
    """Rolling tercile bin (0, 1, or 2) of the current value within the
    trailing `window` observations. NaN until window full or on NaN input.
    """
    def _bin(arr: np.ndarray) -> float:
        cur = arr[-1]
        if not np.isfinite(cur):
            return np.nan
        q33, q67 = np.nanpercentile(arr, [33.3333333, 66.6666667])
        if cur < q33:
            return 0.0
        if cur < q67:
            return 1.0
        return 2.0

    return s.rolling(window, min_periods=window).apply(_bin, raw=True)


def _classify_vol(p: float) -> str:
    if not np.isfinite(p):
        return "WARMUP"
    if p >= 0.90:
        return "STRESS"
    if p >= 0.60:
        return "HIGH"
    if p >= 0.20:
        return "MID"
    return "LOW"


def _classify_trajectory(t: float) -> str:
    if not np.isfinite(t):
        return "WARMUP"
    if t == 0:
        return "COMPRESSING"
    if t == 1:
        return "STABLE"
    return "EXPANDING"


def _classify_trend(ema_up: bool, slope_up: bool, valid: bool) -> str:
    if not valid:
        return "WARMUP"
    if ema_up and slope_up:
        return "UP"
    if (not ema_up) and (not slope_up):
        return "DOWN"
    return "SIDEWAYS"


def _bucket_a_gate(trend: str, vol_level: str, trajectory: str) -> bool:
    if trend == "UP":
        return True
    if (
        trend == "SIDEWAYS"
        and vol_level in ("LOW", "MID")
        and trajectory in ("STABLE", "COMPRESSING")
    ):
        return True
    return False


def compute_regime_tuple(
    vix_close: pd.Series,
    spx_close: pd.Series,
) -> pd.DataFrame:
    """Compute the 3-axis deterministic regime tuple plus diagnostics.

    Parameters
    ----------
    vix_close : pd.Series
        VIX daily close indexed by date (DatetimeIndex), aligned with
        `spx_close`.
    spx_close : pd.Series
        SPX daily close indexed by date.

    Returns
    -------
    pd.DataFrame indexed by the union date index with columns:
        regime_vol_level, regime_trajectory, regime_trend,
        regime_bucket_a_gate, vix_pctile_252, spx_rv_20d,
        spx_rv_traj_10d, spx_ema_trend_signal
    """
    vix = pd.Series(vix_close).sort_index().astype(float)
    spx = pd.Series(spx_close).sort_index().astype(float)

    # Align on intersection of the two indices.
    idx = vix.index.intersection(spx.index)
    vix = vix.loc[idx]
    spx = spx.loc[idx]

    # ---- Axis 1: vol_level ------------------------------------------------
    vix_pctile_252 = _rolling_pctile_rank(vix, WARMUP_DAYS)

    # ---- Axis 2: trajectory ----------------------------------------------
    log_ret = np.log(spx / spx.shift(1))
    spx_rv_20d = log_ret.rolling(20).std() * np.sqrt(252)
    spx_rv_traj_10d = spx_rv_20d - spx_rv_20d.shift(10)
    tercile = _rolling_tercile(spx_rv_traj_10d, WARMUP_DAYS)

    # ---- Axis 3: trend ---------------------------------------------------
    ema20 = spx.ewm(span=20, adjust=False).mean()
    ema50 = spx.ewm(span=50, adjust=False).mean()
    ema_up = ema20 > ema50
    slope = ema20 - ema20.shift(5)
    slope_up = slope > 0
    ema_trend_signal = (ema20 - ema50) / ema50
    # Trend is valid only once EMA50 has had time to stabilize; the spec
    # treats the 252d warmup as the canonical gating window, so we tag
    # trend WARMUP for the same 252-day prefix.

    n = len(idx)
    warmup_mask = np.arange(n) < WARMUP_DAYS

    vol_labels = [
        "WARMUP" if warmup_mask[i] else _classify_vol(vix_pctile_252.iloc[i])
        for i in range(n)
    ]
    traj_labels = [
        "WARMUP" if warmup_mask[i] else _classify_trajectory(tercile.iloc[i])
        for i in range(n)
    ]
    trend_labels = [
        _classify_trend(
            bool(ema_up.iloc[i]),
            bool(slope_up.iloc[i]),
            valid=(not warmup_mask[i]) and np.isfinite(slope.iloc[i]),
        )
        for i in range(n)
    ]

    gate = [
        _bucket_a_gate(trend_labels[i], vol_labels[i], traj_labels[i])
        for i in range(n)
    ]

    out = pd.DataFrame(
        {
            "regime_vol_level": pd.Categorical(vol_labels, categories=VOL_LEVELS),
            "regime_trajectory": pd.Categorical(traj_labels, categories=TRAJECTORIES),
            "regime_trend": pd.Categorical(trend_labels, categories=TRENDS),
            "regime_bucket_a_gate": gate,
            "vix_pctile_252": vix_pctile_252.values,
            "spx_rv_20d": spx_rv_20d.values,
            "spx_rv_traj_10d": spx_rv_traj_10d.values,
            "spx_ema_trend_signal": ema_trend_signal.values,
        },
        index=idx,
    )
    out.index.name = vix.index.name or "date"
    return out


def broadcast_to_panel(
    regime_df: pd.DataFrame,
    panel_df: pd.DataFrame,
) -> pd.DataFrame:
    """Left-merge regime features onto a (ticker, date) panel.

    Parameters
    ----------
    regime_df : pd.DataFrame
        Output of `compute_regime_tuple` (indexed by date).
    panel_df : pd.DataFrame
        Long-format panel with at least columns `ticker` and `date`.

    Returns
    -------
    pd.DataFrame
        Original panel with the 8 regime columns appended.
    """
    if "date" not in panel_df.columns or "ticker" not in panel_df.columns:
        raise ValueError("panel_df must have 'ticker' and 'date' columns")

    regime_reset = regime_df.reset_index().rename(
        columns={regime_df.index.name or "index": "date"}
    )
    # Some upstream regime indexes may not carry a name; normalize.
    if "date" not in regime_reset.columns:
        regime_reset = regime_reset.rename(columns={regime_reset.columns[0]: "date"})

    # Coerce dtypes for a clean merge.
    panel_dates = pd.to_datetime(panel_df["date"])
    regime_reset["date"] = pd.to_datetime(regime_reset["date"])

    merged = panel_df.assign(date=panel_dates).merge(
        regime_reset, on="date", how="left"
    )
    return merged
