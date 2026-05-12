"""UW-Equivalents — 5 daily features derived from ORATS + 5-minute bar data.

These features are the "Unusual Whales-equivalent" signals computed from
ORATS strikes plus Massive 5-min bars, providing parity with UW-style
order flow / volatility / volume-profile inputs without an external API.

Features (per (symbol, tradeDate)):
  1. `greek_flow`            — sum_K [callDelta_K × (callBuyVol_K − callSellVol_K)
                                       + putDelta_K  × (putBuyVol_K  − putSellVol_K)]
                                — net delta of "directional" option flow.
                                  If buy/sell volumes are unavailable, falls back
                                  to (callVol − putVol) × spot × meanDelta.
  2. `iv_rank`               — rolling rank (252 trading days) of ATM IV.
                                  Range [0, 100]. Higher = current IV is high
                                  relative to its 1-yr distribution.
  3. `interpolated_iv_5d`    — linear interpolation of IV term structure at 5 DTE,
                                  ATM. Uses the two expiries straddling 5 DTE.
  4. `iv_term_curvature`     — second derivative of IV term structure:
                                  IV(DTE_long) − 2*IV(DTE_mid) + IV(DTE_short).
                                  Positive = "smile" in time (gut-wrenching),
                                  negative = "frown" (typical contango).
  5. `vpoc_daily`            — daily Volume Point of Control from 5-min bars:
                                  price (typical price = (H+L+C)/3) with the
                                  highest aggregate volume over the trading day.

Output: 1 row per (symbol, tradeDate) with 5 columns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OUTPUT_COLUMNS: tuple[str, ...] = (
    "greek_flow",
    "iv_rank",
    "interpolated_iv_5d",
    "iv_term_curvature",
    "vpoc_daily",
)


# ---------------------------------------------------------------------------
# Greek flow
# ---------------------------------------------------------------------------
def _greek_flow_for_chain(chain: pd.DataFrame) -> float:
    """Net delta of directional flow across strikes.

    Preferred formula:
        Σ_K  callDelta_K × (callBuyVol_K − callSellVol_K)
           + putDelta_K  × (putBuyVol_K  − putSellVol_K)

    If 'callBuyVol' / 'callSellVol' are not present, fall back to a coarse
    approximation:  Σ_K [callDelta_K × callVol_K + putDelta_K × putVol_K].
    """
    if {"callBuyVol", "callSellVol", "putBuyVol", "putSellVol"}.issubset(chain.columns):
        call_net = chain["callBuyVol"].astype("float64") - chain["callSellVol"].astype("float64")
        put_net = chain["putBuyVol"].astype("float64") - chain["putSellVol"].astype("float64")
        gf = (chain["callDelta"].astype("float64") * call_net
              + chain["putDelta"].astype("float64") * put_net).sum()
    elif {"callVolume", "putVolume"}.issubset(chain.columns):
        gf = (chain["callDelta"].astype("float64") * chain["callVolume"].astype("float64")
              + chain["putDelta"].astype("float64") * chain["putVolume"].astype("float64")).sum()
    else:
        return float("nan")
    return float(gf)


# ---------------------------------------------------------------------------
# ATM IV pickers and term structure
# ---------------------------------------------------------------------------
def _atm_iv_for_expiry(slice_: pd.DataFrame, spot: float) -> float:
    """Pick the IV of the strike closest to spot for one expiry slice.

    Looks for an 'iv' column first; falls back to averaging 'callIv'/'putIv'.
    """
    if slice_.empty:
        return float("nan")
    idx = (slice_["strike"] - spot).abs().idxmin()
    row = slice_.loc[idx]
    if "iv" in slice_.columns and not pd.isna(row.get("iv", np.nan)):
        return float(row["iv"])
    civ = row.get("callIv", np.nan)
    piv = row.get("putIv", np.nan)
    vals = [v for v in (civ, piv) if not pd.isna(v)]
    if not vals:
        return float("nan")
    return float(np.mean(vals))


def _term_structure(chain: pd.DataFrame, trade_date: pd.Timestamp, spot: float) -> pd.DataFrame:
    """Build a DataFrame of (dte, atm_iv) for each expiry in chain, sorted by DTE."""
    work = chain.copy()
    work["expirDate"] = pd.to_datetime(work["expirDate"])
    work["dte"] = (work["expirDate"] - trade_date).dt.days
    work = work[work["dte"] > 0].copy()
    rows = []
    for dte, slc in work.groupby("dte"):
        iv = _atm_iv_for_expiry(slc, spot)
        if not np.isnan(iv):
            rows.append({"dte": int(dte), "iv": float(iv)})
    return pd.DataFrame(rows).sort_values("dte").reset_index(drop=True)


def _interp_iv_at_dte(term: pd.DataFrame, target_dte: int) -> float:
    """Linear-interpolate ATM IV at `target_dte` from the (dte, iv) term structure."""
    if term.empty:
        return float("nan")
    dtes = term["dte"].to_numpy()
    ivs = term["iv"].to_numpy()
    if (dtes == target_dte).any():
        return float(ivs[dtes == target_dte][0])
    if target_dte <= dtes.min():
        return float(ivs[0])
    if target_dte >= dtes.max():
        return float(ivs[-1])
    # Find the two surrounding DTEs.
    i_above = np.searchsorted(dtes, target_dte)
    d0, d1 = dtes[i_above - 1], dtes[i_above]
    i0, i1 = ivs[i_above - 1], ivs[i_above]
    return float(i0 + (i1 - i0) * (target_dte - d0) / (d1 - d0))


def _term_curvature(term: pd.DataFrame) -> float:
    """Second derivative of IV term structure at a representative mid point.

    Uses the SHORTEST, MIDDLE, and LONGEST available DTE points to compute a
    discrete second derivative (assumes equal-ish spacing for sign — the
    magnitude is approximate). If only 2 expiries: returns 0. If 1 or 0:
    returns NaN.
    """
    n = len(term)
    if n < 3:
        return 0.0 if n == 2 else float("nan")
    short = term.iloc[0]
    mid = term.iloc[n // 2]
    longer = term.iloc[-1]
    return float(longer["iv"] - 2.0 * mid["iv"] + short["iv"])


# ---------------------------------------------------------------------------
# VPOC from 5-minute bars
# ---------------------------------------------------------------------------
def vpoc_from_bars(bars_5m: pd.DataFrame, bin_size: float | None = None) -> float:
    """Daily Volume Point of Control from intraday 5-min bars.

    Parameters
    ----------
    bars_5m : DataFrame with columns ['high', 'low', 'close', 'volume'] (open
              optional) — one trading day's bars (caller groups by date).
    bin_size : optional price-bin granularity. If None, uses 0.1% of mean price
               or 0.01, whichever is greater.

    Returns
    -------
    Price (midpoint of the highest-volume bin) — NaN if input is empty.
    """
    if bars_5m.empty:
        return float("nan")
    tp = (bars_5m["high"] + bars_5m["low"] + bars_5m["close"]) / 3.0
    if "volume" not in bars_5m.columns:
        return float(tp.iloc[-1])  # fallback: last typical price
    vol = bars_5m["volume"].astype("float64")
    mean_price = float(tp.mean())
    if bin_size is None:
        bin_size = max(mean_price * 0.001, 0.01)
    bins = np.round(tp / bin_size).astype(int)
    grouped = pd.Series(vol.values, index=bins.values).groupby(level=0).sum()
    if grouped.empty:
        return float("nan")
    poc_bin = grouped.idxmax()
    return float(poc_bin * bin_size)


# ---------------------------------------------------------------------------
# Top-level orchestrator
# ---------------------------------------------------------------------------
def compute_uw_equivalents(
    strikes_df: pd.DataFrame,
    bars_5m: pd.DataFrame | None = None,
    spot_by_date: dict[pd.Timestamp, float] | pd.Series | None = None,
    iv_rank_window: int = 252,
) -> pd.DataFrame:
    """Compute the 5 UW-equivalent features.

    Parameters
    ----------
    strikes_df : ORATS strikes DataFrame with columns
        symbol, tradeDate, expirDate, strike, callDelta, putDelta,
        and (optional) callIv / putIv / iv, callVolume / putVolume,
        callBuyVol / callSellVol / putBuyVol / putSellVol.
    bars_5m : Optional. 5-minute bar DataFrame with DatetimeIndex and columns
              ['symbol','high','low','close','volume']. Used for `vpoc_daily`.
              If omitted, vpoc_daily is NaN.
    spot_by_date : Optional dict / Series mapping tradeDate -> underlying close.
                   If absent, the median strike is used as a coarse fallback.
    iv_rank_window : Rolling window for iv_rank computation in trading days.
                     Default 252 (~1 year).

    Returns
    -------
    DataFrame indexed by (symbol, tradeDate) with the 5 feature columns.
    """
    df = strikes_df.copy()
    df["tradeDate"] = pd.to_datetime(df["tradeDate"])
    df["expirDate"] = pd.to_datetime(df["expirDate"])

    if isinstance(spot_by_date, dict):
        spot_by_date = pd.Series(spot_by_date)
    if spot_by_date is not None:
        spot_by_date = pd.Series(spot_by_date)
        spot_by_date.index = pd.to_datetime(spot_by_date.index)

    # Pre-compute per-(symbol, day) bar groupings if provided.
    if bars_5m is not None:
        bars = bars_5m.copy()
        if not isinstance(bars.index, pd.DatetimeIndex):
            bars.index = pd.to_datetime(bars.index)
        bars["date"] = bars.index.normalize()
    else:
        bars = None

    rows: list[dict] = []
    atm_iv_by_symbol: dict[str, list[tuple[pd.Timestamp, float]]] = {}

    for (sym, td), chain in df.groupby(["symbol", "tradeDate"], sort=True):
        if spot_by_date is not None and td in spot_by_date.index:
            spot = float(spot_by_date.loc[td])
        elif "spot" in chain.columns and chain["spot"].notna().any():
            spot = float(chain["spot"].dropna().iloc[0])
        else:
            spot = float(chain["strike"].median())

        term = _term_structure(chain, td, spot)
        # ATM IV at front-month (smallest DTE).
        atm_iv = term["iv"].iloc[0] if not term.empty else float("nan")
        atm_iv_by_symbol.setdefault(sym, []).append((td, atm_iv))

        f = {
            "greek_flow": _greek_flow_for_chain(chain),
            "iv_rank": float("nan"),  # filled in after rolling pass
            "interpolated_iv_5d": _interp_iv_at_dte(term, 5),
            "iv_term_curvature": _term_curvature(term),
            "vpoc_daily": float("nan"),
            "symbol": sym,
            "tradeDate": td,
        }

        if bars is not None:
            day_bars = bars[(bars.get("symbol", sym) == sym) & (bars["date"] == td)]
            f["vpoc_daily"] = vpoc_from_bars(day_bars)

        rows.append(f)

    if not rows:
        empty = pd.DataFrame(columns=("symbol", "tradeDate", *OUTPUT_COLUMNS))
        return empty.set_index(["symbol", "tradeDate"])

    out = pd.DataFrame(rows).set_index(["symbol", "tradeDate"]).sort_index()

    # --- iv_rank: rolling 252-day rank of atm_iv per symbol.
    for sym, entries in atm_iv_by_symbol.items():
        entries.sort(key=lambda x: x[0])
        dates = [e[0] for e in entries]
        ivs = pd.Series([e[1] for e in entries], index=dates, dtype="float64")
        # Percentile rank within rolling window.
        def _pct_rank(window: np.ndarray) -> float:
            last = window[-1]
            if np.isnan(last):
                return np.nan
            valid = window[~np.isnan(window)]
            if len(valid) < 2:
                return np.nan
            return float((valid <= last).sum() / len(valid)) * 100.0
        ranks = ivs.rolling(window=iv_rank_window, min_periods=2).apply(_pct_rank, raw=True)
        for td, r in ranks.items():
            out.loc[(sym, td), "iv_rank"] = r

    out = out[list(OUTPUT_COLUMNS)]
    for c in OUTPUT_COLUMNS:
        out[c] = out[c].astype("float32")
    return out
