"""Options Positioning Features — 26 features computed per (symbol, tradeDate).

Per `OPTIONS_POSITIONING_FEATURES_SPEC.md` (LOCKED).

Input: ORATS strikes DataFrame with the following columns:
    symbol, tradeDate, expirDate, strike,
    callOpenInterest, putOpenInterest,
    callDelta, putDelta, gamma, vanna, charm,
    spot  (close/underlying price; optional — can be inferred as the strike
           with smallest |callDelta + putDelta - 0|, but better to pass it).

Output: 1 row per (symbol, tradeDate) with 26 feature columns.

Anchor expiry policy (per spec §):
  - WALL features (Groups 1, 2, 4, 5) use the FRONT-MONTH expiry (closest
    expiry ≥ 7 DTE).
  - GEX features (Groups 3, 6) aggregate across ALL expiries up to 90 DTE,
    weighted by 1/sqrt(DTE) (standard dealer-book proxy).

Velocity features (Group 7) are 1-day differences of three of the levels;
they require the function to be called over a multi-day history and computed
chronologically — handled by `compute_options_positioning` which groups
by symbol and uses `.diff()`.

Groups:
  1. Call Wall          (4)
  2. Put Wall           (4)
  3. Zero Gamma         (3)
  4. Max Delta Strike   (3)
  5. Vanna/Charm Walls  (4)
  6. Gamma Profile      (5)
  7. Velocity           (3)
                       ====
                       26 total
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Column constants
# ---------------------------------------------------------------------------
OUTPUT_COLUMNS: tuple[str, ...] = (
    # Group 1: Call wall (4)
    "call_wall_strike", "call_wall_distance_pct", "call_wall_oi", "at_call_wall",
    # Group 2: Put wall (4)
    "put_wall_strike", "put_wall_distance_pct", "put_wall_oi", "at_put_wall",
    # Group 3: Zero gamma (3)
    "zero_gamma_strike", "gamma_flip_distance_pct", "regime_long_gamma",
    # Group 4: Max delta strike (3)
    "max_delta_strike", "max_delta_distance_pct", "at_pin_strike",
    # Group 5: Vanna / Charm walls (4)
    "vanna_wall_strike", "vanna_wall_distance_pct",
    "charm_wall_strike", "charm_wall_distance_pct",
    # Group 6: Gamma profile (5)
    "gamma_concentration_top5_pct", "max_gex_strike",
    "gex_below_spot_5pct", "gex_above_spot_5pct", "gex_skew_strike_weighted",
    # Group 7: Velocity (3)
    "call_wall_strike_change_1d", "zero_gamma_strike_change_1d",
    "max_delta_strike_change_1d",
)


# ---------------------------------------------------------------------------
# Per-strike GEX & helpers
# ---------------------------------------------------------------------------
def _gex_per_strike(df: pd.DataFrame, spot: float) -> pd.Series:
    """Per-strike dealer-net GEX.

    gex_K = gamma[K] × (callOI[K] − putOI[K]) × 100 × spot²

    `df` should already be aggregated to per-strike (sum across expiries with
    appropriate weighting if multi-expiry).
    """
    return (
        df["gamma"].astype("float64")
        * (df["callOpenInterest"] - df["putOpenInterest"]).astype("float64")
        * 100.0
        * (spot * spot)
    )


def _pick_anchor_expiry(chain: pd.DataFrame, trade_date: pd.Timestamp) -> pd.Timestamp | None:
    """Front-month expiry: smallest expirDate with DTE ≥ 7."""
    expiries = pd.to_datetime(chain["expirDate"].unique())
    expiries = sorted(expiries)
    for exp in expiries:
        dte = (exp - trade_date).days
        if dte >= 7:
            return exp
    return None


def _aggregate_for_gex(
    chain: pd.DataFrame, trade_date: pd.Timestamp, max_dte: int = 90
) -> pd.DataFrame:
    """Aggregate strikes across all expiries ≤ max_dte, 1/sqrt(DTE)-weighted.

    Returns a DataFrame with one row per strike with weighted gamma, vanna,
    charm and (unweighted, summed) callOI/putOI.
    """
    work = chain.copy()
    work["dte"] = (pd.to_datetime(work["expirDate"]) - trade_date).dt.days
    work = work[(work["dte"] > 0) & (work["dte"] <= max_dte)].copy()
    if work.empty:
        return work
    work["w"] = 1.0 / np.sqrt(work["dte"].astype("float64"))

    grouped = work.groupby("strike", sort=True).apply(
        lambda g: pd.Series({
            "gamma": float((g["gamma"] * g["w"]).sum() / g["w"].sum()) if g["w"].sum() > 0 else np.nan,
            "vanna": float((g["vanna"] * g["w"]).sum() / g["w"].sum()) if g["w"].sum() > 0 else np.nan,
            "charm": float((g["charm"] * g["w"]).sum() / g["w"].sum()) if g["w"].sum() > 0 else np.nan,
            "callOpenInterest": float(g["callOpenInterest"].sum()),
            "putOpenInterest": float(g["putOpenInterest"].sum()),
        })
    ).reset_index()
    return grouped


def _interp_zero_gamma(strikes: np.ndarray, cum_gex: np.ndarray) -> tuple[float, bool]:
    """Linear interpolation of strike where cumulative GEX crosses zero.

    Returns
    -------
    zero_gamma_strike : float
        Interpolated zero-crossing. NaN if no valid input.
    unbounded : bool
        True if cum_gex never changes sign (monotonic positive or negative).
        Caller can synthesize a defensible value (min_strike − ε / max_strike + ε).
    """
    if len(strikes) == 0 or np.isnan(cum_gex).all():
        return float("nan"), True
    # Mask NaNs.
    valid = ~np.isnan(cum_gex)
    s = strikes[valid]
    g = cum_gex[valid]
    if len(s) < 2:
        return float("nan"), True
    # Look for a sign change.
    sign = np.sign(g)
    # If any zero, it's already at that strike.
    zeros = np.where(sign == 0)[0]
    if len(zeros) > 0:
        return float(s[zeros[0]]), False
    # Look for adjacent (i, i+1) where sign flips.
    flips = np.where(sign[:-1] * sign[1:] < 0)[0]
    if len(flips) == 0:
        # All same sign — unbounded.
        if sign[0] > 0:
            # cumulative GEX always positive → flip strike is below min_strike.
            return float(s.min() - 1e-6), True
        else:
            return float(s.max() + 1e-6), True
    i = flips[0]
    # Linear interp: f(s) = g[i] + (g[i+1]-g[i]) * (s - s[i])/(s[i+1]-s[i])
    # Solve f(s)=0 → s = s[i] - g[i] * (s[i+1]-s[i]) / (g[i+1]-g[i])
    denom = g[i + 1] - g[i]
    if denom == 0:
        return float(s[i]), False
    s_zero = s[i] - g[i] * (s[i + 1] - s[i]) / denom
    return float(s_zero), False


# ---------------------------------------------------------------------------
# Per-(symbol, date) feature computation
# ---------------------------------------------------------------------------
def compute_features_for_date(
    chain: pd.DataFrame,
    trade_date: pd.Timestamp,
    spot: float,
) -> dict[str, float]:
    """Compute the 23 non-velocity features for a single (symbol, tradeDate).

    Velocity features (3) are added by the higher-level
    `compute_options_positioning` function which knows about prior days.

    Parameters
    ----------
    chain : DataFrame with ORATS strike rows for ONE (symbol, tradeDate).
            Must contain columns: strike, expirDate, callOpenInterest,
            putOpenInterest, callDelta, putDelta, gamma, vanna, charm.
    trade_date : timestamp for DTE computation.
    spot : underlying close on `trade_date`.

    Returns dict of feature -> value (NaN if not computable).
    """
    if chain.empty:
        return {c: np.nan for c in OUTPUT_COLUMNS}

    out: dict[str, float] = {c: np.nan for c in OUTPUT_COLUMNS}

    # ----- Anchor expiry slice for walls.
    anchor = _pick_anchor_expiry(chain, trade_date)
    if anchor is not None:
        anchor_slice = chain[pd.to_datetime(chain["expirDate"]) == anchor].copy()
        anchor_slice = anchor_slice.sort_values("strike").reset_index(drop=True)

        # --- Group 1: Call wall.
        calls_above = anchor_slice[(anchor_slice["strike"] > spot)
                                   & (anchor_slice["callOpenInterest"] > 0)]
        if not calls_above.empty:
            idx = calls_above["callOpenInterest"].idxmax()
            k = float(calls_above.loc[idx, "strike"])
            oi = float(calls_above.loc[idx, "callOpenInterest"])
            dist = (k - spot) / spot
            out["call_wall_strike"] = k
            out["call_wall_distance_pct"] = float(dist)
            out["call_wall_oi"] = oi
            out["at_call_wall"] = 1.0 if abs(dist) < 0.005 else 0.0
        else:
            out["at_call_wall"] = 0.0

        # --- Group 2: Put wall.
        puts_below = anchor_slice[(anchor_slice["strike"] < spot)
                                  & (anchor_slice["putOpenInterest"] > 0)]
        if not puts_below.empty:
            idx = puts_below["putOpenInterest"].idxmax()
            k = float(puts_below.loc[idx, "strike"])
            oi = float(puts_below.loc[idx, "putOpenInterest"])
            dist = (k - spot) / spot
            out["put_wall_strike"] = k
            out["put_wall_distance_pct"] = float(dist)
            out["put_wall_oi"] = oi
            out["at_put_wall"] = 1.0 if abs(dist) < 0.005 else 0.0
        else:
            out["at_put_wall"] = 0.0

        # --- Group 4: Max-delta strike (pin).
        a = anchor_slice
        net_delta_dollar = (
            a["callDelta"].astype("float64") * a["callOpenInterest"].astype("float64")
            - a["putDelta"].astype("float64") * a["putOpenInterest"].astype("float64")
        ).abs() * 100.0 * spot
        if net_delta_dollar.notna().any() and net_delta_dollar.max() > 0:
            idx = net_delta_dollar.idxmax()
            k = float(a.loc[idx, "strike"])
            dist = (k - spot) / spot
            out["max_delta_strike"] = k
            out["max_delta_distance_pct"] = float(dist)
            out["at_pin_strike"] = 1.0 if abs(dist) < 0.01 else 0.0
        else:
            out["at_pin_strike"] = 0.0

        # --- Group 5: Vanna / Charm walls.
        vanna_mag = (a["vanna"].astype("float64").abs()
                     * (a["callOpenInterest"] + a["putOpenInterest"]).astype("float64")
                     * 100.0 * spot)
        if vanna_mag.notna().any() and vanna_mag.max() > 0:
            idx = vanna_mag.idxmax()
            k = float(a.loc[idx, "strike"])
            out["vanna_wall_strike"] = k
            out["vanna_wall_distance_pct"] = float((k - spot) / spot)
        charm_mag = (a["charm"].astype("float64").abs()
                     * (a["callOpenInterest"] + a["putOpenInterest"]).astype("float64")
                     * 100.0 * spot)
        if charm_mag.notna().any() and charm_mag.max() > 0:
            idx = charm_mag.idxmax()
            k = float(a.loc[idx, "strike"])
            out["charm_wall_strike"] = k
            out["charm_wall_distance_pct"] = float((k - spot) / spot)

    # ----- GEX (Groups 3 and 6): aggregate across expiries.
    gex_chain = _aggregate_for_gex(chain, trade_date, max_dte=90)
    if not gex_chain.empty:
        gex_chain = gex_chain.sort_values("strike").reset_index(drop=True)
        strikes = gex_chain["strike"].to_numpy(dtype="float64")
        gex = _gex_per_strike(gex_chain, spot).to_numpy(dtype="float64")

        # --- Group 3: Zero gamma.
        cum_gex = np.cumsum(gex)
        zg_strike, unbounded = _interp_zero_gamma(strikes, cum_gex)
        out["zero_gamma_strike"] = zg_strike
        if not np.isnan(zg_strike) and zg_strike != 0:
            out["gamma_flip_distance_pct"] = float((spot - zg_strike) / spot)
            out["regime_long_gamma"] = 1.0 if spot < zg_strike else 0.0
        else:
            out["regime_long_gamma"] = 0.0

        # --- Group 6: Gamma profile.
        abs_gex = np.abs(gex)
        total_abs = abs_gex.sum()
        if total_abs > 0:
            top5 = np.sort(abs_gex)[-5:].sum() if len(abs_gex) >= 5 else abs_gex.sum()
            out["gamma_concentration_top5_pct"] = float(top5 / total_abs)
            out["max_gex_strike"] = float(strikes[np.argmax(abs_gex)])
        # GEX within ±5% of spot.
        lo, hi = spot * 0.95, spot * 1.05
        below_mask = (strikes >= lo) & (strikes <= spot)
        above_mask = (strikes >= spot) & (strikes <= hi)
        out["gex_below_spot_5pct"] = float(gex[below_mask].sum())
        out["gex_above_spot_5pct"] = float(gex[above_mask].sum())
        out["gex_skew_strike_weighted"] = float(
            (gex * (strikes - spot) / spot).sum()
        )

    return out


def compute_options_positioning(
    strikes_df: pd.DataFrame,
    spot_by_date: dict[pd.Timestamp, float] | pd.Series | None = None,
) -> pd.DataFrame:
    """Compute the 26 options-positioning features for each (symbol, tradeDate).

    Parameters
    ----------
    strikes_df : DataFrame containing ORATS strikes rows. Must include columns:
        symbol, tradeDate, expirDate, strike,
        callOpenInterest, putOpenInterest,
        callDelta, putDelta, gamma, vanna, charm.
        Optional: 'spot' (per-row underlying price). If absent, `spot_by_date`
        must supply per-date spots.
    spot_by_date : optional dict or Series mapping tradeDate -> spot. If neither
        a 'spot' column nor this argument is provided, the function will fall
        back to inferring spot as the median strike (rough — for unit tests).

    Returns
    -------
    DataFrame indexed by (symbol, tradeDate) MultiIndex with all 26 columns.
    """
    df = strikes_df.copy()
    df["tradeDate"] = pd.to_datetime(df["tradeDate"])
    df["expirDate"] = pd.to_datetime(df["expirDate"])

    if isinstance(spot_by_date, dict):
        spot_by_date = pd.Series(spot_by_date)
    if spot_by_date is not None:
        spot_by_date = pd.Series(spot_by_date)
        spot_by_date.index = pd.to_datetime(spot_by_date.index)

    rows: list[dict] = []
    for (sym, td), chain in df.groupby(["symbol", "tradeDate"], sort=True):
        if "spot" in chain.columns and chain["spot"].notna().any():
            spot = float(chain["spot"].dropna().iloc[0])
        elif spot_by_date is not None and td in spot_by_date.index:
            spot = float(spot_by_date.loc[td])
        else:
            spot = float(chain["strike"].median())
        features = compute_features_for_date(chain, td, spot)
        features["symbol"] = sym
        features["tradeDate"] = td
        rows.append(features)

    if not rows:
        empty = pd.DataFrame(columns=("symbol", "tradeDate", *OUTPUT_COLUMNS))
        return empty.set_index(["symbol", "tradeDate"])

    out = pd.DataFrame(rows).set_index(["symbol", "tradeDate"]).sort_index()

    # --- Velocity features (Group 7): 1-day diffs within each symbol.
    for symbol, group in out.groupby(level="symbol"):
        out.loc[(symbol, slice(None)), "call_wall_strike_change_1d"] = (
            group["call_wall_strike"].diff().to_numpy()
        )
        out.loc[(symbol, slice(None)), "zero_gamma_strike_change_1d"] = (
            group["zero_gamma_strike"].diff().to_numpy()
        )
        out.loc[(symbol, slice(None)), "max_delta_strike_change_1d"] = (
            group["max_delta_strike"].diff().to_numpy()
        )

    # Re-order columns to the canonical schema.
    out = out[list(OUTPUT_COLUMNS)]

    # Cast all features to float32 (downstream consistency with indicators).
    for c in OUTPUT_COLUMNS:
        out[c] = out[c].astype("float32")
    return out
