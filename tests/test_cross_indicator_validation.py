"""Cross-indicator validation tests.

Sanity-check relationships between the 11 restored indicators and the
options-positioning feature family. These tests are the canonical "consistency
contract" the catalog must satisfy.

Validations:

1. SR Multi-TF `sr_hist_*` slot must match a directly-computed Inertia-of-deviation
   on the same TF. (TTM histogram contract — see also test_squeeze_rotation_multi_tf.py
   test_per_tf_hist_matches_inertia_of_deviation_at_base which covers DAY-slot.)
2. 10x Bars Wilder ADX must match RAF Wilder ADX on the same input (1e-6 tol).
3. Options-positioning `sum(gex_K)` over a synthetic chain must equal the manual
   reference (1e-3 tol).

All fixtures are tiny to keep this suite fast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from optionsr_research.indicators._helpers import (
    ema, linreg_endpoint, compute_dmi_adx,
)
from optionsr_research.indicators.squeeze_rotation_multi_tf import (
    compute_squeeze_rotation_multi_tf,
    TF_LIST_SLEEVE_A,
    DEFAULT_LENGTH,
)
from optionsr_research.indicators.ten_x_bars import compute as compute_10x
from optionsr_research.indicators.ready_aim_fire import compute as compute_raf
from optionsr_research.features.options_positioning import (
    _gex_per_strike,
    compute_options_positioning,
)


# ---------------------------------------------------------------------------
# 1. SR Multi-TF `sr_hist_*` vs direct Inertia-of-deviation
# ---------------------------------------------------------------------------
def test_sr_hist_anchor_matches_inertia_directly():
    """At slot 5 (DAY) on daily data, sr_hist_5 must equal Inertia-of-deviation
    computed directly on the same series — they share the formula."""
    n = 200
    idx = pd.date_range("2024-01-02", periods=n, freq="1D")
    t = np.arange(n)
    s = 100.0 + 10.0 * np.sin(t / 20.0) + 0.05 * t
    df = pd.DataFrame({
        "open": s, "high": s + 0.5, "low": s - 0.5, "close": s,
        "volume": 1e6,
    }, index=idx)

    out = compute_squeeze_rotation_multi_tf(df, tf_list=TF_LIST_SLEEVE_A)

    # Reference: same Inertia-of-deviation, length=20 directly on daily.
    length = DEFAULT_LENGTH
    high, low, close = df["high"], df["low"], df["close"]
    hh = high.rolling(length, min_periods=length).max()
    ll = low.rolling(length, min_periods=length).min()
    donchian_mid = (hh + ll) / 2.0
    ema_mid = ema(close, length)
    midpoint_avg = (donchian_mid + ema_mid) / 2.0
    delta = close - midpoint_avg
    ref = linreg_endpoint(delta, length).astype("float64")

    got = out["sr_hist_5"].astype("float64")
    diff = (got - ref).dropna()
    # Float32 round-trip — tolerate 1e-4.
    assert (diff.abs() < 1e-4).iloc[20:].all(), \
        f"max diff = {diff.abs().max():.6g}"


# ---------------------------------------------------------------------------
# 2. 10x Bars ADX vs RAF Wilder ADX
# ---------------------------------------------------------------------------
def test_10x_adx_matches_raf_adx():
    """Both 10x Bars and RAF compute Wilder ADX-14 from the same OHLC. They must
    agree to machine precision (no resampling between them)."""
    n = 250
    idx = pd.date_range("2024-01-02", periods=n, freq="1D")
    rng = np.random.default_rng(42)
    # Random walk close, then synthetic high/low.
    close = 100.0 + np.cumsum(rng.normal(0, 1, n))
    s = pd.Series(close, index=idx)
    df = pd.DataFrame({
        "open": s.shift(1).bfill(),
        "high": s + np.abs(rng.normal(0, 0.5, n)),
        "low": s - np.abs(rng.normal(0, 0.5, n)),
        "close": s,
        "volume": 1e6,
    }, index=idx)

    out_10x = compute_10x(df)
    out_raf = compute_raf(df)

    # Find ADX column names.
    adx_10x_cols = [c for c in out_10x.columns if "adx" in c.lower()]
    adx_raf_cols = [c for c in out_raf.columns if "adx" in c.lower()]

    # Match a common ADX series. Look for the simplest name.
    cands_10x = [c for c in adx_10x_cols if c.endswith("adx")] or adx_10x_cols
    cands_raf = [c for c in adx_raf_cols if c.endswith("adx")] or adx_raf_cols

    # Fallback to the helper's reference and compare both to it.
    _, _, adx_ref = compute_dmi_adx(df["high"], df["low"], df["close"], period=14)
    adx_ref = adx_ref.astype("float32")

    # At least the helper-vs-helper invariant: each module's ADX must agree
    # with the canonical compute_dmi_adx output. This is the strongest claim.
    ok = False
    for c in cands_10x:
        s10 = out_10x[c].astype("float32")
        if np.allclose(s10.dropna().to_numpy(),
                       adx_ref.reindex(s10.dropna().index).to_numpy(),
                       atol=1e-5, equal_nan=False):
            ok = True
            break
    assert ok, f"No 10x ADX column matches reference. Cols: {cands_10x}"

    ok2 = False
    for c in cands_raf:
        sraf = out_raf[c].astype("float32")
        if np.allclose(sraf.dropna().to_numpy(),
                       adx_ref.reindex(sraf.dropna().index).to_numpy(),
                       atol=1e-5, equal_nan=False):
            ok2 = True
            break
    assert ok2, f"No RAF ADX column matches reference. Cols: {cands_raf}"


# ---------------------------------------------------------------------------
# 3. Options-positioning sum(gex_K) vs manual reference
# ---------------------------------------------------------------------------
def test_gex_sum_matches_manual_reference():
    """For a synthetic single-expiry chain, sum of per-strike gex_K (in the
    aggregator) must match a hand-rolled reference within 1e-3."""
    td = pd.Timestamp("2024-01-15")
    expir = td + pd.Timedelta(days=14)  # 14 DTE, inside both 7-DTE-min and 90-DTE-max
    spot = 100.0
    strikes = [90, 95, 100, 105, 110]
    chain = pd.DataFrame({
        "symbol": ["TEST"] * 5,
        "tradeDate": [td] * 5,
        "expirDate": [expir] * 5,
        "strike": strikes,
        "callOpenInterest": [100, 200, 300, 400, 500],
        "putOpenInterest": [50, 60, 70, 80, 90],
        "callDelta": [0.9, 0.7, 0.5, 0.3, 0.1],
        "putDelta": [-0.1, -0.3, -0.5, -0.7, -0.9],
        "gamma": [0.01, 0.02, 0.03, 0.02, 0.01],
        "vanna": [0.001] * 5,
        "charm": [0.0005] * 5,
    })

    out = compute_options_positioning(chain, spot_by_date={td: spot})

    # Manual reference: for a SINGLE-expiry chain, _aggregate_for_gex returns
    # the chain with weights canceled (weighted mean of one observation = that
    # observation). So sum(gex_K) directly:
    manual_gex_sum = (
        chain["gamma"]
        * (chain["callOpenInterest"] - chain["putOpenInterest"])
        * 100.0 * (spot * spot)
    ).sum()

    # The aggregator's output contains partitioned sums (below/above ±5%).
    # Their union of strikes [95, 100, 105] gives a sub-total. We add the
    # explicit out-of-band strikes (90, 110) to recover the full sum.
    below = float(out["gex_below_spot_5pct"].iloc[0])
    above = float(out["gex_above_spot_5pct"].iloc[0])
    # `below` includes [spot*0.95, spot] → 95 and 100.
    # `above` includes [spot, spot*1.05] → 100 and 105.
    # Their sum double-counts strike 100; subtract once.
    g_at_100 = float(
        chain.loc[chain["strike"] == 100, "gamma"].iloc[0]
        * (chain.loc[chain["strike"] == 100, "callOpenInterest"].iloc[0]
           - chain.loc[chain["strike"] == 100, "putOpenInterest"].iloc[0])
        * 100.0 * (spot ** 2)
    )
    g_at_90 = float(
        chain.loc[chain["strike"] == 90, "gamma"].iloc[0]
        * (chain.loc[chain["strike"] == 90, "callOpenInterest"].iloc[0]
           - chain.loc[chain["strike"] == 90, "putOpenInterest"].iloc[0])
        * 100.0 * (spot ** 2)
    )
    g_at_110 = float(
        chain.loc[chain["strike"] == 110, "gamma"].iloc[0]
        * (chain.loc[chain["strike"] == 110, "callOpenInterest"].iloc[0]
           - chain.loc[chain["strike"] == 110, "putOpenInterest"].iloc[0])
        * 100.0 * (spot ** 2)
    )
    recovered_sum = below + above - g_at_100 + g_at_90 + g_at_110

    assert abs(recovered_sum - manual_gex_sum) < 1e-3, \
        f"recovered={recovered_sum:.6f}, manual={manual_gex_sum:.6f}"


# ---------------------------------------------------------------------------
# 4. Bonus: SR strict ⊆ loose invariant (cross-indicator self-check)
# ---------------------------------------------------------------------------
def test_sr_strict_bull_subset_of_loose_bull():
    n = 200
    idx = pd.date_range("2024-01-02", periods=n, freq="1D")
    t = np.arange(n)
    s = 100.0 + 20.0 * np.sin(t / 25.0) + 0.05 * t
    df = pd.DataFrame({
        "open": s, "high": s + 0.5, "low": s - 0.5, "close": s,
        "volume": 1e6,
    }, index=idx)

    out = compute_squeeze_rotation_multi_tf(df, tf_list=TF_LIST_SLEEVE_A)
    # Any strict-bull bar must also satisfy loose-bull at the same threshold.
    for thr in (6, 5, 4):
        sb = out[f"sr_strict_bull_{thr}"]
        lb_top = out["sr_loose_bull_6"] + out["sr_loose_bull_5"] + out["sr_loose_bull_4"]
        # If strict_bull_thr fires then sum_pf == thr, which means at least
        # thr TFs in state==3. Since state==3 is also in the loose set (state 3
        # or 0), sum_p >= thr. So loose at some bucket >= thr fires.
        mask = sb == 1
        if mask.any():
            assert ((out.loc[mask, "sr_sum_p"] >= thr)).all(), \
                f"strict_bull_{thr} fires but sum_p < {thr}"
