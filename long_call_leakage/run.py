"""Long-Call P/L Leakage Decomposition (Bucket A LOCKED spec).

Inputs:
  /home/user/workspace/optionsr_research/locked_spec_backtest_2026_05_12/
      backtest1_directional.parquet
      backtest2_long_call.parquet
  ORATS chains via /home/user/workspace/orats_adapter/dispatcher.py

For each of the 382 long-call trades we re-fetch the chain at entry_date and
exit_date and extract: entry_iv, exit_iv, entry/exit greeks (delta, gamma,
theta, vega). We then decompose actual P/L into:

  delta_pnl_estimated   = (exit_underlying - entry_underlying) * entry_delta * 100
  theta_decay_estimated = entry_premium * (1 - sqrt((DTE - hold_days)/DTE)) * 100
  iv_change             = exit_iv - entry_iv
  vega_pnl_estimated    = iv_change * entry_vega * 100   (vega is per 1.00 IV unit)
  residual              = actual_pnl_dollar - delta_pnl_estimated
                          -- the gamma + theta + vega + slippage bucket

NOTE: backtest2_long_call.parquet's `pnl` and `return_on_premium` are quoted per
contract WITHOUT the 100 multiplier (pnl = exit_mid - entry_mid in premium
points). For comparability with delta_pnl we standardise everything to dollar
P/L per 1 contract by multiplying by 100. ROP (= pnl/entry_premium) is unit-free
and used unchanged for Sharpe.

Sharpe convention (locked):
  (mean_rop / std_rop(ddof=0)) * sqrt(252 / mean_hold_days)
"""
from __future__ import annotations

import json
import math
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/user/workspace/orats_adapter")
from dispatcher import get_chain  # noqa: E402

ROOT_BT = Path("/home/user/workspace/optionsr_research/locked_spec_backtest_2026_05_12")
OUT_DIR = Path("/home/user/workspace/optionsr_research/long_call_leakage")
OUT_DIR.mkdir(parents=True, exist_ok=True)

LOG = OUT_DIR / "run.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(LOG, mode="w"), logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("long_call_leakage")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _lookup_chain_row(chain: pd.DataFrame, strike: float, expir: pd.Timestamp) -> pd.Series | None:
    if chain is None or chain.empty:
        return None
    expir = pd.Timestamp(expir).normalize()
    sub = chain[(chain["strike"] == strike) &
                (pd.to_datetime(chain["expirDate"]).dt.normalize() == expir)]
    if sub.empty:
        return None
    return sub.iloc[0]


def _sharpe(rop: pd.Series, hold_days: pd.Series) -> float:
    rop = rop.dropna()
    if len(rop) < 2:
        return float("nan")
    sd = float(rop.std(ddof=0))
    if sd <= 0:
        return float("nan")
    mh = float(hold_days.mean()) if len(hold_days) > 0 else float("nan")
    if not np.isfinite(mh) or mh <= 0:
        return float("nan")
    return (float(rop.mean()) / sd) * math.sqrt(252.0 / max(mh, 1.0))


# ---------------------------------------------------------------------------
# Task 1 — decomposition
# ---------------------------------------------------------------------------
def build_decomposition() -> pd.DataFrame:
    bt2 = pd.read_parquet(ROOT_BT / "backtest2_long_call.parquet")
    log.info("Loaded backtest2: %d trades", len(bt2))

    rows = []
    n_no_entry = 0
    n_no_exit = 0
    for i, r in bt2.iterrows():
        ticker = r["ticker"]
        entry_dt = pd.Timestamp(r["entry_date"])
        exit_dt = pd.Timestamp(r["exit_date"])
        strike = float(r["strike"])
        expir = pd.Timestamp(r["expir"])

        chain_e = get_chain(ticker, entry_dt)
        chain_x = get_chain(ticker, exit_dt)

        entry_iv = entry_gamma = entry_theta = entry_vega = np.nan
        if chain_e is not None and len(chain_e) > 0:
            row_e = _lookup_chain_row(chain_e, strike, expir)
            if row_e is not None:
                entry_iv = float(row_e.get("callMidIv", np.nan))
                entry_gamma = float(row_e.get("gamma", np.nan))
                entry_theta = float(row_e.get("theta", np.nan))
                entry_vega = float(row_e.get("vega", np.nan))
            else:
                n_no_entry += 1
        else:
            n_no_entry += 1

        exit_iv = exit_gamma = exit_theta = exit_vega = np.nan
        exit_delta = np.nan
        if chain_x is not None and len(chain_x) > 0:
            row_x = _lookup_chain_row(chain_x, strike, expir)
            if row_x is not None:
                exit_iv = float(row_x.get("callMidIv", np.nan))
                exit_gamma = float(row_x.get("gamma", np.nan))
                exit_theta = float(row_x.get("theta", np.nan))
                exit_vega = float(row_x.get("vega", np.nan))
                exit_delta = float(row_x.get("delta", np.nan))
            else:
                n_no_exit += 1
        else:
            n_no_exit += 1

        entry_premium = float(r["entry_premium"])
        exit_premium = float(r["exit_premium"])
        entry_delta = float(r["delta_at_entry"])
        dte = float(r["dte_at_entry"])
        hold_days = float(r["hold_days"])

        # All dollar P/L per 1 contract (multiply premium points by 100)
        actual_pnl_dollar = (exit_premium - entry_premium) * 100.0
        delta_pnl_dollar = (float(r["exit_close"]) - float(r["entry_close"])) * entry_delta * 100.0

        # rough theta decay charge (theta-as-time-square-root)
        denom = max(dte, 1.0)
        time_frac = max(0.0, min(1.0, (dte - hold_days) / denom))
        theta_decay_dollar = entry_premium * (1.0 - math.sqrt(time_frac)) * 100.0

        # iv change & vega P/L attribution (vega ≈ d_price / d_iv where iv is in decimals)
        iv_change = exit_iv - entry_iv if (np.isfinite(entry_iv) and np.isfinite(exit_iv)) else np.nan
        # ORATS' vega is dPrice / d(σ in 1.00 units). For a 0.05 vol move, P/L = vega*0.05*100.
        vega_pnl_dollar = (iv_change * entry_vega * 100.0) if (np.isfinite(iv_change) and np.isfinite(entry_vega)) else np.nan

        residual_dollar = actual_pnl_dollar - delta_pnl_dollar

        rows.append({
            "ticker": ticker,
            "entry_date": entry_dt,
            "exit_date": exit_dt,
            "entry_close": r["entry_close"],
            "exit_close": r["exit_close"],
            "atr_entry": r["atr_entry"],
            "hold_days": hold_days,
            "exit_reason": r["exit_reason"],
            "strike": strike,
            "expir": expir,
            "dte_at_entry": dte,
            "delta_at_entry": entry_delta,
            "entry_premium": entry_premium,
            "exit_premium": exit_premium,
            "pnl": r["pnl"],
            "return_on_premium": r["return_on_premium"],
            "entry_iv": entry_iv,
            "exit_iv": exit_iv,
            "iv_change": iv_change,
            "entry_gamma": entry_gamma,
            "entry_theta": entry_theta,
            "entry_vega": entry_vega,
            "exit_gamma": exit_gamma,
            "exit_theta": exit_theta,
            "exit_vega": exit_vega,
            "exit_delta": exit_delta,
            "actual_pnl_dollar": actual_pnl_dollar,
            "delta_pnl_dollar": delta_pnl_dollar,
            "theta_decay_dollar": theta_decay_dollar,
            "vega_pnl_dollar": vega_pnl_dollar,
            "residual_dollar": residual_dollar,
        })
    log.info("Decomposed %d trades (chain miss entry=%d, exit=%d)",
             len(rows), n_no_entry, n_no_exit)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Task 2 — 4-way matrix
# ---------------------------------------------------------------------------
def four_way_matrix(decomp: pd.DataFrame) -> pd.DataFrame:
    bt1 = pd.read_parquet(ROOT_BT / "backtest1_directional.parquet")
    log.info("Loaded backtest1: %d directional rows", len(bt1))
    keys = ["ticker", "entry_date"]
    j = decomp.merge(
        bt1[["ticker", "entry_date", "label", "exit_reason"]].rename(
            columns={"exit_reason": "exit_reason_directional"}),
        on=keys, how="left",
    )
    # directional WIN = label==1 (target reached); LOSS = label==0 (stop); other (NaN) = vertical
    # We treat NaN (time-stopped) as "vertical" — exclude from binary matrix; keep for diagnostics.
    j["dir_win"] = j["label"].map({1.0: True, 0.0: False})
    j["opt_win"] = j["return_on_premium"] > 0
    # 4-way only for labeled (non-NaN) rows
    return j


def matrix_table(j: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dw_name, dw in [("DIR_WIN", True), ("DIR_LOSS", False)]:
        for ow_name, ow in [("OPT_WIN", True), ("OPT_LOSS", False)]:
            cell = j[(j["dir_win"] == dw) & (j["opt_win"] == ow)]
            rows.append({
                "cell": f"{dw_name}+{ow_name}",
                "n": len(cell),
                "mean_rop": cell["return_on_premium"].mean(),
                "std_rop": cell["return_on_premium"].std(ddof=0),
                "mean_iv_change": cell["iv_change"].mean(),
                "mean_hold_days": cell["hold_days"].mean(),
                "mean_entry_iv": cell["entry_iv"].mean(),
                "mean_dte": cell["dte_at_entry"].mean(),
                "mean_entry_premium": cell["entry_premium"].mean(),
                "mean_delta": cell["delta_at_entry"].mean(),
            })
    # Plus a vertical (label NaN) cell for completeness
    vert = j[j["dir_win"].isna()]
    rows.append({
        "cell": "VERTICAL (label NaN)",
        "n": len(vert),
        "mean_rop": vert["return_on_premium"].mean(),
        "std_rop": vert["return_on_premium"].std(ddof=0),
        "mean_iv_change": vert["iv_change"].mean(),
        "mean_hold_days": vert["hold_days"].mean(),
        "mean_entry_iv": vert["entry_iv"].mean(),
        "mean_dte": vert["dte_at_entry"].mean(),
        "mean_entry_premium": vert["entry_premium"].mean(),
        "mean_delta": vert["delta_at_entry"].mean(),
    })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Task 3 — leakage signature
# ---------------------------------------------------------------------------
def leakage_signature(j: pd.DataFrame) -> dict:
    cell = j[(j["dir_win"] == True) & (j["opt_win"] == False)]
    others = j[~((j["dir_win"] == True) & (j["opt_win"] == False))]
    sig = {
        "n_leakage": int(len(cell)),
        "n_others": int(len(others)),
        "mean_hold_days_leakage": float(cell["hold_days"].mean()),
        "mean_hold_days_others": float(others["hold_days"].mean()),
        "mean_iv_change_leakage": float(cell["iv_change"].mean()),
        "mean_iv_change_others": float(others["iv_change"].mean()),
        "mean_entry_iv_leakage": float(cell["entry_iv"].mean()),
        "mean_entry_iv_others": float(others["entry_iv"].mean()),
        "mean_dte_leakage": float(cell["dte_at_entry"].mean()),
        "mean_dte_others": float(others["dte_at_entry"].mean()),
        "mean_entry_premium_leakage": float(cell["entry_premium"].mean()),
        "mean_rop_leakage": float(cell["return_on_premium"].mean()),
        "mean_theta_decay_leakage": float(cell["theta_decay_dollar"].mean()),
        "mean_vega_pnl_leakage": float(cell["vega_pnl_dollar"].mean()),
        "mean_residual_leakage": float(cell["residual_dollar"].mean()),
        "mean_actual_pnl_leakage": float(cell["actual_pnl_dollar"].mean()),
        "mean_delta_pnl_leakage": float(cell["delta_pnl_dollar"].mean()),
    }
    per_ticker = cell.groupby("ticker").agg(
        n=("return_on_premium", "size"),
        mean_rop=("return_on_premium", "mean"),
        mean_iv_change=("iv_change", "mean"),
        mean_entry_iv=("entry_iv", "mean"),
        mean_hold_days=("hold_days", "mean"),
        sum_pnl_dollar=("actual_pnl_dollar", "sum"),
    ).sort_values("n", ascending=False).reset_index()
    return {"summary": sig, "per_ticker": per_ticker, "cell": cell}


# ---------------------------------------------------------------------------
# Task 4 — OLS diagnosis
# ---------------------------------------------------------------------------
def ols_diagnose(decomp: pd.DataFrame) -> dict:
    """OLS: actual_pnl ~ delta_pnl + iv_change*vega + theta_decay (+ intercept)."""
    d = decomp.dropna(subset=[
        "actual_pnl_dollar", "delta_pnl_dollar", "iv_change",
        "entry_vega", "theta_decay_dollar"
    ]).copy()
    d["vega_term"] = d["iv_change"] * d["entry_vega"] * 100.0  # dollar vega P/L estimate
    y = d["actual_pnl_dollar"].to_numpy()
    X = np.column_stack([
        np.ones(len(d)),
        d["delta_pnl_dollar"].to_numpy(),
        d["vega_term"].to_numpy(),
        d["theta_decay_dollar"].to_numpy(),
    ])
    names = ["intercept", "delta_pnl", "vega_term", "theta_decay"]
    # solve
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ coef
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    # contribution decomposition: var(coef_i * x_i)
    var_contrib = {}
    for i, name in enumerate(names[1:], start=1):
        var_contrib[name] = float(np.var(coef[i] * X[:, i]))
    total = sum(var_contrib.values()) or 1.0
    var_share = {k: v / total for k, v in var_contrib.items()}

    # also report variance of the *signed* attributed P/L (mean absolute contribution)
    mean_abs = {
        "delta_pnl": float(np.mean(np.abs(coef[1] * X[:, 1]))),
        "vega_term": float(np.mean(np.abs(coef[2] * X[:, 2]))),
        "theta_decay": float(np.mean(np.abs(coef[3] * X[:, 3]))),
    }

    # Univariate correlations to actual P/L (sanity)
    corrs = {
        "delta_pnl_dollar": float(np.corrcoef(d["delta_pnl_dollar"], y)[0, 1]),
        "vega_term": float(np.corrcoef(d["vega_term"], y)[0, 1]),
        "theta_decay_dollar": float(np.corrcoef(d["theta_decay_dollar"], y)[0, 1]),
        "iv_change": float(np.corrcoef(d["iv_change"], y)[0, 1]),
    }
    return {
        "n": int(len(d)),
        "r2": float(r2),
        "coef": dict(zip(names, [float(c) for c in coef])),
        "var_share": var_share,
        "mean_abs_contribution_dollar": mean_abs,
        "univariate_corr": corrs,
    }


# ---------------------------------------------------------------------------
# Task 5 — Counter-factual Sharpe lifts
# ---------------------------------------------------------------------------
def counterfactuals(decomp: pd.DataFrame) -> dict:
    """Project Sharpe under filter rules applied to the existing 382 trades."""
    base_n = len(decomp)
    base_rop = decomp["return_on_premium"]
    base_hold = decomp["hold_days"]
    base_sharpe = _sharpe(base_rop, base_hold)
    base_mean = float(base_rop.mean())

    scenarios = {}

    def add_scenario(name: str, mask: pd.Series, note: str = ""):
        sub = decomp[mask]
        sharpe = _sharpe(sub["return_on_premium"], sub["hold_days"])
        scenarios[name] = {
            "n": int(len(sub)),
            "mean_rop": float(sub["return_on_premium"].mean()) if len(sub) else float("nan"),
            "std_rop": float(sub["return_on_premium"].std(ddof=0)) if len(sub) else float("nan"),
            "mean_hold_days": float(sub["hold_days"].mean()) if len(sub) else float("nan"),
            "sharpe": float(sharpe),
            "sharpe_lift_vs_base": float(sharpe - base_sharpe) if np.isfinite(sharpe) else float("nan"),
            "note": note,
        }

    add_scenario("BASE", pd.Series([True] * base_n, index=decomp.index), "Original 382 trades")

    # (A) Tighter delta — 0.80+
    add_scenario("DELTA_GE_080", decomp["delta_at_entry"] >= 0.80,
                 "Filter to entries where selected delta >= 0.80")

    # (B) IV regime filter — drop top quartile entry IV
    iv_p75 = decomp["entry_iv"].quantile(0.75)
    add_scenario("ENTRY_IV_LE_P75", decomp["entry_iv"] <= iv_p75,
                 f"Drop trades with entry IV > 75th percentile ({iv_p75:.3f})")

    iv_p50 = decomp["entry_iv"].quantile(0.50)
    add_scenario("ENTRY_IV_LE_P50", decomp["entry_iv"] <= iv_p50,
                 f"Drop trades with entry IV > 50th percentile ({iv_p50:.3f})")

    # (C) Drop adverse-selection tickers
    bad = {"ABT", "KO", "BA"}
    add_scenario("DROP_ABT_KO_BA",
                 ~decomp["ticker"].isin(bad),
                 "Drop ABT, KO, BA (adverse-selection trio)")

    # (D) Iv change >= -0.02 (no severe vol crush)
    add_scenario("NO_VOL_CRUSH_NEG02",
                 decomp["iv_change"] >= -0.02,
                 "Keep only trades with iv_change >= -0.02 (no >2 vol-pt crush) — ex-ante infeasible filter, used as upper bound")

    # (E) Combo: delta>=0.80 AND drop ABT,KO,BA
    add_scenario("DELTA_GE_080_AND_DROP_BAD",
                 (decomp["delta_at_entry"] >= 0.80) & ~decomp["ticker"].isin(bad),
                 "Combination of (A) + dropping ABT/KO/BA")

    return {"base_sharpe": float(base_sharpe), "base_mean_rop": base_mean, "scenarios": scenarios}


# ---------------------------------------------------------------------------
# Re-selection counterfactual — pick a different (delta, DTE) contract from
# the SAME entry chain, then re-price at the SAME exit date / spot.
# ---------------------------------------------------------------------------
def _select_call_with_filter(chain: pd.DataFrame, delta_min: float,
                              dte_lo: int, dte_hi: int,
                              prefer: str = "lowest_delta_meeting") -> dict | None:
    if chain is None or chain.empty:
        return None
    c = chain.dropna(subset=["delta", "dte", "strike", "callBidPrice", "callAskPrice"]).copy()
    c = c[(c["dte"] >= dte_lo) & (c["dte"] <= dte_hi) & (c["delta"] >= delta_min)]
    if c.empty:
        return None
    if prefer == "lowest_delta_meeting":
        c["d_delta"] = c["delta"] - delta_min
        c = c.sort_values(["d_delta", "dte"])
    else:
        c = c.sort_values(["delta"], ascending=False)
    sel = c.iloc[0]
    bid = float(sel["callBidPrice"]); ask = float(sel["callAskPrice"])
    if bid <= 0 and ask <= 0:
        return None
    mid = 0.5 * (bid + ask)
    if mid <= 0 or not np.isfinite(mid):
        return None
    return {
        "strike": float(sel["strike"]),
        "expir": pd.Timestamp(sel["expirDate"]),
        "delta": float(sel["delta"]),
        "dte_at_entry": float(sel["dte"]),
        "mid": mid,
        "iv": float(sel.get("callMidIv", np.nan)),
        "theta": float(sel.get("theta", np.nan)),
        "vega": float(sel.get("vega", np.nan)),
    }


def reselect_counterfactual(decomp: pd.DataFrame,
                              delta_min: float,
                              dte_lo: int, dte_hi: int,
                              name: str) -> dict:
    """For each of the 382 trades, re-select a call with delta>=delta_min and
    DTE in [dte_lo, dte_hi] using the SAME entry chain. Re-price at the
    original exit_date using same lookup logic; fallback to intrinsic.
    Then compute aggregate Sharpe.
    """
    rows = []
    n_no_contract = 0
    for _, r in decomp.iterrows():
        chain_e = get_chain(r["ticker"], pd.Timestamp(r["entry_date"]))
        sel = _select_call_with_filter(chain_e, delta_min, dte_lo, dte_hi)
        if sel is None:
            n_no_contract += 1
            continue
        chain_x = get_chain(r["ticker"], pd.Timestamp(r["exit_date"]))
        exit_premium = np.nan
        if chain_x is not None and len(chain_x) > 0:
            rx = _lookup_chain_row(chain_x, sel["strike"], sel["expir"])
            if rx is not None:
                b = rx.get("callBidPrice"); a = rx.get("callAskPrice")
                if pd.notna(b) and pd.notna(a):
                    m = 0.5 * (float(b) + float(a))
                    if m > 0 and np.isfinite(m):
                        exit_premium = m
        if not np.isfinite(exit_premium):
            exit_premium = max(0.0, float(r["exit_close"]) - sel["strike"])
        ep = sel["mid"]
        rop = (exit_premium - ep) / ep if ep > 0 else np.nan
        rows.append({
            "ticker": r["ticker"],
            "entry_date": r["entry_date"],
            "exit_date": r["exit_date"],
            "hold_days": r["hold_days"],
            "exit_reason": r["exit_reason"],
            "delta_sel": sel["delta"],
            "dte_sel": sel["dte_at_entry"],
            "strike_sel": sel["strike"],
            "entry_premium": ep,
            "exit_premium": exit_premium,
            "return_on_premium": rop,
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return {"name": name, "n": 0, "sharpe": float("nan"), "n_no_contract": n_no_contract}
    sharpe = _sharpe(out["return_on_premium"], out["hold_days"])
    return {
        "name": name,
        "n": int(len(out)),
        "n_no_contract": n_no_contract,
        "mean_rop": float(out["return_on_premium"].mean()),
        "std_rop": float(out["return_on_premium"].std(ddof=0)),
        "mean_hold_days": float(out["hold_days"].mean()),
        "mean_delta_sel": float(out["delta_sel"].mean()),
        "mean_dte_sel": float(out["dte_sel"].mean()),
        "mean_entry_premium": float(out["entry_premium"].mean()),
        "sharpe": float(sharpe),
        "out": out,
    }


# ---------------------------------------------------------------------------
# Bail-at-day-10 counterfactual — requires intraday-along-the-way pricing
# (use chain mid at day 10 if available; else intrinsic at day-10 close)
# ---------------------------------------------------------------------------
def early_exit_counterfactual(decomp: pd.DataFrame) -> dict:
    """Approximate 'bail at day 10 if not at +1.5 ATR' rule.

    For each trade:
      - Locate day_10 = entry_date + 10 trading bars (via daily bar grid in the
        working frame).
      - If the trade already exited <= day 10, keep its outcome.
      - Else look up call mid at day_10; if not at +1.5 ATR by then, exit at
        day-10 mid (else continue to original exit).
    """
    # Load daily bars to map dates
    wf = pd.read_parquet("/home/user/workspace/optionsr_research/bucket_a/pilot_2_8/_working_frame.parquet")
    wf = wf[["ticker", "date", "high", "close"]].sort_values(["ticker", "date"]).reset_index(drop=True)
    bars_by_t = {t: g.reset_index(drop=True) for t, g in wf.groupby("ticker", sort=False)}

    rows = []
    n_evaluated = 0
    n_short_circuit = 0
    n_at_target = 0
    n_bailed = 0
    n_held_to_orig = 0

    for _, r in decomp.iterrows():
        t = r["ticker"]
        bars = bars_by_t.get(t)
        if bars is None:
            continue
        n_evaluated += 1
        entry_dt = pd.Timestamp(r["entry_date"]).normalize()
        idx_e_arr = bars.index[bars["date"] == entry_dt]
        if len(idx_e_arr) == 0:
            continue
        idx_e = int(idx_e_arr[0])
        # Original exit was at hold_days bars ahead
        hd = int(r["hold_days"])
        if hd <= 10:
            # already exited at/before day 10 — keep
            rows.append({**r.to_dict(), "cf_action": "kept_original",
                         "cf_rop": r["return_on_premium"],
                         "cf_hold_days": hd})
            n_short_circuit += 1
            continue
        idx_10 = idx_e + 10
        if idx_10 >= len(bars):
            rows.append({**r.to_dict(), "cf_action": "kept_original_no_day10",
                         "cf_rop": r["return_on_premium"],
                         "cf_hold_days": hd})
            n_held_to_orig += 1
            continue
        # Check if +1.5 ATR was hit in the 10-day window (high >= entry + 1.5*ATR)
        window = bars.iloc[idx_e + 1: idx_10 + 1]
        threshold = float(r["entry_close"]) + 1.5 * float(r["atr_entry"])
        if (window["high"] >= threshold).any():
            # treat as "kept original" since strategy would have continued
            rows.append({**r.to_dict(), "cf_action": "kept_original_at_15ATR",
                         "cf_rop": r["return_on_premium"],
                         "cf_hold_days": hd})
            n_at_target += 1
            continue
        # Bail at day 10 — value the call at day-10 chain mid; fallback intrinsic
        day10_dt = pd.Timestamp(bars.iloc[idx_10]["date"])
        chain_10 = get_chain(t, day10_dt)
        prem_10 = np.nan
        if chain_10 is not None and len(chain_10) > 0:
            row_10 = _lookup_chain_row(chain_10, float(r["strike"]), pd.Timestamp(r["expir"]))
            if row_10 is not None:
                bid = row_10.get("callBidPrice"); ask = row_10.get("callAskPrice")
                if pd.notna(bid) and pd.notna(ask):
                    mid = 0.5 * (float(bid) + float(ask))
                    if mid > 0 and np.isfinite(mid):
                        prem_10 = mid
        if not np.isfinite(prem_10):
            spot_10 = float(bars.iloc[idx_10]["close"])
            prem_10 = max(0.0, spot_10 - float(r["strike"]))
        ep = float(r["entry_premium"])
        new_rop = (prem_10 - ep) / ep if ep > 0 else np.nan
        rows.append({**r.to_dict(), "cf_action": "bailed_day10",
                     "cf_rop": new_rop,
                     "cf_hold_days": 10})
        n_bailed += 1

    cf = pd.DataFrame(rows)
    log.info("Early-exit counterfactual: evaluated=%d short_circuit=%d at_target=%d bailed=%d held_orig=%d",
             n_evaluated, n_short_circuit, n_at_target, n_bailed, n_held_to_orig)
    sharpe = _sharpe(cf["cf_rop"], cf["cf_hold_days"])
    return {
        "n": int(len(cf)),
        "n_bailed": int(n_bailed),
        "n_kept": int(n_short_circuit + n_at_target + n_held_to_orig),
        "mean_rop": float(cf["cf_rop"].mean()),
        "std_rop": float(cf["cf_rop"].std(ddof=0)),
        "mean_hold_days": float(cf["cf_hold_days"].mean()),
        "sharpe": float(sharpe),
        "cf_table": cf,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    log.info("=" * 70)
    log.info("Long-Call P/L Leakage Decomposition")
    log.info("=" * 70)

    # Task 1
    decomp = build_decomposition()
    decomp.to_parquet(OUT_DIR / "decomposition.parquet", index=False)
    log.info("Wrote decomposition.parquet  rows=%d  cols=%d", len(decomp), len(decomp.columns))

    # Coverage sanity
    iv_have = int(decomp["entry_iv"].notna().sum())
    exit_iv_have = int(decomp["exit_iv"].notna().sum())
    log.info("IV coverage: entry=%d/%d  exit=%d/%d", iv_have, len(decomp), exit_iv_have, len(decomp))

    # Task 2
    j = four_way_matrix(decomp)
    mtable = matrix_table(j)
    log.info("4-way matrix:\n%s", mtable.to_string(index=False))
    mtable.to_csv(OUT_DIR / "four_way_matrix.csv", index=False)
    j.to_parquet(OUT_DIR / "decomposition_with_dir_label.parquet", index=False)

    # Task 3
    sig = leakage_signature(j)
    log.info("Leakage signature: %s", json.dumps(sig["summary"], indent=2, default=str))
    sig["per_ticker"].to_csv(OUT_DIR / "leakage_per_ticker.csv", index=False)
    log.info("Leakage per ticker:\n%s", sig["per_ticker"].to_string(index=False))

    # Task 4
    ols = ols_diagnose(decomp)
    log.info("OLS diagnosis: %s", json.dumps(ols, indent=2, default=str))

    # Task 5
    cf = counterfactuals(decomp)
    log.info("Counter-factuals: %s", json.dumps(cf, indent=2, default=str))

    # Re-selection counterfactuals (use SAME entry chains)
    log.info("=" * 70)
    log.info("Re-selection counterfactuals (different delta/DTE bands)")
    log.info("=" * 70)
    rcfs = []
    for name, dmin, dlo, dhi in [
        ("delta_ge_080_dte_30_45", 0.80, 30, 45),
        ("delta_ge_085_dte_30_45", 0.85, 30, 45),
        ("delta_ge_070_dte_60_90", 0.70, 60, 90),
        ("delta_ge_080_dte_60_90", 0.80, 60, 90),
        ("delta_ge_085_dte_60_90", 0.85, 60, 90),
        ("delta_ge_090_dte_45_90", 0.90, 45, 90),
    ]:
        res = reselect_counterfactual(decomp, dmin, dlo, dhi, name)
        log.info("%s: N=%d  mean_delta=%.3f  mean_dte=%.1f  mean_prem=%.2f  mean_rop=%.4f  sharpe=%.4f",
                 name,
                 res.get("n", 0),
                 res.get("mean_delta_sel", float("nan")),
                 res.get("mean_dte_sel", float("nan")),
                 res.get("mean_entry_premium", float("nan")),
                 res.get("mean_rop", float("nan")),
                 res.get("sharpe", float("nan")))
        # Save per-trade output
        if "out" in res:
            res["out"].to_parquet(OUT_DIR / f"cf_{name}.parquet", index=False)
        rcfs.append({k: v for k, v in res.items() if k != "out"})

    early = early_exit_counterfactual(decomp)
    log.info("Early-exit Sharpe: %.4f (mean_rop=%.4f, hold=%.2fd, N=%d, bailed=%d)",
             early["sharpe"], early["mean_rop"], early["mean_hold_days"],
             early["n"], early["n_bailed"])
    early["cf_table"].to_parquet(OUT_DIR / "early_exit_cf.parquet", index=False)
    # Slim down for summary
    early_summary = {k: v for k, v in early.items() if k != "cf_table"}

    summary = {
        "n_trades": int(len(decomp)),
        "iv_coverage_entry": iv_have,
        "iv_coverage_exit": exit_iv_have,
        "four_way_matrix": mtable.to_dict(orient="records"),
        "leakage_signature": sig["summary"],
        "leakage_per_ticker_top": sig["per_ticker"].head(10).to_dict(orient="records"),
        "ols_diagnosis": ols,
        "counterfactuals": cf,
        "reselection_counterfactuals": rcfs,
        "early_exit_day10_15ATR": early_summary,
    }
    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    log.info("Wrote summary.json")
    return summary


if __name__ == "__main__":
    main()
