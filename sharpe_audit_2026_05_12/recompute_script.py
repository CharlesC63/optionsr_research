"""
Pilot 3 Sharpe Units Audit — Recompute Script
=============================================

Recomputes Gates 3/4/5a with corrected Sharpe annualization:
    sharpe_correct = ret_mean / ret_std * sqrt(252 / mean_hold_days)
where mean_hold_days is derived from the underlying trade list's hold_days column.

Reads from existing artifacts ONLY:
  - /optionsr_research/pilot_2_8_revised_v2_runs/combo_<NNNNN>.parquet  (trade list, source of mean_hold_days)
  - /optionsr_research/pilot_3_candidate_<NNNNN>/...                    (v1 artifacts)
  - /optionsr_research/pilot_3_v2c_candidate_<NNNNN>/...                (v2-C artifacts)

DOES NOT modify any source file or rerun any model.

Outputs:
  /optionsr_research/sharpe_audit_2026_05_12/corrected_gates.csv
  /optionsr_session_log/PILOT_3_SHARPE_AUDIT_RUN_LOG_2026_05_12.log
"""
from __future__ import annotations
import json
import math
import time
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/home/user/workspace/optionsr_research")
TRADES_DIR = ROOT / "pilot_2_8_revised_v2_runs"
OUT_DIR = ROOT / "sharpe_audit_2026_05_12"
OUT_DIR.mkdir(exist_ok=True, parents=True)

LOG_PATH = Path("/home/user/workspace/optionsr_session_log/PILOT_3_SHARPE_AUDIT_RUN_LOG_2026_05_12.log")
LOG_PATH.parent.mkdir(exist_ok=True, parents=True)
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.FileHandler(LOG_PATH, mode="w"),
                              logging.StreamHandler()])
log = logging.getLogger("sharpe_audit")

CANDIDATES = ["7117", "6469", "7069"]
PILOT1_SHARPE_BASELINE = 0.855  # Gate 4 minimum

# Gate 4 thresholds
GATE4_LOW = 1.0
GATE4_BASELINE = PILOT1_SHARPE_BASELINE
GATE_IR = 1.5
GATE_DSR = 0.95
GATE_NULL_P = 0.05
GATE_PBO = 0.50


# -- DSR copied verbatim from run_pilot_3_v2c.py (read-only reference) -------
def deflated_sharpe_ratio_bvdp(sr_observed, n_trials, sr_sample_std, n_obs,
                                skew=0.0, kurt=3.0):
    """Bailey & Lopez de Prado deflated Sharpe ratio.

    Mirrors the implementation in run_pilot_3_v2c.py (lines 294-304) so the
    delta vs reported values reflects only the sr_observed change.
    """
    if n_trials < 2 or sr_sample_std <= 0 or n_obs < 5:
        return np.nan, np.nan
    emc = 0.5772156649
    e1 = ((1 - emc) * stats.norm.ppf(1 - 1 / n_trials)
          + emc * stats.norm.ppf(1 - 1 / (n_trials * math.e)))
    sr_zero = sr_sample_std * e1
    denom = 1 - skew * sr_observed + (kurt - 1) / 4 * sr_observed ** 2
    if denom <= 0:
        return np.nan, sr_zero
    z = (sr_observed - sr_zero) * math.sqrt(n_obs - 1) / math.sqrt(denom)
    return float(stats.norm.cdf(z)), float(sr_zero)


def load_trade_list(combo: str) -> pd.DataFrame:
    pad = combo.zfill(5)
    df = pd.read_parquet(TRADES_DIR / f"combo_{pad}.parquet")
    return df


def per_trade_sharpe_correct(rop: pd.Series, mean_hold: float) -> float:
    """Pilot 2.8 v2 annualization: rop.mean()/rop.std(ddof=0) * sqrt(252/mean_hold)."""
    if rop.std(ddof=0) == 0 or mean_hold <= 0:
        return float("nan")
    return float((rop.mean() / rop.std(ddof=0)) * math.sqrt(252.0 / mean_hold))


# -----------------------------------------------------------------------
# v2-C / v1-7117 path-level recompute (uses stored CPCV path summary CSV)
# -----------------------------------------------------------------------
def recompute_from_path_summary(paths_csv: Path, mean_hold: float) -> dict:
    """For CSVs that already have one row per path with ret_mean/ret_std/sharpe."""
    df = pd.read_csv(paths_csv)
    # Buggy per-path Sharpe stored in 'sharpe' column == ret_mean/ret_std*sqrt(252)
    # Correct it: divide out the over-annualization, then multiply by sqrt(252/mean_hold)
    # Equivalent to: corrected = (ret_mean/ret_std) * sqrt(252/mean_hold)
    valid = df[df["ret_std"].notna() & (df["ret_std"] > 0)].copy()
    valid["sharpe_per_trade"] = valid["ret_mean"] / valid["ret_std"]
    valid["sharpe_correct"] = valid["sharpe_per_trade"] * math.sqrt(252.0 / mean_hold)
    valid["sharpe_buggy"] = valid["sharpe_per_trade"] * math.sqrt(252.0)
    return {
        "n_paths": int(len(valid)),
        "mean_sharpe_correct": float(valid["sharpe_correct"].mean()),
        "mean_sharpe_buggy_reported": float(df["sharpe"].mean()),
        "mean_sharpe_buggy_recomputed": float(valid["sharpe_buggy"].mean()),
        "std_sharpe_correct": float(valid["sharpe_correct"].std(ddof=1)) if len(valid) > 1 else float("nan"),
        "std_sharpe_buggy": float(valid["sharpe_buggy"].std(ddof=1)) if len(valid) > 1 else float("nan"),
        # IR is mean_sharpe / std_sharpe across paths
        "ir_correct": float(valid["sharpe_correct"].mean() / valid["sharpe_correct"].std(ddof=1))
                       if len(valid) > 1 and valid["sharpe_correct"].std(ddof=1) > 0 else float("nan"),
        "ir_buggy_recomputed": float(valid["sharpe_buggy"].mean() / valid["sharpe_buggy"].std(ddof=1))
                       if len(valid) > 1 and valid["sharpe_buggy"].std(ddof=1) > 0 else float("nan"),
        "per_path_correct": valid[["path", "sharpe_correct", "sharpe_buggy"]].to_dict(orient="records"),
    }


# -----------------------------------------------------------------------
# v1 6469 / 7069 row-level recompute (one row per (trade, path))
# -----------------------------------------------------------------------
def recompute_from_row_level_6469(paths_csv: Path, mean_hold: float) -> dict:
    """6469 strategy: top-50% by y_pred within each path; Sharpe = mean/std of selected PnL.
    Original (line 323) was un-annualized per-trade Sharpe; we add sqrt(252/mean_hold) for parity."""
    df = pd.read_csv(paths_csv)
    # Need PnL — but file has y_true_5d as "real" return. The original code merged with preds[pnl].
    # We replicate using y_true_5d as the return proxy because that's what the strategy uses.
    # The original 6469 code used `pnl` column from a separate merge; here we use y_true_5d as the strategy return
    # since the CSV only stores y_true_5d. NOTE: 6469's y_true_5d looks normalized (mean ~0.23, std ~1.1).
    results = []
    for pid, g in df.groupby("path_id"):
        if len(g) < 5:
            continue
        med = g["y_pred"].median()
        sel = g[g["y_pred"] >= med]
        ret = sel["y_true_5d"].to_numpy()
        if len(ret) < 5 or np.std(ret, ddof=1) == 0:
            continue
        sh_per_trade = float(np.mean(ret) / np.std(ret, ddof=1))
        sh_correct = sh_per_trade * math.sqrt(252.0 / mean_hold)
        results.append({"path": int(pid), "sharpe_per_trade": sh_per_trade,
                         "sharpe_correct": sh_correct})
    if not results:
        return {"n_paths": 0, "mean_sharpe_correct": float("nan"), "ir_correct": float("nan")}
    rdf = pd.DataFrame(results)
    return {
        "n_paths": len(rdf),
        "mean_sharpe_correct": float(rdf["sharpe_correct"].mean()),
        "mean_sharpe_per_trade_unannualized": float(rdf["sharpe_per_trade"].mean()),
        "std_sharpe_correct": float(rdf["sharpe_correct"].std(ddof=1)) if len(rdf) > 1 else float("nan"),
        "ir_correct": float(rdf["sharpe_correct"].mean() / rdf["sharpe_correct"].std(ddof=1))
                      if len(rdf) > 1 and rdf["sharpe_correct"].std(ddof=1) > 0 else float("nan"),
        "per_path_correct": rdf.to_dict(orient="records"),
    }


def recompute_from_row_level_7069(paths_csv: Path, mean_hold: float) -> dict:
    """7069 strategy: signal=(y_pred>0.5); return=signal*y_true_5d. Original used sqrt(252/7.0)."""
    df = pd.read_csv(paths_csv)
    results = []
    for pid, g in df.groupby("path_id"):
        sig = (g["y_pred"] > 0.5).astype(int).to_numpy()
        ret = sig * g["y_true_5d"].to_numpy()
        if np.std(ret, ddof=1) > 0:
            mean_ret = float(np.mean(ret))
            sd = float(np.std(ret, ddof=1))
            sh_correct = (mean_ret / sd) * math.sqrt(252.0 / mean_hold)
            sh_buggy_v2c = (mean_ret / sd) * math.sqrt(252.0)
            sh_orig = (mean_ret / sd) * math.sqrt(252.0 / 7.0)
        else:
            sh_correct = sh_buggy_v2c = sh_orig = 0.0
        results.append({"path": int(pid), "sharpe_correct": sh_correct,
                         "sharpe_buggy_v2c_style": sh_buggy_v2c,
                         "sharpe_as_reported_orig": sh_orig})
    rdf = pd.DataFrame(results)
    return {
        "n_paths": len(rdf),
        "mean_sharpe_correct": float(rdf["sharpe_correct"].mean()),
        "mean_sharpe_as_reported": float(rdf["sharpe_as_reported_orig"].mean()),
        "mean_sharpe_buggy_v2c_style": float(rdf["sharpe_buggy_v2c_style"].mean()),
        "std_sharpe_correct": float(rdf["sharpe_correct"].std(ddof=1)) if len(rdf) > 1 else float("nan"),
        "ir_correct": float(rdf["sharpe_correct"].mean() / rdf["sharpe_correct"].std(ddof=1))
                      if len(rdf) > 1 and rdf["sharpe_correct"].std(ddof=1) > 0 else float("nan"),
        "per_path_correct": rdf.to_dict(orient="records"),
    }


def get_dsr_inputs(results_json: Path) -> dict:
    """Pull skew/kurt/n_obs and sr_std_trials estimate from stored results.json."""
    if not results_json.exists():
        return {}
    d = json.loads(results_json.read_text())
    g5 = d.get("gates", {}).get("gate5_dsr_null_pbo", {})
    out = {
        "skew": d.get("skew"),
        "kurt": d.get("kurtosis"),
        "n_trades": d.get("n_trades") or d.get("n_trades_used"),
        "sr_per_trade_reported": d.get("sr_per_trade"),
        "sr_zero_reported": d.get("sr_zero_expected_max_null"),
        "dsr_reported": g5.get("dsr_p_value"),
        "ir_reported": d.get("gates", {}).get("gate3_ir", {}).get("value"),
        "auc_reported": d.get("gates", {}).get("gate1_auc", {}).get("value"),
        "ic_reported": d.get("gates", {}).get("gate2_ic", {}).get("value"),
        "sharpe_reported": d.get("gates", {}).get("gate4_sharpe", {}).get("value"),
        "null_p_reported": g5.get("null_p"),
        "pbo_reported": g5.get("pbo"),
    }
    return out


def main():
    t0 = time.time()
    log.info("=" * 70)
    log.info("Pilot 3 Sharpe Units Audit — START")
    log.info("=" * 70)

    rows = []

    # 1. Mean hold days for each combo
    holds = {}
    rop_sharpes = {}
    for c in CANDIDATES:
        df = load_trade_list(c)
        mh = float(df["hold_days"].mean())
        rop = df["return_on_premium"]
        sh = per_trade_sharpe_correct(rop, mh)
        holds[c] = mh
        rop_sharpes[c] = sh
        log.info(f"Combo {c}: n_trades={len(df)}, mean_hold={mh:.4f}d, "
                 f"per-trade Sharpe (correct)={sh:.4f}")

    # Sanity check
    assert abs(rop_sharpes["7117"] - 1.26) < 0.02, \
        f"Sanity: 7117 corrected per-trade Sharpe should be ~1.26, got {rop_sharpes['7117']}"
    log.info("Sanity check OK: 7117 per-trade Sharpe = %.4f matches Pilot 2.8 v2 leaderboard (1.26)",
             rop_sharpes["7117"])

    # 2. v2-C — all three from path summary CSV
    for c in CANDIDATES:
        log.info("-" * 60)
        log.info(f"v2-C candidate {c}")
        paths_csv = ROOT / f"pilot_3_v2c_candidate_{c}" / f"pilot_3_v2c_candidate_{c}_cpcv_paths.csv"
        results_json = ROOT / f"pilot_3_v2c_candidate_{c}" / "results.json"
        if not paths_csv.exists():
            log.error("MISSING: %s", paths_csv)
            continue
        res = recompute_from_path_summary(paths_csv, holds[c])
        meta = get_dsr_inputs(results_json)
        mh = holds[c]

        # Correct per-trade SR for DSR
        sr_pt = rop_sharpes[c]
        # Need sr_sample_std for DSR. Original v2-C used std of per-trade Sharpes across CPCV paths
        # (matches sr_observed scale). We need a scale-consistent estimate.
        # The buggy script passed sr_std = std of (ret_mean/ret_std) per-path (unannualized).
        # For consistency with corrected annualized sr_observed, scale sr_sample_std by same factor.
        # Read CPCV CSV again to get per-path unannualized ratio:
        cpcv = pd.read_csv(paths_csv)
        per_path_unann = (cpcv["ret_mean"] / cpcv["ret_std"]).dropna()
        sr_std_unann = float(per_path_unann.std(ddof=1)) if len(per_path_unann) > 1 else 0.2
        # Buggy was sr_observed = sr_unann (per-trade), sr_std = std of per-trade across paths.
        # Both lived in per-trade unannualized space. Corrected: scale BOTH by sqrt(252/mean_hold).
        sr_std_correct = sr_std_unann * math.sqrt(252.0 / mh)

        # DSR with corrected sr_observed and sr_sample_std (annualized)
        skew = meta.get("skew") or 0.0
        kurt = meta.get("kurt") or 3.0
        n_obs = meta.get("n_trades")
        # If n_trades missing (v2-C), use combo trade count
        if not n_obs:
            n_obs = int(len(load_trade_list(c)))
        dsr_p_corr, sr0_corr = deflated_sharpe_ratio_bvdp(
            sr_pt, n_trials=50, sr_sample_std=sr_std_correct,
            n_obs=n_obs, skew=skew, kurt=kurt)

        # Gate 4 verdict
        g4_pass = (sr_pt >= GATE4_LOW) and (sr_pt > GATE4_BASELINE)

        # Gate 5a (DSR) verdict
        g5a_pass = (not math.isnan(dsr_p_corr)) and (dsr_p_corr >= GATE_DSR)
        # Gate 5b: null_p (unchanged — AUC based)
        null_p = meta.get("null_p_reported")
        g5b_pass = (null_p is not None) and (null_p < GATE_NULL_P)
        # Gate 5c: PBO (unchanged)
        pbo = meta.get("pbo_reported")
        g5c_pass = (pbo is not None) and (pbo <= GATE_PBO)
        g5_pass = g5a_pass and g5b_pass and g5c_pass

        # Gate 1, 2 (unchanged), Gate 3 (IR) - recomputed
        auc = meta.get("auc_reported")
        ic = meta.get("ic_reported")
        ir_corr = res["ir_correct"]
        g1_pass = (auc is not None) and (auc >= 0.65)
        g2_pass = (ic is not None) and (ic >= 0.20)
        g3_pass = (not math.isnan(ir_corr)) and (ir_corr >= GATE_IR)

        gates_passed = int(g1_pass) + int(g2_pass) + int(g3_pass) + int(g4_pass) + int(g5_pass)
        verdict = "SHIP" if gates_passed == 5 else "NO-SHIP"

        row = {
            "run": "v2-C",
            "combo": c,
            "mean_hold": mh,
            "gate1_auc": auc,
            "gate1_pass": g1_pass,
            "gate2_ic": ic,
            "gate2_pass": g2_pass,
            "gate3_ir": ir_corr,
            "gate3_ir_reported": meta.get("ir_reported"),
            "gate3_pass": g3_pass,
            "gate4_sharpe_corrected": sr_pt,
            "gate4_sharpe_reported_buggy": meta.get("sharpe_reported"),
            "gate4_pass": g4_pass,
            "gate5a_dsr_corrected": dsr_p_corr,
            "gate5a_dsr_reported_buggy": meta.get("dsr_reported"),
            "gate5a_pass": g5a_pass,
            "gate5b_null_p": null_p,
            "gate5b_pass": g5b_pass,
            "gate5c_pbo": pbo,
            "gate5c_pass": g5c_pass,
            "gates_passed": gates_passed,
            "verdict": verdict,
            "n_paths": res["n_paths"],
            "n_trades": n_obs,
        }
        rows.append(row)
        log.info(f"  AUC={auc:.4f} [{ 'PASS' if g1_pass else 'FAIL' }]  "
                 f"IC={ic:.4f} [{'PASS' if g2_pass else 'FAIL'}]  "
                 f"IR={ir_corr:.4f} [{'PASS' if g3_pass else 'FAIL'}]")
        log.info(f"  Sharpe corrected={sr_pt:.4f} (buggy reported={meta.get('sharpe_reported'):.4f}) "
                 f"[{'PASS' if g4_pass else 'FAIL'}]")
        log.info(f"  DSR corrected p={dsr_p_corr:.4f} (buggy reported={meta.get('dsr_reported'):.4f}) "
                 f"[{'PASS' if g5a_pass else 'FAIL'}]")
        log.info(f"  null_p={null_p:.4f} [{'PASS' if g5b_pass else 'FAIL'}]  "
                 f"PBO={pbo:.4f} [{'PASS' if g5c_pass else 'FAIL'}]")
        log.info(f"  GATES PASSED: {gates_passed}/5  → {verdict}")

    # 3. v1 — heterogeneous code paths
    for c in CANDIDATES:
        log.info("-" * 60)
        log.info(f"v1 candidate {c}")
        cand_dir = ROOT / f"pilot_3_candidate_{c}"
        paths_csv = cand_dir / f"pilot_3_candidate_{c}_cpcv_paths.csv"
        results_json = cand_dir / "results.json"
        results_summary = cand_dir / "results_summary.json"
        if not paths_csv.exists():
            log.error("MISSING: %s", paths_csv)
            continue
        mh = holds[c]

        if c == "7117":
            # Path summary CSV format (path,auc,ic,ret_sum,ret_mean,ret_std,sharpe,n_valid)
            res = recompute_from_path_summary(paths_csv, mh)
            meta = get_dsr_inputs(results_json)
        elif c == "6469":
            res = recompute_from_row_level_6469(paths_csv, mh)
            meta = {}
            if results_summary.exists():
                d = json.loads(results_summary.read_text())
                g = d["gates"]
                meta = {
                    "auc_reported": g["gate_1_auc"]["value"],
                    "ic_reported": g["gate_2_path_ic"]["value"],
                    "ir_reported": g["gate_3_ir"]["value"],
                    "sharpe_reported": g["gate_4_sharpe"]["value"],
                    "dsr_reported": g["gate_5_dsr_null_pbo"]["dsr"],
                    "null_p_reported": g["gate_5_dsr_null_pbo"]["null_p_value"],
                    "pbo_reported": g["gate_5_dsr_null_pbo"]["pbo"],
                    "n_trades": d.get("n_trades"),
                }
        elif c == "7069":
            res = recompute_from_row_level_7069(paths_csv, mh)
            # No results.json for 7069 v1. Use placeholder None values where unavailable.
            meta = {
                "auc_reported": None, "ic_reported": None, "ir_reported": None,
                "sharpe_reported": None, "dsr_reported": None,
                "null_p_reported": None, "pbo_reported": None,
                "n_trades": int(len(load_trade_list(c))),
            }

        # For DSR recompute on v1, we use the same per-trade Sharpe scaling derived from rop
        sr_pt = rop_sharpes[c]
        # sr_sample_std needs to scale to annualized space
        # For 6469: original code passed "deflated_sharpe_ratio(path_sharpe_list, ...)" — path-level unannualized SR
        # For 7117: similar to v2-C
        # For 7069: similar
        # In all cases, derive from per-path corrected SR std as proxy when DSR-specific input absent.
        per_path_corr = [r["sharpe_correct"] for r in res.get("per_path_correct", [])]
        if len(per_path_corr) > 1:
            sr_std_correct = float(np.std(per_path_corr, ddof=1))
        else:
            sr_std_correct = 0.2 * math.sqrt(252.0 / mh)  # rough fallback

        # skew/kurt
        skew = 0.0
        kurt = 3.0
        if results_json.exists():
            d = json.loads(results_json.read_text())
            skew = d.get("skew", 0.0) or 0.0
            kurt = d.get("kurtosis", 3.0) or 3.0
            meta["n_trades"] = d.get("n_trades") or meta.get("n_trades")

        n_obs = meta.get("n_trades") or int(len(load_trade_list(c)))
        dsr_p_corr, sr0_corr = deflated_sharpe_ratio_bvdp(
            sr_pt, n_trials=50, sr_sample_std=sr_std_correct,
            n_obs=n_obs, skew=skew, kurt=kurt)

        # Gates
        g4_pass = (sr_pt >= GATE4_LOW) and (sr_pt > GATE4_BASELINE)
        g5a_pass = (not math.isnan(dsr_p_corr)) and (dsr_p_corr >= GATE_DSR)

        auc = meta.get("auc_reported")
        ic = meta.get("ic_reported")
        ir_corr = res["ir_correct"]
        # Note: 6469 v1 IR was reported as -3.5 (clearly different recipe — std of path IC, not Sharpe).
        # For consistency we report the IR derived from corrected per-path Sharpes.
        null_p = meta.get("null_p_reported")
        pbo = meta.get("pbo_reported")
        g1_pass = (auc is not None) and (auc >= 0.65)
        g2_pass = (ic is not None) and (ic >= 0.20)
        g3_pass = (not math.isnan(ir_corr)) and (ir_corr >= GATE_IR)
        g5b_pass = (null_p is not None) and (null_p < GATE_NULL_P)
        g5c_pass = (pbo is not None) and (pbo <= GATE_PBO)
        g5_pass = g5a_pass and g5b_pass and g5c_pass

        gates_passed = int(g1_pass) + int(g2_pass) + int(g3_pass) + int(g4_pass) + int(g5_pass)
        verdict = "SHIP" if gates_passed == 5 else "NO-SHIP"

        row = {
            "run": "v1",
            "combo": c,
            "mean_hold": mh,
            "gate1_auc": auc,
            "gate1_pass": g1_pass,
            "gate2_ic": ic,
            "gate2_pass": g2_pass,
            "gate3_ir": ir_corr,
            "gate3_ir_reported": meta.get("ir_reported"),
            "gate3_pass": g3_pass,
            "gate4_sharpe_corrected": sr_pt,
            "gate4_sharpe_reported_buggy": meta.get("sharpe_reported"),
            "gate4_pass": g4_pass,
            "gate5a_dsr_corrected": dsr_p_corr,
            "gate5a_dsr_reported_buggy": meta.get("dsr_reported"),
            "gate5a_pass": g5a_pass,
            "gate5b_null_p": null_p,
            "gate5b_pass": g5b_pass,
            "gate5c_pbo": pbo,
            "gate5c_pass": g5c_pass,
            "gates_passed": gates_passed,
            "verdict": verdict,
            "n_paths": res["n_paths"],
            "n_trades": n_obs,
        }
        rows.append(row)
        auc_str = f"{auc:.4f}" if auc is not None else "N/A"
        ic_str = f"{ic:.4f}" if ic is not None else "N/A"
        sh_rep_str = f"{meta.get('sharpe_reported'):.4f}" if meta.get('sharpe_reported') is not None else "N/A"
        log.info(f"  AUC={auc_str} IC={ic_str} IR_corr={ir_corr:.4f}")
        log.info(f"  Sharpe corrected={sr_pt:.4f} (orig reported={sh_rep_str}) "
                 f"[{'PASS' if g4_pass else 'FAIL'}]")
        log.info(f"  DSR corrected p={dsr_p_corr:.4f}  null_p={null_p} pbo={pbo}")
        log.info(f"  GATES PASSED: {gates_passed}/5  → {verdict}")

    # 4. Save corrected gates CSV
    out_df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "corrected_gates.csv"
    out_df.to_csv(out_csv, index=False)
    log.info("Wrote %s", out_csv)

    # 5. Recommendation logic
    log.info("=" * 70)
    log.info("RECOMMENDATION LOGIC")
    log.info("=" * 70)
    max_gates = out_df["gates_passed"].max()
    n_passing_3plus = (out_df["gates_passed"] >= 3).sum()
    log.info(f"Max gates passed across all (run × combo): {max_gates}")
    log.info(f"Number of (run × combo) entries passing 3+ gates: {n_passing_3plus}")
    if max_gates <= 2:
        path_rec = "Road A (all candidates still ≤2 gates)"
    elif max_gates >= 3 and out_df["gates_passed"].min() <= 2:
        path_rec = "Mixed → barrier sweep or Road B"
    else:
        path_rec = "ship-ready (≥3 gates)"
    log.info(f"Locked policy → {path_rec}")

    log.info("Total runtime: %.2fs", time.time() - t0)
    return out_df


if __name__ == "__main__":
    main()
