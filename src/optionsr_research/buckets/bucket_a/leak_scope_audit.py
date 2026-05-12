"""Bucket A leak-scope audit — Step 1 of recovery plan.

Pure measurement and code-inspection module. Classifies every column of the
feature matrix into one of four leak buckets and renders a GO / NO-GO verdict
on the Bucket A hard gate.

Pilot 2.5 located a look-ahead leak in
`optionsr_research.indicators._helpers.resample_higher_period`. The helper
resamples a daily OHLC frame to a higher period with `close = "last"` and then
broadcasts the period-grain values back to every intra-period daily bar via
`period_index`. Without a `shift(1)` at the broadcast step, every bar inside a
period carries the period's terminal close, which is a future value from
bar t's perspective for all bars except the period's last.

Two callers of the helper produce LEAK_HIGH output:
  - `trend_rotation.compute_trend_rotation` (the `tr_*` family) on TF_LIST
    `["DAY", "TWO_DAYS", "THREE_DAYS", "W", "M", "Q"]`.
  - `squeeze_rotation_multi_tf.compute_squeeze_rotation_multi_tf` (the `sr_*`
    family) on the same TF_LIST.

A third caller, `quant_pivots.compute` (the `qp_*` family), uses the helper
but consumes only the period OPEN (known at the period's first bar) and the
PRIOR period's close (`p_*_prev`). Its leak surface is restricted to the five
`proj_*` projection columns that ARE built from `p_close` (this period's
terminal close).

Classification scheme:
  - LEAK_HIGH: feature aggregates or broadcasts a TF coarser than DAY through
    the bugged helper. Slot 0 (DAY) is trivially clean. Slots 1..5
    (TWO_DAYS, THREE_DAYS, W, M, Q) all leak.
  - LEAK_LOW: slot-0 outputs of the bugged helper. The helper still runs the
    broadcast at DAY grain but the period contains exactly one bar so the
    broadcast is a no-op. Verified by inspection.
  - CLEAN: features computed on the daily-grain frame with no resample, or
    purely backward-shifted period statistics (`*_prev`).
  - UNKNOWN: source code did not yield a definitive classification within the
    audit budget. Flagged for follow-up.

The module does NOT propose fixes and does NOT touch any ML pipeline.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd


# ---------------------------------------------------------------------------
# Family rules — derived from manual inspection of the indicator source.
# Each rule maps a (prefix, suffix-or-exact-name) pattern to a classification.
# ---------------------------------------------------------------------------

REPO_ROOT = Path("/home/user/workspace/optionsr_research")
MATRIX_PATH = REPO_ROOT / "feature_matrix_v3_regime_expanded.parquet"
AUDIT_DIR = REPO_ROOT / "bucket_a" / "leak_audit"


# Bucket A hard-gate input columns (per pilot_1_baseline.hard_gate).
GATE_INPUT_COLUMNS = (
    "b3__ema_8",
    "b3__ema_21",
    "b3__ema_34",
    "b3__ema_55",
    "ema_89_derived",       # derived inline in pilot_1_baseline.derive_ema_89_and_atr_21
    "atr_21_derived",       # derived inline in pilot_1_baseline.derive_ema_89_and_atr_21
    "close",                # raw OHLC
    "regime_bucket_a_gate",
    "sqz_u__squeeze_type",
    "sqz_u__is_squeeze_over",
)


# Slot-suffixed column families produced by the two leaky multi-TF indicators.
# Slot i in {0..5} maps to TF_LIST[i] = [DAY, TWO_DAYS, THREE_DAYS, W, M, Q].
LEAKY_SLOT_PREFIXES = (
    "tr__tr_value_",       # tr__tr_value_0 .. tr__tr_value_5
    "tr__tr_value_",       # _prev variants handled below
    "tr__tr_rising_",
    "tr__tr_falling_",
    "tr__tr_state_bullish_",
    "tr__tr_state_bearish_",
    "sr__sr_hist_",
    "sr__sr_state_",
    "sr__sr_bullaccel_",
    "sr__sr_bulldecel_",
    "sr__sr_bearaccel_",
    "sr__sr_beardecel_",
)


# tr_/sr_ aggregate columns sum across all six slots and therefore inherit
# the worst-slot leak whenever any leaked slot contributes.
TR_AGGREGATES = (
    "tr__tr_sum_p", "tr__tr_sum_n", "tr__tr_signed_state",
    "tr__tr_state_neutral", "tr__tr_bullish_entry", "tr__tr_bearish_entry",
    # State buckets — column suffix is a threshold label (6/5/4), NOT a slot.
    # The bucket is true when sum_p equals threshold across slots 0..N-1, so it
    # aggregates over the leaked slots 1..5 and inherits LEAK_HIGH.
    "tr__tr_state_bullish_6", "tr__tr_state_bullish_5", "tr__tr_state_bullish_4",
    "tr__tr_state_bearish_6", "tr__tr_state_bearish_5", "tr__tr_state_bearish_4",
)
SR_AGGREGATES = (
    "sr__sr_sum_p", "sr__sr_sum_n", "sr__sr_sum_pf", "sr__sr_sum_nf",
    "sr__sr_strict_bull_6", "sr__sr_strict_bull_5", "sr__sr_strict_bull_4",
    "sr__sr_strict_bear_6", "sr__sr_strict_bear_5", "sr__sr_strict_bear_4",
    "sr__sr_loose_bull_6", "sr__sr_loose_bull_5", "sr__sr_loose_bull_4",
    "sr__sr_loose_bear_6", "sr__sr_loose_bear_5", "sr__sr_loose_bear_4",
    "sr__sr_strict_signed", "sr__sr_loose_signed", "sr__sr_strictness_gap",
)


# Quant Pivots — qp__* columns. Most use period OPEN (known at period start)
# or PRIOR period close (`*_prev`) and are leak-free. The five projection
# columns use THIS period's close (`p_close`) and therefore leak through the
# adapter's default analysis_period (MONTH) until the helper is patched.
QP_LEAK_HIGH_COLS = (
    "qp__proj_open",
    "qp__proj_h1",
    "qp__proj_h2",
    "qp__proj_l1",
    "qp__proj_l2",
)
QP_CLEAN_COLS = (
    "qp__period_open",
    "qp__period_count",
    "qp__analysis_period",
    "qp__up_pct",
    "qp__down_pct",
    "qp__ave_up",
    "qp__up_sd",
    "qp__ave_down",
    "qp__down_sd",
    "qp__h1", "qp__h2", "qp__l1", "qp__l2",
    "qp__dist_h1_pct", "qp__dist_h2_pct", "qp__dist_l1_pct", "qp__dist_l2_pct",
    "qp__above_h1", "qp__above_h2", "qp__below_l1", "qp__below_l2",
    "qp__just_crossed_above_h2", "qp__just_crossed_below_l2",
    "qp__roll_close_above_h1", "qp__roll_close_above_h2",
    "qp__roll_close_below_l1", "qp__roll_close_below_l2",
    "qp__roll_touch_above_h1", "qp__roll_touch_above_h2",
    "qp__roll_touch_below_l1", "qp__roll_touch_below_l2",
    "qp__insufficient_data",
)


# Prefix-level family map for daily-grain indicators with NO resample call.
# Verified by `grep -c "resample_higher_period"` returning 0.
CLEAN_PREFIXES = {
    "b3": "b3_ensemble.compute — pure daily-grain MACD/EMA/SMA/Big3 features.",
    "ema": "ema_fib_stack.compute — pure daily EMAs [8,13,21,34,55,89] and derived stack states.",
    "hilo": "hi_lo_pro.compute — daily-grain Hi-Lo Pro indicator (no resample).",
    "momcont": "momentum_continuation.compute — daily-grain MACD continuation features.",
    "raf": "ready_aim_fire.compute — daily-grain RAF state machine (no resample).",
    "rev": "reversal_signals.compute — daily-grain reversal flags.",
    "sqz_u": "squeeze_ultra.compute — daily-grain Squeeze Ultra (single-TF; no resample).",
    "ten_x": "ten_x_bars.compute — daily-grain 10X bars (no resample).",
}


def _tr_or_sr_slot_classification(col: str) -> tuple[str, int | None]:
    """Return (classification, slot_index) for a tr__/sr__ column with a slot suffix."""
    # Accept names like tr__tr_value_3, tr__tr_value_3_prev, sr__sr_state_4, etc.
    parts = col.split("_")
    # Find the trailing integer (allowing _prev suffix).
    if col.endswith("_prev"):
        stem = col[: -len("_prev")]
    else:
        stem = col
    try:
        slot = int(stem.rsplit("_", 1)[-1])
    except ValueError:
        return ("UNKNOWN", None)
    if slot == 0:
        return ("LEAK_LOW", slot)
    if slot in (1, 2, 3, 4, 5):
        return ("LEAK_HIGH", slot)
    return ("UNKNOWN", slot)


def _slot_to_tf(slot: int) -> str:
    return ["DAY", "TWO_DAYS", "THREE_DAYS", "W", "M", "Q"][slot] if 0 <= slot <= 5 else "UNKNOWN"


def _slot_leak_window_days(slot: int) -> int:
    # Conservative trading-day estimates per Pilot 2.5 root-cause analysis.
    return {0: 0, 1: 1, 2: 2, 3: 4, 4: 20, 5: 60}.get(slot, 0)


def classify_column(col: str) -> dict:
    """Classify a single feature-matrix column.

    Returns a dict with keys:
      column_name, family, classification, leak_window_max_days,
      code_reference, notes.
    """
    # 1. Identity / panel index columns.
    if col in ("ticker", "date"):
        return {
            "column_name": col,
            "family": "panel_index",
            "classification": "CLEAN",
            "leak_window_max_days": 0,
            "code_reference": "panel index — not a feature",
            "notes": "join key, not derived from price",
        }

    # 2. Raw OHLC and v1 baseline features (no prefix, computed in adapter).
    NO_PREFIX_CLEAN = {
        "ret_1d", "ret_5d", "ret_10d", "ret_20d",
        "rv_5d", "rv_20d", "rv_60d",
        "atr_14", "hi_lo_range_5d", "gap_pct",
        "ma_dist_20", "ma_dist_50", "ma_dist_200", "ma_ratio_50_200",
        "ema_stack_score", "rsi_14", "rsi_14_z20", "bb_pct_b",
        "vol_z20", "dollar_vol_z20", "obv_slope_20", "vol_ratio_5_20",
        "bb_width_z", "kc_width", "squeeze_on",
        "mom_5_20", "consec_up_streak",
        "fd_close_d04", "fd_close_d05", "fd_logvol_d04",
    }
    if col in NO_PREFIX_CLEAN:
        return {
            "column_name": col,
            "family": "v1_baseline",
            "classification": "CLEAN",
            "leak_window_max_days": 0,
            "code_reference": "orats_adapter/adapter_v2.py::_v1_baseline_features",
            "notes": "daily-grain price / vol / regime / FD primitives",
        }

    # 3. Regime tuple columns.
    REGIME_CLEAN = {
        "regime_vol_level", "regime_trajectory", "regime_trend",
        "regime_bucket_a_gate", "regime_long_gamma",
        "vix_pctile_252", "spx_rv_20d", "spx_rv_traj_10d", "spx_ema_trend_signal",
    }
    if col in REGIME_CLEAN:
        return {
            "column_name": col,
            "family": "regime_tuple",
            "classification": "CLEAN",
            "leak_window_max_days": 0,
            "code_reference": "optionsr_research/features/regime_tuple.py::compute_regime_tuple",
            "notes": "daily VIX/SPX rolling stats; no resample_higher_period call",
        }

    # 4. ORATS options-positioning and UW-equivalent features (no resample call).
    OPTIONS_NO_PREFIX = {
        "put_wall_distance_pct", "massive_volume", "gex_skew_strike_weighted",
        "interpolated_iv_5d", "vanna_wall_distance_pct", "gex",
        "charm_wall_distance_pct", "risk_reversal_25d", "max_delta_distance_pct",
        "call_wall_strike_change_1d", "call_wall_distance_pct",
        "gamma_flip_distance_pct", "max_delta_strike", "vol_risk_prem",
        "call_wall_strike", "butterfly_25d", "call_wall_oi",
        "charm_wall_strike", "max_gex_strike", "vpoc_daily",
        "zero_gamma_strike", "greek_flow", "iv_term_curvature",
        "gex_above_spot_5pct", "iv_rank", "at_put_wall",
        "zero_gamma_strike_change_1d", "gamma_concentration_top5_pct",
        "iv_skew_25d", "max_delta_strike_change_1d", "at_pin_strike",
        "at_call_wall", "put_wall_strike", "gex_below_spot_5pct",
        "vanna_wall_strike", "put_wall_oi",
    }
    if col in OPTIONS_NO_PREFIX:
        return {
            "column_name": col,
            "family": "orats_options",
            "classification": "CLEAN",
            "leak_window_max_days": 0,
            "code_reference": "optionsr_research/features/options_positioning.py + uw_equivalents.py",
            "notes": "ORATS per-day chain stats; daily granularity; no resample_higher_period call",
        }

    # 5. tr__* family.
    if col.startswith("tr__"):
        if col in TR_AGGREGATES:
            # Aggregate over slots 0..5; any leak in slots 1..5 contaminates output.
            return {
                "column_name": col,
                "family": "tr_aggregate",
                "classification": "LEAK_HIGH",
                "leak_window_max_days": 60,
                "code_reference": "optionsr_research/indicators/trend_rotation.py::compute_trend_rotation",
                "notes": "sums per-TF flags across slots 0..5 (W/M/Q broadcasts leak)",
            }
        cls, slot = _tr_or_sr_slot_classification(col)
        return {
            "column_name": col,
            "family": "tr_slot",
            "classification": cls,
            "leak_window_max_days": _slot_leak_window_days(slot) if slot is not None else 0,
            "code_reference": "optionsr_research/indicators/trend_rotation.py::_compute_per_tf_value",
            "notes": f"slot {slot} TF={_slot_to_tf(slot) if slot is not None else 'UNKNOWN'} — broadcasts period close via resample_higher_period",
        }

    # 6. sr__* family.
    if col.startswith("sr__"):
        if col in SR_AGGREGATES:
            return {
                "column_name": col,
                "family": "sr_aggregate",
                "classification": "LEAK_HIGH",
                "leak_window_max_days": 60,
                "code_reference": "optionsr_research/indicators/squeeze_rotation_multi_tf.py::compute_squeeze_rotation_multi_tf",
                "notes": "sums state codes across slots 0..5 (W/M/Q broadcasts leak)",
            }
        cls, slot = _tr_or_sr_slot_classification(col)
        return {
            "column_name": col,
            "family": "sr_slot",
            "classification": cls,
            "leak_window_max_days": _slot_leak_window_days(slot) if slot is not None else 0,
            "code_reference": "optionsr_research/indicators/squeeze_rotation_multi_tf.py::_compute_per_tf_histogram",
            "notes": f"slot {slot} TF={_slot_to_tf(slot) if slot is not None else 'UNKNOWN'} — broadcasts hEst via resample_higher_period",
        }

    # 7. qp__* family — partial leak (only projection columns).
    if col.startswith("qp__"):
        if col in QP_LEAK_HIGH_COLS:
            return {
                "column_name": col,
                "family": "qp_projection",
                "classification": "LEAK_HIGH",
                "leak_window_max_days": 20,
                "code_reference": "optionsr_research/indicators/quant_pivots.py (proj_open = p_close broadcast)",
                "notes": "uses THIS period's terminal close via resample_higher_period broadcast (analysis_period=MONTH default)",
            }
        if col in QP_CLEAN_COLS:
            return {
                "column_name": col,
                "family": "qp_clean",
                "classification": "CLEAN",
                "leak_window_max_days": 0,
                "code_reference": "optionsr_research/indicators/quant_pivots.py",
                "notes": "uses period OPEN (known at period start) or prior-period close (p_*_prev); leak-free under helper bug",
            }
        return {
            "column_name": col,
            "family": "qp_unknown",
            "classification": "UNKNOWN",
            "leak_window_max_days": 0,
            "code_reference": "optionsr_research/indicators/quant_pivots.py",
            "notes": "qp__ column not in QP_LEAK_HIGH_COLS or QP_CLEAN_COLS — flagged for follow-up",
        }

    # 8. Clean prefix families.
    if "__" in col:
        prefix = col.split("__")[0]
        if prefix in CLEAN_PREFIXES:
            return {
                "column_name": col,
                "family": prefix,
                "classification": "CLEAN",
                "leak_window_max_days": 0,
                "code_reference": CLEAN_PREFIXES[prefix],
                "notes": "indicator does NOT call resample_higher_period (verified by grep)",
            }

    # 9. Fallback.
    return {
        "column_name": col,
        "family": "unknown",
        "classification": "UNKNOWN",
        "leak_window_max_days": 0,
        "code_reference": "unclassified",
        "notes": "no rule matched — flag for manual follow-up",
    }


def build_inventory(columns: Iterable[str]) -> pd.DataFrame:
    """Build the full column-level leak inventory."""
    rows = [classify_column(c) for c in columns]
    return pd.DataFrame(rows)


def gate_verdict(inventory: pd.DataFrame) -> dict:
    """Render a GO / NO-GO verdict on the Bucket A hard gate.

    Gate conditions (per pilot_1_baseline.hard_gate):
      1. EMA stack ascending:    b3__ema_8 > b3__ema_21 > b3__ema_34 > b3__ema_55 > ema_89_derived
      2. Keltner pullback zone:  |close - b3__ema_21| <= 1.0 * atr_21_derived
      3. Regime gate:            regime_bucket_a_gate == True
      4. Squeeze compression:    sqz_u__squeeze_type >= 2 AND sqz_u__is_squeeze_over == 0
    """
    by_col = inventory.set_index("column_name")["classification"].to_dict()

    def _cls(c: str) -> str:
        return by_col.get(c, "MISSING")

    conditions = {
        "ema_stack": {
            "inputs": ["b3__ema_8", "b3__ema_21", "b3__ema_34", "b3__ema_55", "ema_89_derived"],
        },
        "keltner_zone": {
            "inputs": ["close", "b3__ema_21", "atr_21_derived"],
        },
        "regime_gate": {
            "inputs": ["regime_bucket_a_gate"],
        },
        "squeeze_compression": {
            "inputs": ["sqz_u__squeeze_type", "sqz_u__is_squeeze_over"],
        },
    }

    for name, c in conditions.items():
        inputs = c["inputs"]
        # close, ema_89_derived, atr_21_derived are NOT matrix columns — they are
        # produced inline by pilot_1_baseline from the raw OHLC panel. Mark them
        # CLEAN with explicit code reference.
        derived_clean = {"close", "ema_89_derived", "atr_21_derived"}
        cls_per_input = {}
        for i in inputs:
            if i in derived_clean:
                cls_per_input[i] = "CLEAN"
            else:
                cls_per_input[i] = _cls(i)
        c["classification_per_input"] = cls_per_input
        c["worst"] = (
            "LEAK_HIGH" if "LEAK_HIGH" in cls_per_input.values()
            else "LEAK_LOW" if "LEAK_LOW" in cls_per_input.values()
            else "UNKNOWN" if "UNKNOWN" in cls_per_input.values()
            else "MISSING" if "MISSING" in cls_per_input.values()
            else "CLEAN"
        )

    any_leak = any(c["worst"] in ("LEAK_HIGH", "LEAK_LOW") for c in conditions.values())
    any_unknown = any(c["worst"] == "UNKNOWN" for c in conditions.values())
    any_missing = any(c["worst"] == "MISSING" for c in conditions.values())
    verdict = "NO_GO" if any_leak or any_missing else ("GO_WITH_CAVEATS" if any_unknown else "GO")

    return {
        "verdict": verdict,
        "any_leak_high": any(c["worst"] == "LEAK_HIGH" for c in conditions.values()),
        "any_leak_low": any(c["worst"] == "LEAK_LOW" for c in conditions.values()),
        "any_unknown": any_unknown,
        "any_missing": any_missing,
        "conditions": conditions,
        "pilot_1_rerun_invalidated": any(c["worst"] in ("LEAK_HIGH",) for c in conditions.values()),
    }


def class_counts(inventory: pd.DataFrame) -> dict:
    """Top-line counts across the inventory."""
    counts = inventory["classification"].value_counts().to_dict()
    for k in ("LEAK_HIGH", "LEAK_LOW", "CLEAN", "UNKNOWN"):
        counts.setdefault(k, 0)
    counts["TOTAL"] = int(inventory.shape[0])
    return {k: int(v) for k, v in counts.items()}


def run_audit(matrix_path: Path = MATRIX_PATH, out_dir: Path = AUDIT_DIR) -> dict:
    """End-to-end audit: load matrix columns, build inventory, render verdict."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = pd.read_parquet(matrix_path).columns.tolist()
    inv = build_inventory(cols)
    inv.to_parquet(out_dir / "column_inventory.parquet")
    verdict = gate_verdict(inv)
    counts = class_counts(inv)
    summary = {
        "matrix_path": str(matrix_path),
        "n_columns": int(inv.shape[0]),
        "class_counts": counts,
        "gate_verdict": verdict,
    }
    (out_dir / "gate_verdict.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    s = run_audit()
    print(json.dumps(s, indent=2, default=str))
