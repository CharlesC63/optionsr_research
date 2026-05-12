"""Tests for the Bucket A leak-scope audit module."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path("/home/user/workspace/optionsr_research")
sys.path.insert(0, str(REPO_ROOT / "src"))

from optionsr_research.buckets.bucket_a import leak_scope_audit as lsa  # noqa: E402


def test_classify_tr_slot_0_is_leak_low():
    r = lsa.classify_column("tr__tr_value_0")
    assert r["classification"] == "LEAK_LOW"
    assert r["family"] == "tr_slot"
    assert r["leak_window_max_days"] == 0


def test_classify_tr_slot_4_is_leak_high_month():
    r = lsa.classify_column("tr__tr_falling_4")
    assert r["classification"] == "LEAK_HIGH"
    assert r["leak_window_max_days"] == 20


def test_classify_tr_slot_5_quarter():
    r = lsa.classify_column("tr__tr_state_bullish_5")
    assert r["classification"] == "LEAK_HIGH"
    assert r["leak_window_max_days"] == 60


def test_classify_tr_aggregate_is_leak_high():
    r = lsa.classify_column("tr__tr_signed_state")
    assert r["classification"] == "LEAK_HIGH"
    assert r["family"] == "tr_aggregate"


def test_classify_sr_slot_3_is_leak_high_week():
    r = lsa.classify_column("sr__sr_hist_3")
    assert r["classification"] == "LEAK_HIGH"
    assert r["leak_window_max_days"] == 4


def test_classify_sr_slot_0_is_leak_low():
    r = lsa.classify_column("sr__sr_state_0")
    assert r["classification"] == "LEAK_LOW"


def test_classify_qp_proj_is_leak_high():
    r = lsa.classify_column("qp__proj_h2")
    assert r["classification"] == "LEAK_HIGH"
    assert r["family"] == "qp_projection"


def test_classify_qp_period_open_is_clean():
    r = lsa.classify_column("qp__period_open")
    assert r["classification"] == "CLEAN"


def test_classify_qp_h1_is_clean():
    # h1 = p_open * (1 + ave_up_PREV/100); both inputs known at period start.
    r = lsa.classify_column("qp__h1")
    assert r["classification"] == "CLEAN"


def test_classify_qp_dist_is_clean():
    r = lsa.classify_column("qp__dist_h2_pct")
    assert r["classification"] == "CLEAN"


def test_classify_b3_ema_8_is_clean():
    r = lsa.classify_column("b3__ema_8")
    assert r["classification"] == "CLEAN"


def test_classify_sqz_u_squeeze_type_is_clean():
    r = lsa.classify_column("sqz_u__squeeze_type")
    assert r["classification"] == "CLEAN"


def test_classify_regime_gate_is_clean():
    r = lsa.classify_column("regime_bucket_a_gate")
    assert r["classification"] == "CLEAN"


def test_classify_ret_1d_is_clean():
    r = lsa.classify_column("ret_1d")
    assert r["classification"] == "CLEAN"


def test_classify_ticker_is_clean():
    r = lsa.classify_column("ticker")
    assert r["family"] == "panel_index"


def test_gate_verdict_go_when_all_clean():
    cols = [
        "b3__ema_8", "b3__ema_21", "b3__ema_34", "b3__ema_55",
        "regime_bucket_a_gate", "sqz_u__squeeze_type", "sqz_u__is_squeeze_over",
    ]
    inv = lsa.build_inventory(cols)
    v = lsa.gate_verdict(inv)
    assert v["verdict"] == "GO"
    assert v["any_leak_high"] is False
    assert v["pilot_1_rerun_invalidated"] is False


def test_gate_verdict_no_go_if_squeeze_type_were_leaked():
    # Inject a synthetic LEAK_HIGH on a gate input and check NO_GO is raised.
    cols = ["sqz_u__squeeze_type"]
    inv = lsa.build_inventory(cols)
    inv.loc[inv["column_name"] == "sqz_u__squeeze_type", "classification"] = "LEAK_HIGH"
    v = lsa.gate_verdict(inv)
    assert v["verdict"] == "NO_GO"
    assert v["pilot_1_rerun_invalidated"] is True


def test_class_counts_sums_to_total():
    inv = lsa.build_inventory(["b3__ema_8", "tr__tr_falling_4", "sr__sr_state_0", "made_up_xyz"])
    c = lsa.class_counts(inv)
    assert c["TOTAL"] == 4
    assert c["LEAK_HIGH"] >= 1
    assert c["LEAK_LOW"] >= 1
    assert c["CLEAN"] >= 1
    assert c["UNKNOWN"] >= 1


def test_run_audit_smoke(tmp_path):
    # Use a tiny synthetic matrix path for the smoke test.
    df = pd.DataFrame({
        "ticker": ["A"],
        "date": [pd.Timestamp("2025-01-01")],
        "tr__tr_falling_4": [0.1],
        "b3__ema_8": [100.0],
        "sqz_u__squeeze_type": [2],
    })
    mp = tmp_path / "mini.parquet"
    df.to_parquet(mp)
    out = lsa.run_audit(matrix_path=mp, out_dir=tmp_path / "audit")
    assert out["n_columns"] == 5
    assert (tmp_path / "audit" / "column_inventory.parquet").exists()
    assert (tmp_path / "audit" / "gate_verdict.json").exists()
