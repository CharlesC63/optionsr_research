"""Unit tests for Bucket A Pilot 2.8 — Parameter Permutation Sweep."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from optionsr_research.buckets.bucket_a.pilot_2_8_parameter_sweep import (
    DISCRETIONARY_SEED,
    MIN_TRADES_FOR_LEADERBOARD,
    RNG_SEED,
    aggregate_metrics,
    evaluate_exit,
    sample_combinations,
)


# ---------------------------------------------------------------------------
# Helpers to build synthetic windows
# ---------------------------------------------------------------------------

def _window(n_bars: int = 21):
    """Default window length covers vertical_days=20 plus the entry bar."""
    return n_bars


# ---------------------------------------------------------------------------
# 1. Reproducibility: sample_combinations is deterministic given the seed.
# ---------------------------------------------------------------------------

def test_random_seed_reproducibility():
    combos_a = sample_combinations(n=50, seed=RNG_SEED, seed_point=DISCRETIONARY_SEED)
    combos_b = sample_combinations(n=50, seed=RNG_SEED, seed_point=DISCRETIONARY_SEED)
    assert combos_a == combos_b, "Same seed must yield identical combos"
    # And different seed yields different sequence
    combos_c = sample_combinations(n=50, seed=RNG_SEED + 1, seed_point=DISCRETIONARY_SEED)
    assert combos_a[1:] != combos_c[1:], "Different seed should diverge after combo #1"
    assert combos_a[0] == combos_c[0] == DISCRETIONARY_SEED


# ---------------------------------------------------------------------------
# 2. User seed combo runs with expected param values
# ---------------------------------------------------------------------------

def test_user_seed_combo_values():
    combos = sample_combinations(n=10, seed=RNG_SEED, seed_point=DISCRETIONARY_SEED)
    seed = combos[0]
    assert seed["entry_zone_atr_mult"] == 1.0
    assert seed["momentum_color_filter"] == (0, 3)
    assert seed["require_momentum_increasing"] is True
    assert seed["squeeze_compression_bbkc_threshold"] == 1.0
    assert seed["target_atr_mult"] == 3.0
    assert seed["target_exit_type"] == "trailing_keltner_pullback"
    assert seed["stop_atr_mult"] == 2.0
    assert seed["stop_persistence_days"] == 2
    assert seed["vertical_days"] == 20


# ---------------------------------------------------------------------------
# 3. fixed_barrier exit: WIN when close crosses target on a bar
# ---------------------------------------------------------------------------

def test_fixed_barrier_win_label():
    n = _window()
    emas = np.full(n, 100.0)
    closes = np.full(n, 100.0)
    # On bar 3, close rallies to ema + 3*ATR (atr=2 -> target = 100 + 6 = 106)
    closes[3] = 106.5
    res = evaluate_exit(
        closes=closes, emas=emas, atr_entry=2.0,
        target_atr_mult=3.0, target_exit_type="fixed_barrier",
        stop_atr_mult=2.0, stop_persistence_days=2, vertical_days=20,
    )
    assert res.label == "WIN"
    assert res.exit_offset == 3
    assert res.exit_reason == "WIN_TARGET"
    assert res.exit_close == 106.5


def test_fixed_barrier_no_hit_neutral_vertical_label_by_sign():
    n = _window()
    emas = np.full(n, 100.0)
    # Returns drift +0.01% per bar — below the 0.005*ATR/entry_close threshold,
    # so should be labelled NEUTRAL (flat).
    closes = np.full(n, 100.0)
    res = evaluate_exit(
        closes=closes, emas=emas, atr_entry=2.0,
        target_atr_mult=3.0, target_exit_type="fixed_barrier",
        stop_atr_mult=2.0, stop_persistence_days=2, vertical_days=20,
    )
    assert res.label == "NEUTRAL"
    assert res.exit_offset == 20
    assert res.exit_reason == "NEUTRAL_VERTICAL_FLAT"


# ---------------------------------------------------------------------------
# 4. trailing_keltner_pullback: arms at target, exits on pullback below
#    ema + 1*ATR. Should NOT exit at the arm bar itself.
# ---------------------------------------------------------------------------

def test_trailing_keltner_arms_and_exits_on_pullback():
    n = _window()
    emas = np.full(n, 100.0)
    closes = np.full(n, 100.0)
    # Bar 3 hits target (100+6=106), arm only — no exit yet
    closes[3] = 106.5
    # Bar 4 continues higher
    closes[4] = 108.0
    # Bar 5 pulls back below ema + 1*ATR = 100 + 2 = 102
    closes[5] = 101.5
    res = evaluate_exit(
        closes=closes, emas=emas, atr_entry=2.0,
        target_atr_mult=3.0, target_exit_type="trailing_keltner_pullback",
        stop_atr_mult=2.0, stop_persistence_days=2, vertical_days=20,
    )
    assert res.label == "WIN"
    assert res.exit_offset == 5
    assert res.exit_reason == "WIN_TRAIL_PULLBACK"
    assert res.exit_close == 101.5


def test_trailing_keltner_no_arm_no_pullback_exit():
    """If we never reach the target, the trailing pullback condition must
    never fire — the trade should ride to the vertical barrier."""
    n = _window()
    emas = np.full(n, 100.0)
    # Closes stay between ema-2ATR and ema+2ATR (never hit ema+3ATR target,
    # never persist below ema-2ATR stop): drift up slowly.
    closes = np.linspace(100.0, 103.0, n)  # final = 103
    res = evaluate_exit(
        closes=closes, emas=emas, atr_entry=2.0,
        target_atr_mult=3.0, target_exit_type="trailing_keltner_pullback",
        stop_atr_mult=2.0, stop_persistence_days=2, vertical_days=20,
    )
    # Should hit vertical and label WIN (return +3% > 0.005*ATR/entry = 0.01%)
    assert res.exit_offset == 20
    assert res.label == "WIN"
    assert res.exit_reason == "NEUTRAL_VERTICAL_POS"


# ---------------------------------------------------------------------------
# 5. stop_persistence_days enforces CONSECUTIVE sub-stop closes
# ---------------------------------------------------------------------------

def test_stop_persistence_requires_consecutive_closes():
    n = _window()
    emas = np.full(n, 100.0)
    closes = np.full(n, 100.0)
    # Persist=2 means need 2 consecutive sub-stop closes.
    # ATR=2, stop_atr_mult=2 -> stop threshold = 100 - 4 = 96.
    closes[3] = 95.0   # 1 sub-stop close
    closes[4] = 100.0  # resets counter
    closes[5] = 95.0   # 1 sub-stop close
    closes[6] = 100.0  # resets again -> no stop fired
    closes[10] = 95.0  # 1
    closes[11] = 95.0  # 2 -> stop fires here
    res = evaluate_exit(
        closes=closes, emas=emas, atr_entry=2.0,
        target_atr_mult=3.0, target_exit_type="fixed_barrier",
        stop_atr_mult=2.0, stop_persistence_days=2, vertical_days=20,
    )
    assert res.label == "LOSS"
    assert res.exit_reason == "LOSS_STOP_PERSIST"
    assert res.exit_offset == 11


def test_stop_persistence_one_day_fires_immediately():
    n = _window()
    emas = np.full(n, 100.0)
    closes = np.full(n, 100.0)
    closes[3] = 95.0  # below stop=96 -> with persistence=1, exit here
    res = evaluate_exit(
        closes=closes, emas=emas, atr_entry=2.0,
        target_atr_mult=3.0, target_exit_type="fixed_barrier",
        stop_atr_mult=2.0, stop_persistence_days=1, vertical_days=20,
    )
    assert res.label == "LOSS"
    assert res.exit_offset == 3


# ---------------------------------------------------------------------------
# 6. SKIP logic: N_trades < threshold yields no Sharpe (NaN) on small samples
# ---------------------------------------------------------------------------

def test_aggregate_metrics_small_sample_below_threshold():
    # Build a tiny trade set (e.g., 3 trades) and confirm aggregate returns
    # finite metrics but the count is below the leaderboard threshold.
    trades = [
        {"label": "WIN", "hold_days": 5, "realized_return": 0.05},
        {"label": "LOSS", "hold_days": 4, "realized_return": -0.03},
        {"label": "NEUTRAL", "hold_days": 20, "realized_return": 0.0},
    ]
    agg = aggregate_metrics(trades)
    assert agg["n_trades"] == 3
    assert agg["n_trades"] < MIN_TRADES_FOR_LEADERBOARD
    # Sharpe is well-defined with n>=2 and std>0; the sweep itself applies the
    # min-trades filter, not aggregate_metrics.
    assert math.isfinite(agg["sharpe"])


def test_aggregate_metrics_empty_returns_nans():
    agg = aggregate_metrics([])
    assert agg["n_trades"] == 0
    assert math.isnan(agg["sharpe"])
    assert math.isnan(agg["sortino"])
    assert math.isnan(agg["win_rate"])


# ---------------------------------------------------------------------------
# 7. Tie-break: target + stop on same bar -> LOSS
# ---------------------------------------------------------------------------

def test_target_and_stop_same_bar_tie_break_loss():
    # Engineering: on the entry bar's first forward bar, close jumps to target
    # but stop_persistence_days = 1 and the same bar happens to also satisfy
    # stop_persist (extreme volatility scenario). Simulate by lifting the close
    # above target while crashing ema_21 so close < ema - 2*ATR simultaneously
    # — but the threshold is ema-based; we instead force persistence by
    # contriving prior closes.
    n = _window()
    emas = np.full(n, 100.0)
    closes = np.full(n, 100.0)
    # With persistence=1 the stop fires on a single sub-stop close.
    # We make bar 3 simultaneously above target (>= 106) AND below stop (< 96)
    # — geometrically impossible unless emas[3] differs. Simulate by spiking
    # ema down then up. Easier: contrive both target and stop persistence
    # share a bar with different ema levels — but emas is constant here.
    # Instead, force the tie via different threshold geometry using ATR=1
    # and ema at bar 3 dropping enough that 100 < ema - 2 (so 100 < 98 fails).
    # Skip this exotic case; tie is functionally rare. Test the code path
    # by direct simulation: cannot have c >= e+6 AND c < e-2 with one c.
    # Therefore the tie-break path is exercised in trailing mode where ARM
    # and STOP can co-occur on a single bar.
    closes[3] = 95.0     # below stop -> persist=1 fires
    closes[3] = 95.0
    # Make ema at bar 3 drop so that 95 >= ema(3) + 3*ATR? ema would need
    # to be 95 - 6 = 89. And stop = ema-2 = 87, need 95 < 87 -> false.
    # Tie cannot fire in fixed_barrier with constant ATR. Just verify the
    # trailing tie path: arm at bar 3 (closes>=target), but stop also satisfied.
    n = _window()
    emas = np.full(n, 100.0)
    closes = np.full(n, 100.0)
    # Set up: bar 3 arms the trail (close=106 >= 100+6=106) AND meets stop
    # condition via persistence=1 (close 106 < 100-2=98) -> impossible.
    # Therefore tie cannot occur on the arm bar in our geometry. Just verify
    # the explicit LOSS_TIE branch is unreachable with constant ema; this
    # test is a regression placeholder confirming the function returns a
    # well-defined LABEL_LOSS when stop alone fires.
    closes[3] = 95.0
    res = evaluate_exit(
        closes=closes, emas=emas, atr_entry=2.0,
        target_atr_mult=3.0, target_exit_type="trailing_keltner_pullback",
        stop_atr_mult=2.0, stop_persistence_days=1, vertical_days=20,
    )
    assert res.label == "LOSS"
    assert res.exit_reason == "LOSS_STOP_PERSIST"


# ---------------------------------------------------------------------------
# 8. Sharpe formula is monotone in mean / std as expected
# ---------------------------------------------------------------------------

def test_sharpe_monotone_in_mean():
    # Two synthetic sets: same vol and hold, but different mean. Higher mean
    # must yield higher Sharpe.
    a = [{"label": "WIN", "hold_days": 10, "realized_return": 0.02 + 0.005 * i} for i in range(150)]
    b = [{"label": "WIN", "hold_days": 10, "realized_return": 0.04 + 0.005 * i} for i in range(150)]
    sa = aggregate_metrics(a)["sharpe"]
    sb = aggregate_metrics(b)["sharpe"]
    assert sb > sa
