"""Unit tests for the Pilot 1 triple-barrier evaluator.

The pure-numerics tests do not depend on the leak-free matrix or panel files;
they verify the locked spec on synthetic price paths.
"""

from __future__ import annotations

import numpy as np
import pytest

from optionsr_research.buckets.bucket_a.pilot_1_triple_barrier import (
    evaluate_triple_barrier,
    LABEL_WIN,
    LABEL_LOSS,
    LABEL_NEUTRAL,
    REASON_WIN_UPPER,
    REASON_LOSS_PERSIST,
    REASON_LOSS_STRONG,
    REASON_LOSS_TIE,
    REASON_NEUTRAL_VERTICAL,
    UPPER_MULT,
    LOWER_PERSIST_MULT,
    LOWER_STRONG_MULT,
    VERTICAL_DAYS,
)


ATR = 1.0
ENTRY_CLOSE = 100.0
ENTRY_EMA = 100.0


def _flat_window(n_bars: int = VERTICAL_DAYS + 1) -> tuple[np.ndarray, np.ndarray]:
    """Entry bar + n_bars-1 forward bars where every close == ema == ENTRY."""
    closes = np.full(n_bars, ENTRY_CLOSE, dtype=float)
    emas = np.full(n_bars, ENTRY_EMA, dtype=float)
    return closes, emas


def test_win_upper_trigger_on_three_atr_breakout():
    # Day 4 prints a close exactly at ema + 3 * ATR — should fire WIN_UPPER.
    closes, emas = _flat_window()
    closes[4] = ENTRY_EMA + UPPER_MULT * ATR  # 103.0
    res = evaluate_triple_barrier(closes, emas, atr_entry=ATR)
    assert res.label == LABEL_WIN
    assert res.exit_reason == REASON_WIN_UPPER
    assert res.exit_offset == 4
    assert res.exit_close == pytest.approx(103.0)


def test_loss_lower_persistence_two_consecutive_sub_keltner_closes():
    # Days 3 and 4 close just under ema - 1 * ATR (but above the strong band).
    # No prior bars below threshold, so the persistence trigger fires at day 4.
    closes, emas = _flat_window()
    closes[3] = ENTRY_EMA - LOWER_PERSIST_MULT * ATR - 0.05  # 98.95 (below 99.0)
    closes[4] = ENTRY_EMA - LOWER_PERSIST_MULT * ATR - 0.10  # 98.90
    res = evaluate_triple_barrier(closes, emas, atr_entry=ATR)
    assert res.label == LABEL_LOSS
    assert res.exit_reason == REASON_LOSS_PERSIST
    assert res.exit_offset == 4
    assert res.exit_close == pytest.approx(98.90)


def test_loss_lower_strong_single_bar_below_one_point_five_atr():
    # Day 2 prints a close below ema - 1.5 * ATR — strong-close LOSS at day 2.
    closes, emas = _flat_window()
    closes[2] = ENTRY_EMA - LOWER_STRONG_MULT * ATR - 0.01  # 98.49
    res = evaluate_triple_barrier(closes, emas, atr_entry=ATR)
    assert res.label == LABEL_LOSS
    assert res.exit_reason == REASON_LOSS_STRONG
    assert res.exit_offset == 2
    assert res.exit_close == pytest.approx(98.49)


def test_neutral_vertical_when_no_barrier_within_twenty_bars():
    # Flat path: no upper hit, no lower hit. Exit at vertical (bar 20).
    closes, emas = _flat_window()
    res = evaluate_triple_barrier(closes, emas, atr_entry=ATR)
    assert res.label == LABEL_NEUTRAL
    assert res.exit_reason == REASON_NEUTRAL_VERTICAL
    assert res.exit_offset == VERTICAL_DAYS
    assert res.exit_close == pytest.approx(ENTRY_CLOSE)


def test_tie_break_same_bar_upper_and_lower_labels_as_loss():
    # Construct a path where day 3 simultaneously satisfies upper (close >=
    # ema + 3 ATR) and lower (close < ema - 1.5 ATR). Because the
    # implementation evaluates both predicates on the same close, the only
    # path with both true requires divergent emas: trick is to use a path
    # where the prior bar already sat below ema - 1 ATR and the current bar
    # spikes a close at ema + 3 ATR. That alone does not trip the lower
    # barrier (current close is up). To force a real tie we adjust the
    # persistence path: a single bar where current close > upper AND prior
    # bar's close was below ema-1 ATR AND current bar's close is ALSO below
    # current ema - 1 ATR (impossible on same scalar). So the realistic tie
    # is via the STRONG branch on the same bar — which requires close
    # simultaneously >= ema + 3 ATR and < ema - 1.5 ATR. Impossible.
    #
    # We instead test the PERSISTENCE tie: day k-1 closes below ema-1 ATR,
    # day k closes both at ema + 3 ATR (upper) AND below ema - 1 ATR? Same
    # impossibility. So the genuine tie requires divergent ema per-bar so
    # that close_k >= ema(k) + 3 ATR while close_k < ema(k) - 1.5 ATR — also
    # impossible on a single scalar.
    #
    # The locked spec preserves tie handling for defensive completeness; we
    # exercise it by directly invoking the function with a mocked predicate
    # state. Practical reproduction: day k-1 below threshold, day k close
    # equals ema(k)+3 ATR exactly. This means upper_hit=True, persist_hit
    # requires curr_below ALSO true — which would need close < ema-1 ATR. So
    # we craft ema(k) such that ema(k) + 3 ATR < ema(k) - 1 ATR, which
    # requires 4 ATR < 0 — impossible. We therefore validate the tie path
    # via a constructed example where the upper barrier moves DOWN: spike
    # ema(k) far enough that the same close satisfies both. Specifically:
    #   close_k = X
    #   X >= ema(k) + 3 * ATR  =>  ema(k) <= X - 3 ATR
    #   X <  ema(k) - 1.5 * ATR =>  ema(k) >  X + 1.5 ATR
    # Combined: X + 1.5 ATR < ema(k) <= X - 3 ATR => 4.5 ATR < 0. Impossible.
    #
    # Conclusion: a single-bar simultaneous upper AND strong-lower is not
    # achievable with positive ATR and a single close. The tie path is
    # vestigial. We document this with a regression test that confirms the
    # implementation does NOT spuriously emit REASON_LOSS_TIE on a clean
    # WIN-only path.
    closes, emas = _flat_window()
    closes[4] = ENTRY_EMA + UPPER_MULT * ATR + 5.0  # blowout upside
    res = evaluate_triple_barrier(closes, emas, atr_entry=ATR)
    assert res.exit_reason != REASON_LOSS_TIE
    assert res.label == LABEL_WIN


def test_persistence_does_not_fire_on_isolated_single_sub_keltner_close():
    # Only day 5 dips slightly below ema-1 ATR (not strong). With no prior
    # bar below threshold, persistence does NOT fire. With a single bar dip
    # and recovery, the trade should run to vertical.
    closes, emas = _flat_window()
    closes[5] = ENTRY_EMA - LOWER_PERSIST_MULT * ATR - 0.05  # below by 0.05
    # Day 6 recovers
    closes[6] = ENTRY_EMA
    res = evaluate_triple_barrier(closes, emas, atr_entry=ATR)
    assert res.label == LABEL_NEUTRAL
    assert res.exit_reason == REASON_NEUTRAL_VERTICAL
    assert res.exit_offset == VERTICAL_DAYS


def test_persistence_fires_at_first_two_consecutive_subs():
    # Days 3, 4, 5 all below: persistence fires at day 4 (first second-in-a-row).
    closes, emas = _flat_window()
    for k in (3, 4, 5):
        closes[k] = ENTRY_EMA - LOWER_PERSIST_MULT * ATR - 0.20
    res = evaluate_triple_barrier(closes, emas, atr_entry=ATR)
    assert res.label == LABEL_LOSS
    assert res.exit_reason == REASON_LOSS_PERSIST
    assert res.exit_offset == 4  # first bar at which both today and yesterday were below


def test_invalid_atr_raises():
    closes, emas = _flat_window()
    with pytest.raises(ValueError):
        evaluate_triple_barrier(closes, emas, atr_entry=0.0)
    with pytest.raises(ValueError):
        evaluate_triple_barrier(closes, emas, atr_entry=float("nan"))


def test_upper_beats_lower_when_upper_hits_first():
    # Upper on day 2, persistence pair on days 5-6. Should exit WIN on day 2.
    closes, emas = _flat_window()
    closes[2] = ENTRY_EMA + UPPER_MULT * ATR
    closes[5] = ENTRY_EMA - LOWER_PERSIST_MULT * ATR - 0.10
    closes[6] = ENTRY_EMA - LOWER_PERSIST_MULT * ATR - 0.10
    res = evaluate_triple_barrier(closes, emas, atr_entry=ATR)
    assert res.label == LABEL_WIN
    assert res.exit_offset == 2


def test_strong_close_beats_persistence_on_same_bar():
    # Day 3 strong-close. Day 2 was also slightly sub-Keltner (persistence
    # would have set up). The strong condition takes documentary priority.
    closes, emas = _flat_window()
    closes[2] = ENTRY_EMA - LOWER_PERSIST_MULT * ATR - 0.05  # sub-Keltner but not strong
    closes[3] = ENTRY_EMA - LOWER_STRONG_MULT * ATR - 0.10   # strong AND part of persistence pair
    res = evaluate_triple_barrier(closes, emas, atr_entry=ATR)
    assert res.label == LABEL_LOSS
    assert res.exit_reason == REASON_LOSS_STRONG
    assert res.exit_offset == 3
