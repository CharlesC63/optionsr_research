# Bucket A — LOCKED Discretionary Spec (verbatim from user, 2026-05-12 09:42 EDT)

**THIS FILE IS THE GROUND TRUTH. Any sweep, pilot, or permutation that contradicts this spec is a research tool, not a re-definition. The discretionary version below is what the user has actually traded and made money with.**

## Timeframe
**Daily chart. Daily bars. No intraday.**

## Regime
- Bullish or turning bullish
- Macro regime check: **S&P 500** (i.e., regime gate is driven by the broad index, not the ticker-specific trend alone)

## Trend Structure
- EMA stack: **8 > 21 > 34 > 55 > 89** (all 5 ordered)

## Ideal Entry Location
- Price within **+1 to −1 ATR of the 21 EMA** (close enough to mean for risk, not extended)

## Squeeze Setup — **SQUEEZE ULTRA INDICATOR** (NOT TTM, NOT BBSqueeze)
- **Enter while the dots are BLACK, RED, or ORANGE.**
- **Do NOT wait for the squeeze to fire.**
- **"Carter waits til 5 dots" = wait until AT LEAST 5 dots have printed before entering.** It does NOT mean wait for fire.
- So entry condition: dot count ≥ 5 AND current dot color ∈ {black, red, orange}

## Momentum Histogram
- While the squeeze dots are {black, red, orange}, the momentum histogram should be **yellow OR cyan**
- (Yellow = decelerating-down/turning, cyan = early up-momentum)

## Instrument — TWO ALTERNATIVES (this is what we want to sweep)
**Alternative A — Long Call:**
- Delta ≥ 0.70 (≥, not exactly)
- DTE ≥ 30

**Alternative B — Call Debit Spread:**
- Long strike at spot + 2 ATR
- Short strike at spot + 3 ATR
- DTE 20–30+

**Note from user**: "I wanted to research the delta, dte, and instrument through permutations to nail it" — instrument family + delta + DTE are sweep dimensions, not fixed values.

## Stop Loss
- **2 closes around −2 ATR** (NOT −1 ATR — previously logged value was wrong)
- Underlying-based stop, close-confirmation = 2 consecutive closes ≤ entry − 2 ATR

## Time Stop
- **30 days** (vertical)

## Exit / Profit Target
- User's discretionary practice: ~+3 ATR
- User explicitly wants to sweep exits: "I wanted to do permutation research the best"
- Exit policy is a sweep dimension, not a fixed value

---

## Sweep dimensions the user wants to study (preserve as research targets)
1. **Instrument family**: long call vs call-debit-spread
2. **Delta** (for long call): around 0.70 — sweep range?
3. **DTE**: 20 vs 30 vs 30+ — sweep range?
4. **Exit policy**: +3 ATR touch vs +3 ATR close vs trailing stop vs EMA-cross vs Squeeze-Ultra-exit
5. **Volume as a feature** — added per user request 2026-05-12 09:42 EDT

## Locked (not sweep dimensions)
- Daily timeframe
- Squeeze Ultra (NOT TTM/BBSqueeze)
- Entry colors {black, red, orange}
- Dot count ≥ 5
- Histogram {yellow, cyan}
- Stop: 2 closes ≤ −2 ATR
- Time stop: 30 days
- EMA stack: 8/21/34/55/89
- Entry zone: ±1 ATR of 21 EMA
- Macro regime: S&P 500 bullish or turning bullish

---

## Errors to repair in prior pilots

| Pilot | Wrong assumption | Correct value |
|---|---|---|
| Pilot 2.8 v1, v2 | Stop = −1 ATR | **−2 ATR** |
| Pilot 2.8 v2 | Time stop = 30 days (some combos used 20) | 30 days fixed |
| Pilot 2.8 v2 | Delta 0.50 in winning combos | User runs ≥0.70 |
| Pilot 2.8 v2 | TTM squeeze logic | **Squeeze Ultra** |
| Pilot 2.8 v2 | "Squeeze fires within last K bars" entry rule | **Wrong** — enter DURING dots {black,red,orange} with count ≥ 5 |
| Pilot 2.8 v2 | Squeeze min dots swept down to 2-3 | **≥ 5 minimum (per Carter)** |
| Pilot 2.8 v2 | Call-debit-spread alternative absent | Must be a sweep arm |
| All pilots | No volume feature | Add volume |

---

## Implications for current state

**All prior Pilot 2.8 v2 leaderboard results are invalidated.** They used:
- Wrong stop (−1 instead of −2 ATR)
- Wrong delta (0.50 instead of ≥0.70)
- Wrong squeeze logic (post-fire freshness window, not in-squeeze dot count)
- Wrong dot threshold (2-3 instead of ≥5)
- Missing call-debit-spread arm
- Missing volume feature

The combo 7117 "Sharpe 1.26" finding is on a strategy that **is not the user's actual strategy**. It tells us nothing about whether the user's real spec is profitable in backtest.

---

## Next action (pending user approval)

Run a **clean baseline backtest** of the discretionary spec as-locked above (long-call delta 0.70 only, fixed exits at +3 ATR / −2 ATR / 30d) over the 57 ORATS-covered names. Report:
- N trades
- Win rate
- Mean / std return on premium
- Sharpe annualized using sqrt(252/mean_hold_days) — the correct formula
- Sx√(N/558)
- Per-ticker breakdown

Then dispatch permutation sweeps **only on the sweep dimensions the user listed**: instrument family, delta, DTE, exit policy. Hold everything else locked.

Volume becomes a candidate feature for the ML overlay layer (later).

---

## Standing order to future agent loops

Before any pilot, sweep, or backtest:
1. Re-read this file
2. Diff the proposed config against this spec
3. If any LOCKED parameter is being varied, halt and ask the user
4. If any SWEEP dimension is being held fixed, halt and ask the user
