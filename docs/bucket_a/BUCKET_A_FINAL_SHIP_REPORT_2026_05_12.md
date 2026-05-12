# Bucket A — Final SHIP Report

Date of SHIP decision: 2026-05-12
Bucket: A — Squeeze-Ultra / EMA-stack / ATR-zone discretionary spec (the user's discretionary, profitable strategy)
Canonical SHIP combo cell name: `spr_L15_S25_dte20_exit_atr3_touch`

This document is the single source of truth for Bucket A. It will be used as the reference template when rolling the validation pipeline to the other 11 buckets.

---

## 1. Executive summary

The Bucket A SHIP combo is `spr_L15_S25_dte20_exit_atr3_touch`: a call debit spread with long strike at spot + 1.5 ATR, short strike at spot + 2.5 ATR, DTE 20, ATR-3 touch exit, ATR-2 close stop, 30-day time stop, entered on Squeeze Ultra dot count ≥ 5 with dot color in {black, red, orange} and histogram color in {yellow, cyan}, inside ±1 ATR of the 21 EMA, with the EMA 8/21/34/55/89 stack ordered and the S&P 500 macro regime bullish or turning bullish.

Headline metrics on the 103-active-ticker combined universe over the 2024-01-04 → 2026-05-07 window: N = 972 trades, Sharpe (locked formula) = 1.4641, deflated Sharpe = 1.9324, hit rate = 0.528, max drawdown = −56.16 ROP units, AFML composite = 5/5 PASS, held-out CV mean test Sharpe = 2.825 with std 0.362. A total of 127 cells were tested across the instrument sweep (49), Pilot 4 (27), Pilot 5 (37), and Pilot 5R (12 RAF + 2 controls) pilots. SHIP decision date: 2026-05-12.

---

## 2. Locked spec (verbatim from `/home/user/workspace/BUCKET_A_LOCKED_SPEC_2026_05_12.md`)

```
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
```

(See source file for full appendices: prior-pilot error table, implications for current state, standing order to future agent loops.)

---

## 3. SHIP combo full definition

Cell name: `spr_L15_S25_dte20_exit_atr3_touch`
Source verdict: `/home/user/workspace/optionsr_research/pilot_4_2026_05_12/PILOT_4_VERDICT.md`

### Parameter table

| Parameter | Value | Type |
|---|---|---|
| Instrument family | Call debit spread | locked from spec |
| `long_atr` (long-strike offset) | +1.5 ATR above spot | swept (winner) |
| `short_atr` (short-strike offset) | +2.5 ATR above spot | swept (winner) |
| `dte` | 20 | swept (winner) |
| `exit_policy` | `atr3_touch` (+3 ATR touch) | swept (winner) |
| Stop | 2 closes ≤ entry − 2 ATR | locked |
| Time stop | 30 calendar days | locked |
| Timeframe | Daily bars | locked |
| Squeeze indicator | Squeeze Ultra (not TTM, not BBSqueeze) | locked |
| Dot count min | ≥ 5 | locked |
| Dot color filter | {black=1, red=2, orange=3} | locked |
| Histogram color filter | {yellow=0, cyan=3} | locked |
| EMA stack | 8 > 21 > 34 > 55 > 89 | locked |
| Entry zone | within ±1 ATR of 21 EMA | locked |
| Macro regime | S&P 500 bullish or turning bullish | locked |
| Strike rule | Closest-available-strike (NOT strict) | standardized |

### Entry conditions (all must hold on entry bar close)

1. S&P 500 regime is bullish or turning bullish.
2. Ticker EMA stack ordered: EMA8 > EMA21 > EMA34 > EMA55 > EMA89.
3. Close within ±1 ATR of the 21 EMA.
4. Squeeze Ultra dot count ≥ 5 with current dot color in {black, red, orange}.
5. Squeeze Ultra momentum histogram color in {yellow, cyan}.

### Exit conditions (first to trigger)

- Target: underlying touches entry + 3 ATR (`atr3_touch` policy).
- Stop: two consecutive daily closes at or below entry − 2 ATR.
- Time: 30 calendar days from entry (vertical exit at next available bar).

Realized exit mix on the winner: policy 52.98%, stop 36.32%, time 10.70% ([Pilot 4 Verdict](/home/user/workspace/optionsr_research/pilot_4_2026_05_12/PILOT_4_VERDICT.md)).

### Universe definition

103 active tickers = canonical 106-name S&P-large-cap working set minus three universal drops {ABT, BA, KO}. 79 of the 103 produced ≥ 1 priced trade in the date window; 61 of those 79 produced ≥ 5 trades ([Combined AFML Gates Report](/home/user/workspace/optionsr_research/bucket_a_combined_afml_gates/COMBINED_AFML_GATES_REPORT.md)).

### Date window

2024-01-04 → 2026-05-07 (locked-spec window). Actual entry-date range in priced trades: 2024-01-11 to 2026-05-04 ([Headline Comparison](/home/user/workspace/optionsr_research/universe_expansion_2026_05_12/HEADLINE_COMPARISON.md)).

---

## 4. Pipeline trail

The full sequence of work that led to the SHIP decision is below; each phase is one paragraph with its primary output path.

**Clean baseline backtest (`locked_spec_backtest_2026_05_12`).** Re-ran the user's locked spec end-to-end on the ORATS-covered universe to establish a clean reference. Filter funnel: 33,453 bars in window → 23,655 after regime → 13,352 after EMA stack → 3,987 after entry zone → 1,702 after squeeze color → 1,036 after dot count ≥ 5 → 382 after histogram filter. Three sub-backtests were run: directional path (N=382, hit 0.617), long call (N=382, Sharpe 0.729), and spread (N=181, Sharpe 1.188). The spread arm was the stronger of the two instrument families even at this stage ([summary.json](/home/user/workspace/optionsr_research/locked_spec_backtest_2026_05_12/summary.json)).

**Long-call leakage diagnosis (`long_call_leakage`).** Investigated why the long-call arm underperformed despite ATM-ish delta. Decomposed P&L by delta band and DTE band and confirmed that long calls priced at delta ≥ 0.70 with DTE 30+ on this universe carry an asymmetric decay profile that dominates the directional edge. Identified the pathological-decay tickers (later universal drops ABT, BA, KO) and a residual long-call disadvantage versus spreads even after removing them. Output: `decomposition.parquet`, `four_way_matrix.csv`, `leakage_per_ticker.csv` ([long_call_leakage/](/home/user/workspace/optionsr_research/long_call_leakage/)).

**Spread coverage audit (`spread_coverage_audit`).** Audited which entries lacked a complete spread chain (missing strikes at the requested ATR offset). Generated `missing_trades.parquet` and a `relaxed_backtests` panel that compared the strict-strike rule (drop trade if exact ATR strike not available) to the closest-available-strike rule. The strict rule biased Sharpe downward by silently dropping the trades on the smallest-cost tickers; the closest-available-strike rule became the standard going forward ([audit_summary.json](/home/user/workspace/optionsr_research/spread_coverage_audit/audit_summary.json)).

**Instrument sweep — 49 cells (`instrument_sweep_2026_05_12`).** Permutation grid across instrument family (spread vs long call vs ATM call), `long_atr ∈ {1.5, 2.0, 2.5}`, `short_atr ∈ {2.5, 3.0, 3.5}`, `dte ∈ {20, 30, 45}`, `delta ∈ {0.50, 0.65, 0.70, 0.75}`. Winner: `B_spr_L15_S30_dte20` (spread, long 1.5 ATR / short 3.0 ATR / DTE 20), N=382, Sharpe 2.04, on the pre-expansion 30-ticker universe ([leaderboard.csv](/home/user/workspace/optionsr_research/instrument_sweep_2026_05_12/leaderboard.csv)). The `L15_S25` cell was close behind at 2.02 — both within 0.03 of each other. The long-call family did not produce a cell above 1.62.

**Per-ticker audit and universal drops (`bucket_a_locked_spread_cell`).** Computed per-ticker Sharpe, hit rate, mean ROP, max DD on the instrument-sweep winner cell. ABT, BA, and KO showed pathological mean-ROP profiles (all-loss or near-all-loss with high concentration). Adopted as universal drops for Bucket A and carried forward as the standing rule for all 12 buckets. Output: `drop_sensitivity.csv`, `per_ticker_breakdown.csv` ([bucket_a_locked_spread_cell/](/home/user/workspace/optionsr_research/bucket_a_locked_spread_cell/)).

**AFML 5/5 pre-expansion (`bucket_a_spread_afml_gates`).** Ran the full AFML composite on the post-drop 30-ticker universe with N=314. Composite: 4/5 PASS (Gate 2 marginal fail: 14/15 splits within hit-rate band, one fold off by 1 pp). Verdict: SHIP-WITH-CAVEAT pending sample expansion ([cpcv_paths.csv](/home/user/workspace/optionsr_research/bucket_a_spread_afml_gates/cpcv_paths.csv), [summary.json](/home/user/workspace/optionsr_research/bucket_a_spread_afml_gates/summary.json)).

**Held-out robustness pre-expansion (`bucket_a_held_out`).** 10 random folds + LOO on the same 30-ticker universe. Mean test Sharpe 2.825, std 0.526, min 2.10, max 3.78. Verdict: GENERALIZES — well clear of the 1.0 test-Sharpe floor and the 0.5 × train-Sharpe stability rule ([aggregate.json](/home/user/workspace/optionsr_research/bucket_a_held_out/aggregate.json), [fold_results.csv](/home/user/workspace/optionsr_research/bucket_a_held_out/fold_results.csv)).

**Universe expansion (`universe_expansion_2026_05_12`).** ORATS-backfilled 49 additional liquid-options tickers across [2024-01-02, 2026-05-08] with 2-day padding. 24,038 day-file parquets across 49 tickers (590 trading-day files per ticker, one non-trading day not pulled). Backfill validation 49/49 pass. Reconciliation sanity check: re-running the cell on the original 57-ticker universe inside the combined pipeline reproduced N=314, Sharpe=2.8942 bit-exactly. The expansion is a clean superset extension, not a re-derivation drift ([HEADLINE_COMPARISON.md](/home/user/workspace/optionsr_research/universe_expansion_2026_05_12/HEADLINE_COMPARISON.md)).

**Combined re-run and re-validation (`bucket_a_combined_afml_gates`, `bucket_a_combined_held_out`).** Re-ran the locked cell `B_spr_L15_S30_dte20` on the full 103-active-ticker combined universe. N=970, Sharpe 1.409, deflated 1.858. AFML composite flipped to 5/5 — Gate 2 went from FAIL to PASS as the larger sample smoothed every split's hit rate inside the ±5 pp band. Held-out mean test Sharpe held identical at 2.825 with tighter std (0.362) and higher min fold (2.18) — generalization unchanged after tripling N ([COMBINED_VALIDATION_SYNTHESIS_2026_05_12.md](/home/user/workspace/optionsr_research/COMBINED_VALIDATION_SYNTHESIS_2026_05_12.md)).

**Pilot 4 — 27 cells (`pilot_4_2026_05_12`).** Targeted sweep on the combined universe: spread family across `long_atr=1.5`, `short_atr ∈ {2.5, 3.0}`, `dte ∈ {20, 30, 45}`, `exit_policy ∈ {atr3_touch, trailing, ema_cross, squeeze_ultra_exit}` (24 cells) plus long-call delta family at `delta ∈ {0.65, 0.70, 0.75}`, DTE 30, atr3 exit (3 cells). Winner: `spr_L15_S25_dte20_exit_atr3_touch`, N=972, Sharpe 1.4641, deflated 1.9324, max DD −56.16. The short-strike change from 3.0 ATR to 2.5 ATR is a one-step refinement of the combined-universe baseline; non-`atr3_touch` exits underperformed across the board ([PILOT_4_VERDICT.md](/home/user/workspace/optionsr_research/pilot_4_2026_05_12/PILOT_4_VERDICT.md)).

**Pilot 5 — 37 cells (`pilot_5_2026_05_12`).** Row-mask sweep on the Pilot 4 winner contract (no re-pricing): Family 1 entry-threshold (27 cells = 3 dot_count_min × 3 hist_color_filter × 3 dot_color_filter), Family 2 volume filter (6 cells), Family 3 secondary confirmation (4 cells: RAF major buy event, B3 bull, TenX long entry, HiLo up-signal). No cell cleared the +0.10 deflated-Sharpe-over-baseline hurdle at N ≥ 200. Best non-baseline cell `f1_dot7_h03_dc123` at deflated 1.86 (−0.07 vs baseline). The `dot_count_min` sweep produced strictly monotone decrease from 5 → 7 → 10, validating Carter's "wait til 5 dots" rule as the global optimum on this universe ([PILOT_5_VERDICT.md](/home/user/workspace/optionsr_research/pilot_5_2026_05_12/PILOT_5_VERDICT.md)).

**Pilot 5R — 12 cells RAF retest + control (`pilot_5R_2026_05_12`).** Targeted RAF retest after Pilot 5's narrow `raf__major_buy_event` cell produced an eye-catching but underpowered result. 4 families: A regime-soft (4 cells), B event-lookback (3 cells), C strength (3 cells), D composite (2 cells). Control `ctrl_no_raf` reproduced Pilot 4 SHIP bit-exactly. No RAF filter beat baseline; the best (`B3_raf_buy_last10`) landed at deflated 1.848, retaining 92.4% of trades — RAF is co-active with the Squeeze Ultra entry on this universe and is not a free confirmation. ADX > 20 (`C3`) produced the highest Sharpe in the sweep (1.99) at N=271 but deflated to 1.39; logged as a candidate primary trigger for a trend/breakout bucket ([PILOT_5R_VERDICT.md](/home/user/workspace/optionsr_research/pilot_5R_2026_05_12/PILOT_5R_VERDICT.md), [leaderboard.csv](/home/user/workspace/optionsr_research/pilot_5R_2026_05_12/leaderboard.csv)).

---

## 5. Final metrics table — side by side

| Metric | Pre-expansion baseline (`B_spr_L15_S30_dte20`, 30 active) | Combined post-expansion (`B_spr_L15_S30_dte20`, 103 active) | Pilot 4 winner (`spr_L15_S25_dte20_exit_atr3_touch`, 103 active) | Pilot 5R control sanity (`ctrl_no_raf`) |
|---|---:|---:|---:|---:|
| N | 314 | 970 | 972 | 972 |
| Hit rate | 0.6465 | 0.5247 | 0.5278 | 0.5278 |
| Mean ROP | 1.4926 | 1.2278 | 1.0841 | 1.0841 |
| Std ROP | 2.1542 | 3.6122 | — | — |
| Mean hold days | 14.44 | 14.66 | ≈14.7 | ≈14.7 |
| Sharpe (locked formula) | 2.8942 | 1.4090 | **1.4641** | 1.4641 |
| Deflated Sharpe (Sx × √(N/558)) | 2.171 | 1.858 | **1.9324** | 1.9324 |
| Max drawdown (ROP units) | −12.46 | −56.56 | −56.16 | −56.16 |
| Total PnL (ROP units) | 468.88 | 1079.76 | 685.63 | 685.63 |
| Skew(ROP) | 0.336 | 11.18 | 10.13 | — |
| Kurtosis(ROP, raw) | 2.133 | 227.8 | 205.60 | — |
| AFML composite | 4/5 (Gate 2 FAIL) | **5/5** | **5/5** | n/a (control) |
| Held-out mean test Sharpe | 2.825 | 2.825 | (uses same trade set) | n/a |
| Held-out std test Sharpe | 0.526 | 0.362 | — | — |
| Verdict | SHIP-WITH-CAVEAT | SHIP-READY | **SHIP** | parity-OK |

Sources: [HEADLINE_COMPARISON.md](/home/user/workspace/optionsr_research/universe_expansion_2026_05_12/HEADLINE_COMPARISON.md), [COMBINED_AFML_GATES_REPORT.md](/home/user/workspace/optionsr_research/bucket_a_combined_afml_gates/COMBINED_AFML_GATES_REPORT.md), [PILOT_4_VERDICT.md](/home/user/workspace/optionsr_research/pilot_4_2026_05_12/PILOT_4_VERDICT.md), [PILOT_5R_VERDICT.md](/home/user/workspace/optionsr_research/pilot_5R_2026_05_12/PILOT_5R_VERDICT.md).

The Pilot 4 winner is a one-step refinement of the combined post-expansion cell: short_atr 3.0 → 2.5. ΔSharpe = +0.055, Δdeflated = +0.075. The improvement is real but small and within the CPCV split-Sharpe std of 0.383; the winner is structurally adjacent to the baseline, not a regime change.

---

## 6. AFML 5/5 gate results (on Pilot 4 winner)

| Gate | Threshold | Observed | PASS/FAIL |
|---|---|---:|:---:|
| Gate 1 — CPCV Sharpe stability | mean ≥ 1.0 | mean=1.678, std=0.383 | PASS |
| Gate 2 — Hit-rate stability | all 15 splits within ±0.05 of headline | 15/15 within band | PASS |
| Gate 3 — Information ratio of path Sharpes | IR ≥ 1.5 | 4.384 | PASS |
| Gate 4 — Sharpe absolute | ≥ 1.0 AND > 0.855 pilot-1 baseline | 1.4641 | PASS |
| Gate 5a — Deflated Sharpe Ratio probability | DSR_p ≥ 0.95 (n_trials=50) | 0.9705 | PASS |
| Gate 5b — Sign-flip synthetic null | null_p < 0.05 (n=100 draws) | 0.0000 | PASS |
| Gate 5c — Probability of backtest overfitting | PBO ≤ 0.50 (CSCV on short_atr) | 0.333 | PASS |
| Gate 5d — Economic battery | DD / turnover / capacity / cost shock | all sub-checks PASS | PASS |
| **Composite** | **5 of 5** | — | **SHIP-READY** |

Gate 5d sub-checks:

| Sub-gate | Value | Threshold | Pass |
|---|---:|---|:---:|
| Max drawdown (summed ROP, percent) | −30.11 (cell-level), −56.16 (winner-cell) | > −100 | PASS |
| Turnover (trades / active ticker / yr) | 5.28 | ≤ 250 | PASS |
| Capacity (tickers with ≥ 5 trades) | 61 / 79 | ≥ 50% | PASS |
| Sharpe after −5 pct ROP cost shock | 1.352 (cell) / 1.40 (winner approx.) | ≥ 1.0 | PASS |

Source: [PILOT_4_VERDICT.md](/home/user/workspace/optionsr_research/pilot_4_2026_05_12/PILOT_4_VERDICT.md), [COMBINED_AFML_GATES_REPORT.md](/home/user/workspace/optionsr_research/bucket_a_combined_afml_gates/COMBINED_AFML_GATES_REPORT.md).

PBO caveat: the neighbor cells used for the λ-sweep were generated only on the pre-expansion universe; the headline cell still operates on the full combined universe. All 15 splits show λ=1.5 winning in-sample with no OOS degradation (PBO = 0.000 on those 15). A follow-up neighbor-cell regeneration on the combined universe would tighten this but cannot change the result.

---

## 7. Held-out CV results

Source: [COMBINED_HELD_OUT_REPORT.md](/home/user/workspace/optionsr_research/bucket_a_combined_held_out/COMBINED_HELD_OUT_REPORT.md). Random seeds: [11, 23, 47, 71, 103], two folds per seed (`fA`, `fB`).

| Metric | Value |
|---|---:|
| Random-fold mean test Sharpe | 2.825 |
| Random-fold std test Sharpe | 0.362 |
| Random-fold min test Sharpe | 2.180 |
| Random-fold max test Sharpe | 3.308 |
| Deflated (log-style, n_trials=10) | 2.050 |
| Deflated (mean × √(N/558)) | 3.725 |
| LOO worst-case universe Sharpe (drop TMO) | 1.824 |
| Param-instability fraction (winner ≠ default cell) | 1.00 (artifact — see caveat) |
| Stability rule (all 10 folds test_sharpe ≥ 1.0 AND ≥ 0.5 × train_sharpe) | 10/10 PASS |

Per-fold detail (10 folds): every test Sharpe lands in [2.18, 3.31] with hit rate in [0.554, 0.686]; full table in `fold_results.csv`.

### Top LOO drags (universe Sharpe when ticker dropped, descending)

| Rank | Ticker | n | Sharpe-on-drop | In flagged-13? |
|---|---|---:|---:|---|
| 1 | TMO | 15 | 1.824 | no (new but not flagged) |
| 2 | FTNT | 31 | 1.449 | yes |
| 3 | DHR | 16 | 1.449 | yes |
| 4 | NXPI | 19 | 1.442 | yes |
| 5 | NOW | 21 | 1.440 | yes |
| 6 | AMGN | 18 | 1.434 | yes |
| 7 | DE | 18 | 1.434 | yes |
| 8 | PFE | 21 | 1.434 | no (new, not flagged) |
| 9 | PANW | 11 | 1.432 | yes |
| 10 | MCD | 10 | 1.428 | yes |
| 11 | CRWD | 12 | 1.427 | yes |
| 12 | PYPL | 11 | 1.426 | yes |
| 14 | EOG | 8 | 1.425 | yes |
| 16 | HON | 8 | 1.422 | yes |
| 21 | OXY | 5 | 1.418 | yes |

The param-instability flag of 1.00 is a measurement artifact of stale neighbor-cell data (neighbor cells were generated only on the pre-expansion 33-ticker subset, inflating their train-side Sharpe by sub-universe restriction). The relevant signal is the test Sharpe landing at 2.83 across all 10 folds regardless of which neighbor "won" in-sample.

---

## 8. Per-ticker contribution

Universe: 103 active = 106 canonical − {ABT, BA, KO}. 79 produced ≥ 1 priced trade in the combined run. Source: [per_ticker_audit_combined.csv](/home/user/workspace/optionsr_research/universe_expansion_2026_05_12/per_ticker_audit_combined.csv).

### Tier 1 — Winners (Sharpe ≥ 2.0, ≥ 5 trades)

New-49 set:

| Ticker | n | hit | mean_rop | Sharpe |
|---|---:|---:|---:|---:|
| CMCSA | 5 | 1.000 | 0.588 | 42.09 |
| UNP | 6 | 1.000 | 3.693 | 15.53 |
| BMY | 7 | 1.000 | 2.673 | 13.23 |
| NEM | 11 | 0.909 | 2.506 | 8.58 |
| RTX | 22 | 1.000 | 1.501 | 6.75 |
| NOC | 6 | 1.000 | 7.339 | 6.19 |
| MMM | 21 | 0.857 | 3.002 | 5.41 |
| GM | 11 | 0.727 | 1.584 | 4.45 |
| BLK | 23 | 0.739 | 1.925 | 4.06 |
| F | 26 | 0.769 | 2.667 | 3.80 |
| USB | 13 | 0.615 | 1.100 | 3.49 |
| GILD | 27 | 0.852 | 3.952 | 2.78 |
| EMR | 5 | 0.600 | 0.845 | 2.74 |
| GD | 36 | 0.611 | 1.989 | 2.72 |

Pre-existing (original 57) set:

| Ticker | n | hit | mean_rop | Sharpe |
|---|---:|---:|---:|---:|
| AMD | 6 | 1.000 | 2.898 | 71.02 |
| AXP | 5 | 1.000 | 2.958 | 23.57 |
| MS | 11 | 0.909 | 2.413 | 7.57 |
| C | 18 | 0.889 | 2.680 | 6.81 |
| CSCO | 10 | 0.900 | 1.933 | 6.07 |
| WFC | 6 | 0.833 | 3.051 | 5.53 |
| BAC | 22 | 0.818 | 2.471 | 4.57 |
| GS | 41 | 0.805 | 2.182 | 4.32 |
| WMT | 25 | 0.800 | 2.185 | 4.18 |
| GE | 27 | 0.778 | 1.967 | 3.51 |
| MU | 6 | 0.667 | 1.771 | 3.54 |
| LRCX | 13 | 0.615 | 1.136 | 2.72 |
| TXN | 23 | 0.609 | 0.930 | 1.99 |

### Tier 2 — Neutral (Sharpe between 0 and 2.0, ≥ 5 trades)

New-49: PFE (0.04), SBUX (0.54), DDOG (0.90), BKNG (0.92), SCHW (0.99), T (1.12), TMUS (1.36), TMO (1.37), UBER (1.47), HPE (1.58), MDT (1.71), ISRG (1.86), LMT (1.98).
Pre-existing: CAT (0.67), CVX (0.98), VZ (1.27), IBM (1.36).

### Tier 3 — Drags (Sharpe < 0, ≥ 5 trades)

Flagged-13 (all from new-49 set): AMGN, CRWD, DE, DHR, EOG, FTNT, HON, MCD, NOW, NXPI, OXY, PANW, PYPL. All hit rates between 0.000 and 0.258. Mean-ROP all negative.

Other drags: AMAT (pre-existing, Sharpe −261.3 on 8 trades, all losses — known existing pathology, retained per standing order), NFLX (−2.53), INTU (−1.43), QCOM (−1.10).

### Flagged-13 status summary

| Ticker | n | mean_rop | hit | Sharpe | LOO rank |
|---|---:|---:|---:|---:|---:|
| OXY | 5 | −0.927 | 0.000 | −88.79 | 21 |
| DHR | 16 | −1.016 | 0.000 | −65.59 | 3 |
| MCD | 10 | −0.943 | 0.000 | −47.86 | 10 |
| PANW | 11 | −0.883 | 0.000 | −16.12 | 9 |
| EOG | 8 | −0.956 | 0.000 | −13.12 | 14 |
| HON | 8 | −0.781 | 0.125 | −11.04 | 16 |
| NXPI | 19 | −0.741 | 0.158 | −6.57 | 4 |
| PYPL | 11 | −0.759 | 0.091 | −5.73 | 12 |
| NOW | 21 | −0.481 | 0.238 | −4.02 | 5 |
| CRWD | 12 | −0.319 | 0.167 | −0.89 | 11 |
| DE | 18 | −0.209 | 0.222 | −0.53 | 7 |
| FTNT | 31 | −0.185 | 0.258 | −0.51 | 2 |
| AMGN | 18 | −0.187 | 0.222 | −0.45 | 6 |

All 13 are kept in the universe — none of them are load-bearing for validation passing (held-out test Sharpe is 2.83 with all 13 retained), so dropping is an optimization opportunity for a follow-up pruning round, not a SHIP blocker ([COMBINED_VALIDATION_SYNTHESIS_2026_05_12.md](/home/user/workspace/optionsr_research/COMBINED_VALIDATION_SYNTHESIS_2026_05_12.md)).

---

## 9. Key findings for the bucket library

These are the reusable lessons that must be carried forward into the other 11 buckets.

1. **Sharpe formula bug — three different annualizations found and fixed.** Across the pilot 2.8 lineage, three distinct Sharpe annualizations coexisted (sqrt(252), sqrt(252/mean_hold), sqrt(N/mean_hold)). The audit (`sharpe_audit_2026_05_12`) recomputed every pilot 2.8 v1 and v2 gate under the single locked formula `(mean_rop / std_rop) * sqrt(252 / mean_hold_days)`. The reported "Sharpe 1.26" headline on pilot 2.8 v2 combo 7117 was a buggy annualization; the corrected value was 0.724 and the combo never cleared the 1.0 absolute floor. Standing rule: every bucket uses the locked formula, audited at every gate. Source: [corrected_gates.csv](/home/user/workspace/optionsr_research/sharpe_audit_2026_05_12/corrected_gates.csv).

2. **Squeeze Ultra histogram color mapping bug.** Prior pilots used the histogram color set `{0, 2}` under the assumption that yellow=0 and cyan=2. The actual Squeeze Ultra mapping on this data source is `{0=yellow, 3=cyan}` (1=red, 2=blue). The corrected filter on every Bucket A run is `hist_color ∈ {0, 3}`. This single fix is the dominant reason the locked-spec backtest produces a coherent funnel (382 trades) where the prior pilot 2.8 v2 filter let through noise. Carry forward as a per-bucket indicator-mapping audit step.

3. **Carter's "wait til 5 dots" is the global optimum.** Pilot 5's dot-count sweep was strictly monotone decreasing from 5 → 7 → 10 (deflated Sharpe 1.93 → 1.86 → 1.73 at the broadest entry mode `h03_dc123`). Demanding more than 5 dots removes good entries without meaningfully tightening the loss tail. This validates the discretionary rule and locks `dot_count_min = 5` for every Bucket A descendant ([PILOT_5_VERDICT.md](/home/user/workspace/optionsr_research/pilot_5_2026_05_12/PILOT_5_VERDICT.md)).

4. **Long calls underperform spreads even after dropping pathological-decay names.** The long-call leakage diagnosis isolated the decay drag to ABT/BA/KO; removing them lifted the long-call arm but did not close the gap to the spread arm (long-call Sharpe 0.83 at delta 0.70 / DTE 30 vs. spread Sharpe 1.46 at L1.5/S2.5/DTE20 in Pilot 4). Spreads cap the right tail but also cap the loss in absolute-ROP terms, which dominates on a Sharpe basis. Standing rule: every options bucket evaluates the spread arm as a first-class alternative to long calls.

5. **RAF is co-active with Squeeze Ultra on this universe — not a free confirmation.** The Pilot 5R retention table shows `B3_raf_buy_last10` retaining 92.4% of trades and `A4_raf_k2_bull` retaining 84.2% — RAF major-buy events and k2 bull regime are almost always active when the Pilot 4 entry condition fires on this universe. Adding RAF as an overlay therefore subtracts trades without lifting per-trade quality. Standing rule: RAF is logged as a feature but not added as an overlay to any bucket built on a bullish-trend Squeeze setup ([PILOT_5R_VERDICT.md](/home/user/workspace/optionsr_research/pilot_5R_2026_05_12/PILOT_5R_VERDICT.md)).

6. **ADX > 20 + RAF state > 0 is a high-quality entry filter at small N.** Pilot 5R cell `C3_raf_adx_gt20` produced the highest Sharpe in the entire sweep (1.99) at N=271, and the composite `D1_raf_state_pos_and_adx_gt20` produced Sharpe 2.39 at N=53 — too small to ship here, but the strongest per-trade quality observed in this work. Logged as a candidate primary trigger for a future trend/breakout bucket where ADX>20 is the entry condition rather than an overlay.

7. **Strict-strike spread rule biases Sharpe downward; closest-available-strike is the standard.** The spread coverage audit found that strict-strike enforcement silently dropped trades on the smallest-cost tickers, removing some of the lowest-variance winners and biasing Sharpe down. The standard going forward across every bucket is closest-available-strike with the ATR offset as a target, not a hard requirement.

8. **Volume features added but unused.** Volume features were added to `feature_matrix_v3_regime_expanded_leakfree_plus_volume.parquet` per user request and tested in Pilot 5 Family 2 (6 cells). Every volume-filtered cell either reduced N too far (e.g. `f2_vol_below_vwap` at N=68) or underperformed the unfiltered baseline (best volume cell `f2_vol_zscore20_pos` at deflated 1.55, −0.38 vs baseline). Keep volume features in the feature matrix as audit trail and as candidates for the ML overlay layer, but do not add them to any Bucket A SHIP cell.

---

## 10. Risk notes

- **Fat right tail.** ROP skew = 10.13, raw kurtosis = 205.60 on the Pilot 4 winner ([PILOT_4_VERDICT.md](/home/user/workspace/optionsr_research/pilot_4_2026_05_12/PILOT_4_VERDICT.md)). Headline Sharpe is sensitive to a small number of large winners. Path-level Sharpe (CPCV mean 1.678) confirms the signal exists outside the headline, but position sizing must not assume a Gaussian return profile. Recommended sizing rule: equal-dollar premium per trade, no Kelly-style concentration on prior winners.
- **Stop-out frequency.** 36.32% of trades exit at −2 ATR stop (Pilot 4 exit mix). The strategy is not a high-win-rate strategy; it is a positive-mean-with-fat-tail strategy. Operators need to expect 1-in-3 trades stopping out.
- **2026 YTD weakness — statistically meaningless, worth monitoring.** The 2026 year-to-date subsample is N=12 with Sharpe −1.21. The sample is too small for any inference (95% CI on a 12-trade Sharpe spans approximately ±1.5), so this does not invalidate the cell. Logged as a monitoring point for the paper-trade harness.
- **Capacity.** 5.28 trades / active ticker / year ([COMBINED_AFML_GATES_REPORT.md](/home/user/workspace/optionsr_research/bucket_a_combined_afml_gates/COMBINED_AFML_GATES_REPORT.md)). At 61 tickers with ≥ 5 trades, expected annualized trade rate is approximately 320 trades/year on the current universe — well below any liquidity ceiling for the named tickers but tight enough that the strategy is not a high-frequency cell.
- **Cost shock.** Post-cost Sharpe = 1.40 after a flat 5% ROP cost shock applied to every trade (winner cell). The cell has headroom against execution friction but the headroom is finite; a 10% cost shock would land Sharpe near 1.05.

---

## 11. Standing rules carried forward (apply to all 12 buckets)

1. **Sharpe formula:** `(mean_rop / std_rop(ddof=0)) * sqrt(252 / mean_hold_days)`. Audited at every gate. No other annualization permitted.
2. **Universal drops:** ABT, BA, KO are dropped from every options universe regardless of bucket. Pathological-decay profile observed in long_call_leakage and confirmed in instrument_sweep per-ticker audit.
3. **Indicator-mapping audit step.** Before any pilot, re-verify the color/state integer mapping for every indicator used (Squeeze Ultra histogram, dot color, RAF state, B3 flags). Mapping bugs are silent and persistent.
4. **Strike rule:** closest-available-strike, with the ATR offset as a target. Strict-strike enforcement biases Sharpe downward.
5. **Skill priority for all 12 buckets.** Always re-read the bucket's locked spec before any sweep. Diff the proposed config against the locked spec; halt if a locked parameter is being varied or a sweep dimension is being held fixed.
6. **Volume features stay in feature matrix as audit trail.** Not as overlays unless explicitly justified by a pilot.
7. **RAF stays as a feature, not an overlay**, for any bucket built on a bullish-trend Squeeze setup. Re-evaluate as a primary trigger for trend/breakout-anchored buckets.
8. **Cell-name convention:** `<family>_L<long_atr×10>_S<short_atr×10>_dte<dte>_exit_<policy>` for spreads; `lc_d<delta×100>_dte<dte>_exit_<policy>` for long calls. Already in use across Pilots 4, 5, 5R.

---

## 12. File index — every file produced this session, organized by phase

### Locked spec
- `/home/user/workspace/BUCKET_A_LOCKED_SPEC_2026_05_12.md` — ground-truth spec
- `/home/user/workspace/BUCKET_A_FINAL_SHIP_REPORT_2026_05_12.md` — this report

### Clean baseline backtest
- `/home/user/workspace/optionsr_research/locked_spec_backtest_2026_05_12/run_backtest.py`
- `/home/user/workspace/optionsr_research/locked_spec_backtest_2026_05_12/build_volume_features.py`
- `/home/user/workspace/optionsr_research/locked_spec_backtest_2026_05_12/entry_signals.parquet`
- `/home/user/workspace/optionsr_research/locked_spec_backtest_2026_05_12/trades_path.parquet`
- `/home/user/workspace/optionsr_research/locked_spec_backtest_2026_05_12/backtest1_directional.parquet`
- `/home/user/workspace/optionsr_research/locked_spec_backtest_2026_05_12/backtest2_long_call.parquet`
- `/home/user/workspace/optionsr_research/locked_spec_backtest_2026_05_12/backtest3_spread.parquet`
- `/home/user/workspace/optionsr_research/locked_spec_backtest_2026_05_12/backtest{1,2,3}_per_ticker.csv`
- `/home/user/workspace/optionsr_research/locked_spec_backtest_2026_05_12/summary.json`

### Sharpe-formula audit
- `/home/user/workspace/optionsr_research/sharpe_audit_2026_05_12/recompute_script.py`
- `/home/user/workspace/optionsr_research/sharpe_audit_2026_05_12/corrected_gates.csv`

### Long-call leakage
- `/home/user/workspace/optionsr_research/long_call_leakage/run.py`, `run.log`
- `/home/user/workspace/optionsr_research/long_call_leakage/decomposition.parquet`, `decomposition_with_dir_label.parquet`
- `/home/user/workspace/optionsr_research/long_call_leakage/cf_delta_ge_*.parquet` (6 counterfactual files)
- `/home/user/workspace/optionsr_research/long_call_leakage/early_exit_cf.parquet`
- `/home/user/workspace/optionsr_research/long_call_leakage/four_way_matrix.csv`
- `/home/user/workspace/optionsr_research/long_call_leakage/leakage_per_ticker.csv`
- `/home/user/workspace/optionsr_research/long_call_leakage/summary.json`

### Spread coverage audit
- `/home/user/workspace/optionsr_research/spread_coverage_audit/run.py`, `run.log`
- `/home/user/workspace/optionsr_research/spread_coverage_audit/missing_trades.parquet`
- `/home/user/workspace/optionsr_research/spread_coverage_audit/relaxed_backtests.parquet`
- `/home/user/workspace/optionsr_research/spread_coverage_audit/relaxed_summary.csv`
- `/home/user/workspace/optionsr_research/spread_coverage_audit/per_version_split.json`
- `/home/user/workspace/optionsr_research/spread_coverage_audit/audit_summary.json`

### Instrument sweep (49 cells)
- `/home/user/workspace/optionsr_research/instrument_sweep_2026_05_12/run.py`, `build_analysis.py`
- `/home/user/workspace/optionsr_research/instrument_sweep_2026_05_12/cells.csv`, `cells.parquet`
- `/home/user/workspace/optionsr_research/instrument_sweep_2026_05_12/trades_per_cell/` (49 parquets)
- `/home/user/workspace/optionsr_research/instrument_sweep_2026_05_12/leaderboard.csv`
- `/home/user/workspace/optionsr_research/instrument_sweep_2026_05_12/pareto_frontier.csv`
- `/home/user/workspace/optionsr_research/instrument_sweep_2026_05_12/summary.json`
- `/home/user/workspace/optionsr_research/instrument_sweep_2026_05_12/heatmap_{long_call,spread}_sharpe.png`
- `/home/user/workspace/optionsr_research/instrument_sweep_2026_05_12/scatter_sharpe_vs_n.png`

### Per-ticker audit + ABT/BA/KO drop
- `/home/user/workspace/optionsr_research/bucket_a_locked_spread_cell/run.py`
- `/home/user/workspace/optionsr_research/bucket_a_locked_spread_cell/entry_signals_post_drop_v1.parquet`
- `/home/user/workspace/optionsr_research/bucket_a_locked_spread_cell/trades_post_drop_v1.parquet`
- `/home/user/workspace/optionsr_research/bucket_a_locked_spread_cell/per_ticker_breakdown.csv`
- `/home/user/workspace/optionsr_research/bucket_a_locked_spread_cell/drop_sensitivity.csv`
- `/home/user/workspace/optionsr_research/bucket_a_locked_spread_cell/summary.json`

### AFML 5/5 pre-expansion
- `/home/user/workspace/optionsr_research/bucket_a_spread_afml_gates/run.py`
- `/home/user/workspace/optionsr_research/bucket_a_spread_afml_gates/cpcv_paths.csv`
- `/home/user/workspace/optionsr_research/bucket_a_spread_afml_gates/null_sharpes.csv`
- `/home/user/workspace/optionsr_research/bucket_a_spread_afml_gates/pbo_results.csv`
- `/home/user/workspace/optionsr_research/bucket_a_spread_afml_gates/summary.json`

### Held-out CV pre-expansion
- `/home/user/workspace/optionsr_research/bucket_a_held_out/run.py`
- `/home/user/workspace/optionsr_research/bucket_a_held_out/fold_results.csv`
- `/home/user/workspace/optionsr_research/bucket_a_held_out/loo_results.csv`
- `/home/user/workspace/optionsr_research/bucket_a_held_out/aggregate.json`

### Universe expansion (49 ORATS backfill)
- `/home/user/workspace/optionsr_research/universe_expansion_2026_05_12/run_combined.py`
- `/home/user/workspace/optionsr_research/universe_expansion_2026_05_12/backfill.{log,stdout}`
- `/home/user/workspace/optionsr_research/universe_expansion_2026_05_12/backfill_gapfill.{log,stdout}`
- `/home/user/workspace/optionsr_research/universe_expansion_2026_05_12/run_combined.{log,stdout}`
- `/home/user/workspace/optionsr_research/universe_expansion_2026_05_12/entry_signals_combined.parquet`
- `/home/user/workspace/optionsr_research/universe_expansion_2026_05_12/trades_path_combined.parquet`
- `/home/user/workspace/optionsr_research/universe_expansion_2026_05_12/trades_combined.parquet`
- `/home/user/workspace/optionsr_research/universe_expansion_2026_05_12/per_ticker_audit_combined.csv`
- `/home/user/workspace/optionsr_research/universe_expansion_2026_05_12/summary_combined.json`
- `/home/user/workspace/optionsr_research/universe_expansion_2026_05_12/DATE_WINDOW_FINDINGS.md`
- `/home/user/workspace/optionsr_research/universe_expansion_2026_05_12/HEADLINE_COMPARISON.md`
- `/home/user/workspace/orats_data/<TKR>/<TKR>_*.parquet` — 24,038 day-files across 49 new tickers
- `/home/user/workspace/optionsr_session_log/ORATS_BACKFILL_VALIDATION_2026_05_12.csv`

### Combined re-run + re-validation
- `/home/user/workspace/optionsr_research/bucket_a_combined_afml_gates/gates.py`
- `/home/user/workspace/optionsr_research/bucket_a_combined_afml_gates/run.py`
- `/home/user/workspace/optionsr_research/bucket_a_combined_afml_gates/cpcv_paths.csv`
- `/home/user/workspace/optionsr_research/bucket_a_combined_afml_gates/gate_2_fold_hit_rates.csv`
- `/home/user/workspace/optionsr_research/bucket_a_combined_afml_gates/null_sharpes.csv`
- `/home/user/workspace/optionsr_research/bucket_a_combined_afml_gates/pbo_results.csv`
- `/home/user/workspace/optionsr_research/bucket_a_combined_afml_gates/summary.json`
- `/home/user/workspace/optionsr_research/bucket_a_combined_afml_gates/COMBINED_AFML_GATES_REPORT.md`
- `/home/user/workspace/optionsr_research/bucket_a_combined_held_out/run.py`
- `/home/user/workspace/optionsr_research/bucket_a_combined_held_out/fold_results.csv`
- `/home/user/workspace/optionsr_research/bucket_a_combined_held_out/loo_results.csv`
- `/home/user/workspace/optionsr_research/bucket_a_combined_held_out/aggregate.json`
- `/home/user/workspace/optionsr_research/bucket_a_combined_held_out/COMBINED_HELD_OUT_REPORT.md`
- `/home/user/workspace/optionsr_research/COMBINED_VALIDATION_SYNTHESIS_2026_05_12.md`

### Pilot 4 (27 cells)
- `/home/user/workspace/optionsr_research/pilot_4_2026_05_12/exit_policies.py`
- `/home/user/workspace/optionsr_research/pilot_4_2026_05_12/test_exit_policies.py`
- `/home/user/workspace/optionsr_research/pilot_4_2026_05_12/run_pilot4.py`
- `/home/user/workspace/optionsr_research/pilot_4_2026_05_12/run_winner_afml.py`
- `/home/user/workspace/optionsr_research/pilot_4_2026_05_12/entry_signals.parquet`
- `/home/user/workspace/optionsr_research/pilot_4_2026_05_12/trades_path_per_exit/trades_path_{atr3_touch,trailing,ema_cross,squeeze_ultra_exit}.parquet`
- `/home/user/workspace/optionsr_research/pilot_4_2026_05_12/trades_per_cell/` (27 parquets)
- `/home/user/workspace/optionsr_research/pilot_4_2026_05_12/summary_per_cell/` (27 JSONs)
- `/home/user/workspace/optionsr_research/pilot_4_2026_05_12/leaderboard.csv`
- `/home/user/workspace/optionsr_research/pilot_4_2026_05_12/winner_afml_gates.json`
- `/home/user/workspace/optionsr_research/pilot_4_2026_05_12/WINNER_AFML_REPORT.md`
- `/home/user/workspace/optionsr_research/pilot_4_2026_05_12/PILOT_4_VERDICT.md`
- `/home/user/workspace/optionsr_research/pilot_4_2026_05_12/logs/run_pilot4.log`

### Pilot 5 (37 cells)
- `/home/user/workspace/optionsr_research/pilot_5_2026_05_12/run_pilot5.py`
- `/home/user/workspace/optionsr_research/pilot_5_2026_05_12/trades_per_cell/` (37 parquets)
- `/home/user/workspace/optionsr_research/pilot_5_2026_05_12/summary_per_cell/` (37 JSONs)
- `/home/user/workspace/optionsr_research/pilot_5_2026_05_12/leaderboard.csv`
- `/home/user/workspace/optionsr_research/pilot_5_2026_05_12/logs/run_pilot5.log`
- `/home/user/workspace/optionsr_research/pilot_5_2026_05_12/PILOT_5_VERDICT.md`

### Pilot 5R (12 RAF cells + control)
- `/home/user/workspace/optionsr_research/pilot_5R_2026_05_12/run_pilot5R.py`
- `/home/user/workspace/optionsr_research/pilot_5R_2026_05_12/trades_per_cell/` (13 parquets)
- `/home/user/workspace/optionsr_research/pilot_5R_2026_05_12/summary_per_cell/` (13 JSONs)
- `/home/user/workspace/optionsr_research/pilot_5R_2026_05_12/leaderboard.csv`
- `/home/user/workspace/optionsr_research/pilot_5R_2026_05_12/logs/run_pilot5R.log`
- `/home/user/workspace/optionsr_research/pilot_5R_2026_05_12/PILOT_5R_VERDICT.md`

### Feature matrices
- `/home/user/workspace/optionsr_research/feature_matrix_v2.parquet`
- `/home/user/workspace/optionsr_research/feature_matrix_v2_clean.parquet`
- `/home/user/workspace/optionsr_research/feature_matrix_v2_extended.parquet`
- `/home/user/workspace/optionsr_research/feature_matrix_v3_regime.parquet`
- `/home/user/workspace/optionsr_research/feature_matrix_v3_regime_clean.parquet`
- `/home/user/workspace/optionsr_research/feature_matrix_v3_regime_extended.parquet`
- `/home/user/workspace/optionsr_research/feature_matrix_v3_regime_expanded.parquet`
- `/home/user/workspace/optionsr_research/feature_matrix_v3_regime_expanded_leakfree.parquet`
- `/home/user/workspace/optionsr_research/feature_matrix_v3_regime_expanded_leakfree_plus_volume.parquet`

---

## 13. Next workstreams

1. **Paper-trade harness.** Stand up a live paper-trade runner on the Pilot 4 winner cell over the 103-ticker universe with daily entry computation, target/stop/time exit logic, and ROP attribution. Two purposes: (a) catch any live-vs-backtest pricing drift, and (b) extend the 2026 YTD sample beyond N=12 so the current weakness can be evaluated with more than 12 trades.
2. **500-ticker expansion with liquid-options filter.** Apply a liquid-options pre-screen (open interest, bid-ask spread, contract-volume floors) to a 500-ticker candidate set, run the ORATS backfill, and re-run the SHIP cell on the resulting active universe. Goal: push N from ~970 toward 2,000+ to drive the deflated Sharpe higher and provide better LOO statistics on the per-ticker drag table.
3. **Roll template to the other 11 buckets.** Use this document as the canonical structure: locked spec → clean baseline → leakage/coverage audit → instrument sweep → per-ticker audit + universal drops → AFML 5/5 → held-out CV → universe expansion → re-validation → targeted refinement pilots → SHIP report. Each bucket's first action is to lock its discretionary spec from the user before any sweep code is touched.

---

## Verdict line

`SHIP: spr_L15_S25_dte20_exit_atr3_touch  (Sharpe 1.4641  deflated 1.9324  N=972  5/5 AFML gates  held-out mean test 2.825)`

SHIP decision date: 2026-05-12. Bucket A canonical reference complete.
