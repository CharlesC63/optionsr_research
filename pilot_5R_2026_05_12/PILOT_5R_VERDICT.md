# Pilot 5R — RAF Retest Verdict

**Date:** 2026-05-12
**Sweep:** 12 RAF filter cells + 1 control over Pilot 4 SHIP contract
**Contract LOCKED:** `spr_L15_S25_dte20_exit_atr3_touch` (long_atr=1.5, short_atr=2.5, dte=20, exit=atr3_touch)
**Universe:** 103 active tickers (ABT/BA/KO dropped), 2024-01-04 → 2026-05-07
**Sharpe formula:** `(mean_rop / std_rop) * sqrt(252 / mean_hold_days)`
**SHIP bar:** Pilot 4 baseline Sx_def 1.9324 + 0.10 = **2.0324**

---

## 1. Control sanity — PASS

`ctrl_no_raf` reproduces Pilot 4 SHIP exactly:

| Metric | Got | Pilot 4 SHIP |
|---|---|---|
| N | 972 | 972 |
| Sharpe | 1.4641019475 | 1.4641019475 |
| Sx_def_558 | 1.9323569403 | 1.9323569403 |
| hit | 0.5277777778 | 0.5277777778 |

Pipeline binary-parity confirmed. Results below are trustworthy.

---

## 2. Leaderboard (sorted by Sx_def_558 descending)

| Rank | cell_name | family | filter_desc | N | Sharpe | Sx_def_558 | hit | mean_rop | max_dd | retention |
|---|---|---|---|---|---|---|---|---|---|---|
| — | **ctrl_no_raf** | control | no RAF filter | 972 | 1.464 | **1.932** | 0.528 | 1.084 | −56.16 | 100.0% |
| 1 | B3_raf_buy_last10 | B_event_lookback | major_buy_event in last 10 days | 898 | 1.457 | 1.848 | 0.531 | 1.085 | −50.45 | 92.4% |
| 2 | A4_raf_k2_bull | A_regime_soft | raf__k2_regime == 1 | 818 | 1.444 | 1.749 | 0.532 | 1.134 | −41.46 | 84.2% |
| 3 | C3_raf_adx_gt20 | C_strength | raf__adx_value > 20 | 271 | 1.991 | 1.388 | 0.557 | 0.958 | −17.93 | 27.9% |
| 4 | B2_raf_buy_last5 | B_event_lookback | major_buy_event in last 5 days | 555 | 1.183 | 1.180 | 0.497 | 1.000 | −36.80 | 57.1% |
| 5 | A1_raf_state_gt0 | A_regime_soft | raf__state > 0 | 177 | 1.693 | 0.954 | 0.486 | 0.763 | −13.20 | 18.2% |
| 6 | A2_raf_state_ge1 | A_regime_soft | raf__state >= 1 | 177 | 1.693 | 0.954 | 0.486 | 0.763 | −13.20 | 18.2% |
| 7 | B1_raf_buy_last3 | B_event_lookback | major_buy_event in last 3 days | 336 | 0.970 | 0.753 | 0.467 | 0.916 | −30.28 | 34.6% |
| 8 | D2_raf_state_pos_and_buy_last5 | D_composite | state>0 AND event in last 5 days | 147 | 1.443 | 0.741 | 0.449 | 0.638 | −11.72 | 15.1% |
| 9 | D1_raf_state_pos_and_adx_gt20 | D_composite | state>0 AND adx>20 | 53 | 2.391 | 0.737 | 0.604 | 0.881 | −4.38 | 5.5% |
| 10 | A3_raf_state_ge2 | A_regime_soft | raf__state >= 2 | 126 | 1.420 | 0.675 | 0.444 | 0.662 | −11.72 | 13.0% |
| 11 | C1_raf_buy_value_pos | C_strength | event==1 AND value>0 | 76 | 1.787 | 0.659 | 0.474 | 0.874 | −8.47 | 7.8% |
| 12 | C2_raf_hh_up | C_strength | raf__hh_up == 1 | 16 | 0.689 | 0.117 | 0.312 | 0.331 | −6.66 | 1.6% |

A1 and A2 are exact duplicates because `raf__state` is integer-valued, so `>0` and `≥1` produce the same mask. Reported separately for completeness per spec.

---

## 3. Headline outcome

**No RAF filter beats Pilot 4 SHIP.** The best RAF cell, `B3_raf_buy_last10` (10-day major-buy-event lookback) lands at Sx_def 1.848 — that is **0.084 below** the unfiltered baseline 1.932, and well short of the 2.0324 SHIP bar. Every other cell is even further behind.

The Pilot 5 finding (single-bar `raf__major_buy_event == True` → Sx_def 0.64 at N=120) is consistent with what this retest shows: the RAF major buy event is too narrow on its own. The retest also shows that **widening RAF (lookback, soft regime, ADX) does not recover Pilot 4's edge** — at best it reproduces it with lower retention.

---

## 4. Family-by-family takeaway

**Family A (regime softness).** Softening from event-only to state-based regime does not produce a better cell than control. The activation-vs-edge tradeoff is monotonic and adverse: `A4_raf_k2_bull` keeps 84% of trades but loses 0.18 Sx_def; `A1/A2_state_gt0` keeps 18% and loses 0.98; `A3_state_ge2` keeps 13% and loses 1.26. No regime-soft activation rate is optimal — the highest Sx_def in the family is the loosest filter, telling us RAF regime does not add information at any threshold tested.

**Family B (event lookback).** Edge **improves monotonically with longer lookback** within the range tested (3 < 5 < 10), and the lookback-10 cell nearly matches control. This is a "filter approaches no-filter" pattern: the longer you look back, the more entries you accept, and the metric approaches baseline. There is no sweet-spot trough that beats unfiltered; the signal does not "freshen" anything — it just discards trades.

**Family C (strength gates).** `C3_raf_adx_gt20` produces the **highest Sharpe in the entire sweep (1.99)** with respectable N=271, but Sx_def deflation drops it to 1.39 — the per-trade quality lift is real but the sample shrinks too far for it to be the headline filter. C1 (positive event value) and C2 (HH-up) both collapse the sample to N≤76 and lose ~1.27+ in Sx_def. ADX is the only RAF strength feature worth thinking about as a secondary lever, but it is not standalone-shippable here.

**Family D (composite).** Composites compound the **sample shrinkage** without compounding the edge: D1 (state>0 AND adx>20) reaches Sharpe 2.39 — the highest in the sweep — but at N=53, Sx_def collapses to 0.74. D2 (state>0 AND event last5) drops to 147 trades with hit=0.45. Neither composite produces a defensible standalone cell.

---

## 5. Activation rates (retention vs Pilot 4 SHIP master = 972 trades)

| Cell | N | Retention | Notes |
|---|---|---|---|
| ctrl_no_raf | 972 | 100.0% | baseline |
| B3_raf_buy_last10 | 898 | 92.4% | RAF event fires within 10 days for almost every Pilot 4 entry |
| A4_raf_k2_bull | 818 | 84.2% | k2 long-regime active most of the time during P4 entries |
| B2_raf_buy_last5 | 555 | 57.1% | half the entries see a RAF event in last 5 days |
| B1_raf_buy_last3 | 336 | 34.6% | one-third see one in last 3 days |
| C3_raf_adx_gt20 | 271 | 27.9% | ADX>20 is meaningful trend filter |
| A1/A2_raf_state_gt0 | 177 | 18.2% | state>0 is a real lift filter |
| D2_state_pos_and_buy_last5 | 147 | 15.1% | composite |
| A3_raf_state_ge2 | 126 | 13.0% | aggressive regime |
| C1_raf_buy_value_pos | 76 | 7.8% | single-bar event + positive value |
| D1_state_pos_and_adx_gt20 | 53 | 5.5% | composite, below N=200 floor |
| C2_raf_hh_up | 16 | 1.6% | basically empty — well below the N=100 warning threshold flagged in the spec |

Three cells fall below the N=200 retention floor that the winner criteria requires (`D1`, `C1`, `C2`); two more (`A3`, `D2`) sit between 100 and 200 and are not eligible for SHIP. Even the high-N cells (B3, A4) do not clear the +0.10 bar.

---

## 6. Winner selection — none

Winner criteria: `max(Sx_def_558) where N ≥ 200 AND max_dd > −60 AND Sharpe ≥ 1.0 AND Sx_def > 2.0324`.

No cell satisfies all four constraints. The two cells that satisfy N ≥ 200, max_dd > −60 and Sharpe ≥ 1.0 (B3 and A4) are both **below** the Sx_def cutoff. AFML 5/5 gates were not invoked.

---

## 7. SHIP recommendation

**Pilot 4 SHIP stays.** The locked Bucket-A SHIP combo is unchanged:
- Contract: `spr_L15_S25_dte20_exit_atr3_touch`
- Entry: Squeeze Ultra dots ≥ 5, dot color ∈ {1,2,3}, hist color ∈ {0,3}, within ±1 ATR of 21 EMA
- Headline: N=972, Sharpe 1.4641, Sx_def_558 1.9324, hit 0.528

**No RAF filter overlay belongs in the Bucket A SHIP cell.**

---

## 8. Forward note on RAF

The result here is specific to the Bucket A squeeze-ultra/bullish-trend setup: RAF major-buy events, regime states, and strength signals are largely **co-active** with the Pilot 4 entry condition (84-92% retention on the broad filters), and the narrow strength gates (HH up, event-value-positive, state≥2) shrink the sample faster than they lift per-trade quality.

This does not invalidate RAF as a primary signal in a different bucket. Two candidates worth examining when those buckets are scoped:

- **C3_raf_adx_gt20** generated Sharpe 1.99 at N=271. As a *primary entry trigger* on a different setup (e.g. trend-following bucket where ADX>20 is the entry condition, not an overlay), its base rate would be different.
- **D1_state_pos_and_adx_gt20** produced Sharpe 2.39 at N=53. The N is far below the SHIP threshold here, but the per-trade quality is the strongest in the sweep. Worth a dedicated pilot in a wider-universe or longer-window context (e.g. cross-asset or non-options bucket where the same logic might fire more often).

Recommendation: log RAF (state, ADX) as features for any non-Bucket-A pilot that runs against trend-regime or breakout setups, but do not add them as an overlay to the Bucket A SHIP cell.

---

## 9. File paths

```
/home/user/workspace/optionsr_research/pilot_5R_2026_05_12/
├── run_pilot5R.py
├── leaderboard.csv
├── PILOT_5R_VERDICT.md         (this file)
├── logs/run_pilot5R.log
├── trades_per_cell/
│   ├── ctrl_no_raf.parquet
│   ├── A1_raf_state_gt0.parquet
│   ├── A2_raf_state_ge1.parquet
│   ├── A3_raf_state_ge2.parquet
│   ├── A4_raf_k2_bull.parquet
│   ├── B1_raf_buy_last3.parquet
│   ├── B2_raf_buy_last5.parquet
│   ├── B3_raf_buy_last10.parquet
│   ├── C1_raf_buy_value_pos.parquet
│   ├── C2_raf_hh_up.parquet
│   ├── C3_raf_adx_gt20.parquet
│   ├── D1_raf_state_pos_and_adx_gt20.parquet
│   └── D2_raf_state_pos_and_buy_last5.parquet
└── summary_per_cell/
    └── (matching .json per cell)
```

No `HALT_REASON.md` was written (control sanity passed).
No `winner_afml_gates.json` / `WINNER_AFML_REPORT.md` were written (no cell cleared the SHIP bar).
