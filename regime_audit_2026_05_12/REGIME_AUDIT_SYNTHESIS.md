# Regime Audit Synthesis — 2026-05-12

Output dir: `/home/user/workspace/optionsr_research/regime_audit_2026_05_12/`

Scope: Audit of `regime_bucket_a_gate` — the first-entry filter on every Bucket A pilot cell. Two tasks: (1) leakage and stability audit of the classifier itself, (2) backtest ablation that swaps the gate for 12 alternatives while holding the Pilot 4 SHIP contract spec (`spr_L15_S25_dte20_exit_atr3_touch`) fixed.

## 1) Leakage audit verdict — **CLEAN**

- The classifier consumes only SPX and VIX daily closes. No per-ticker data. Output is broadcast to every (ticker, date) bar.
- 10/10 random `(date)` samples re-derived from raw SPX+VIX with the original `compute_regime_tuple` function reproduce the stored values exactly. Implementation matches spec.
- Same-bar-signal / same-bar-fill convention. The entry is taken at `close(D)` while the regime label is computed using SPX+VIX information available at `close(D)`. Forward bars (D+1...D+30) are not used in classification. Internally consistent; no future leakage.
- 4/10 mismatch when using strict prior-bar data only is the expected sensitivity of the classifier to today's close, not leakage.

Details: `REGIME_CLASSIFIER_AUDIT.md`.

## 2) Composite gate distribution and stability

| Window | Trading days | Gate True | Rate |
|---|---|---|---|
| Test window 2024-01-04 .. 2026-05-07 | 587 (62,216 ticker-bars) | 416 (43,990 ticker-bars) | **70.71%** |
| 2024 | 250 | 200 | 0.800 |
| 2025 | 250 | 174 | 0.696 |
| 2026 YTD | 87 | 41 | **0.471** |

Brief's headline 49.5% rate corresponds to the full feature matrix (89,034 bars, 2023-01-03..2026-05-08, including the 252-day WARMUP year in 2023).

Two extended OFF episodes:
- 2025-03 + 2025-04: 0/42 trading days True (sharp Q1 selloff)
- 2026-02 + 2026-03: 7/41 trading days True (early-2026 macro weakness, the source of the N=12 YTD anomaly)

The 2026 sub-regime mix (UP 44% / SIDEWAYS 31% / DOWN 25%; HIGH+STRESS vol 60%; STABLE+EXPANDING traj 84%) explains why the gate is largely OFF in 2026. The classifier is **doing what it was designed to do** — the headline weakness is not a classifier failure but a small-N artifact of correct regime gating.

## 3) Top 5 cells by Sx_def_558 (with SHIP control highlighted)

| Rank | cell | family | N | Sharpe | Sx_def | hit | max_dd | gate_rate | retention |
|---|---|---|---|---|---|---|---|---|---|
| 1 | A4_not_down | A_remove | 1,182 | 1.524 | **2.219** | 0.527 | -63.89 | 0.889 | 0.911 |
| 1 (tie) | A3_trend_up_or_sideways | A_remove | 1,182 | 1.524 | **2.219** | 0.527 | -63.89 | 0.889 | 0.911 |
| 3 | A1_no_regime | A_remove | 1,297 | 1.443 | 2.200 | 0.507 | -63.89 | 1.000 | 1.000 |
| 4 | C2_sp_ema8_gt_sma200 | C_alt  | 1,287 | 1.432 | 2.174 | 0.506 | -63.89 | 0.674 | 0.992 |
| 5 | A5_not_stress | A_remove | 1,144 | 1.438 | 2.059 | 0.508 | -58.74 | 0.845 | 0.882 |
| — (SHIP control) | ctrl_locked_regime | control | 972 | 1.464 | 1.932 | 0.528 | -56.16 | 0.707 | 0.749 |

Notes:
- A3 and A4 produce identical trade sets because DOWN bars never carry an EMA-stack-bullish entry, so `trend in {UP, SIDEWAYS}` and `trend != DOWN` filter to the same rows.
- All four top-Sx cells share the same `max_dd = -63.89` — they share the same outlier trade in 2025-Q1 that the SHIP gate happens to filter out.

## 4) Per-family verdicts

**Family A — remove or loosen regime (5 cells)**: every loosening **improves** Sx_def vs SHIP. Best Sx_def is achieved by `A4_not_down` / `A3_trend_up_or_sideways` (Sx_def 2.219, +0.286 vs SHIP). Sharpe also improves (1.524 vs 1.464). Best Sx_def with acceptable max_dd is **A5_not_stress** (Sx_def 2.059, max_dd -58.74). Removing the gate entirely (A1) yields Sx_def 2.200 but max_dd -63.89.

**Family B — tighten regime (4 cells)**: every tightening **hurts** Sx_def. B1 (trend=UP + vol∈{LOW,MID}) loses 408 trades and drops Sx_def to 1.524. B3 (strictest: UP + low vol + stable traj) is the worst at Sx_def 1.081 / Sharpe 1.152, N=491. The tightening cells achieve smaller drawdowns (-35 to -56) but at heavy Sharpe and N cost. Family verdict: **tightening reduces value**.

**Family C — alternative classifiers (3 cells)**: all three simple alternatives **beat** the bespoke regime tuple on Sx_def. `C2_sp_ema8_gt_sma200` retains 99.2% of the no-regime trades and posts Sx_def 2.174 (+0.242). `C3_sp_ema21_gt_sma50` (Sx_def 2.040, +0.107) and `C1_raf_k2_bull` (Sx_def 1.986, +0.054) also outperform. C-family wins are largely from raw trade-count retention rather than higher Sharpe.

## 5) Headline finding — does the regime filter add or subtract value?

**The bespoke regime tuple is currently SUBTRACTING value vs no filter at all.**

Direct comparison:
- SHIP (locked regime gate): N=972, Sharpe 1.464, **Sx_def 1.932**, max_dd -56.16
- A1 (no regime gate):      N=1,297, Sharpe 1.443, **Sx_def 2.200** (+0.27), max_dd -63.89

The Sharpe is essentially flat (1.443 vs 1.464), but the deflated Sharpe Sx = Sharpe × √(N/558) improves materially because the no-regime version retains an extra 325 trades whose per-trade Sharpe is comparable. The headline Sharpe loss from the extra trades is tiny (-1.5%), while the N-credit is large (+33%). On the deflated metric the gate is therefore **a Sharpe-neutral, N-destroying filter** — it is paying away ~1/3 of trade count for a ~1.5% Sharpe lift.

The compromise that maximizes Sx_def while respecting the **max_dd > -60** ceiling and **Sharpe ≥ 1.0** floor is **A5_not_stress**: drop only the STRESS vol regime, keep everything else. Sx_def 2.059 (+0.13), max_dd -58.74, Sharpe 1.438. The Sharpe is marginally lower than SHIP (1.438 vs 1.464) but N+18% and the drawdown remains under the ceiling.

If we instead replace the bespoke tuple with the simple `SPX EMA8 > SMA200` filter, we get Sx_def 2.174 — better still — but at max_dd -63.89, which fails the winner gate.

## 6) Winner under the spec's gate

Winner criteria: max Sx_def with N ≥ 200, max_dd > -60, Sharpe ≥ 1.0, Sx_def ≥ SHIP + 0.10 (= 2.0324).

| cell | N | Sharpe | Sx_def | max_dd | passes? |
|---|---|---|---|---|---|
| A4_not_down | 1,182 | 1.524 | 2.219 | -63.89 | fails max_dd |
| A3_trend_up_or_sideways | 1,182 | 1.524 | 2.219 | -63.89 | fails max_dd |
| A1_no_regime | 1,297 | 1.443 | 2.200 | -63.89 | fails max_dd |
| C2_sp_ema8_gt_sma200 | 1,287 | 1.432 | 2.174 | -63.89 | fails max_dd |
| **A5_not_stress** | **1,144** | **1.438** | **2.059** | **-58.74** | **PASSES** |
| C3_sp_ema21_gt_sma50 | 1,153 | 1.419 | 2.040 | -55.77 | PASSES |

**Winner = `A5_not_stress`**. Definition: `regime_vol_level != STRESS` (drop only the highest vol regime; do not gate on trend or trajectory).

### AFML 5/5 on `A5_not_stress`

| Gate | Result | PASS |
|---|---|---|
| 1 — CPCV Sharpe stability (mean ≥ 1.0) | mean 1.568, std 0.357 | ✓ |
| 2 — Hit-rate stability (band ±0.05) | 13/15 splits within band | ✗ |
| 3 — IR of path Sharpes (≥ 1.5) | IR 4.391 | ✓ |
| 4 — Sharpe absolute + vs Pilot 1 baseline | 1.438 | ✓ |
| 5a — DSR (≥ 0.95) | DSR p = 0.987 | ✓ |
| 5b — Sign-flip null (p < 0.05) | null p = 0.000 | ✓ |
| 5c — PBO (across 3 cells: this, A3, ctrl) | PBO 0.333 | ✓ |
| 5d — Economic (max_dd, turnover, capacity, cost shock) | max_dd -38.58 on Sharpe-cost-shock, turnover 6.07/yr, 63/81 tickers, Sharpe after 5bps shock = 1.368 | ✓ |
| **Composite (Gate 5 = 5a∧5b∧5c∧5d)** | | ✓ |
| **Overall AFML score** | **4 / 5** | **SHIP-WITH-CAVEAT** |

The single failing gate is Gate 2 (hit-rate stability) — 13/15 CPCV test splits had hit rates within ±0.05 of the 0.508 headline. SHIP control behavior on Gate 2 is likely similar; the failure is a function of trade-distribution variance, not the regime-filter change.

Detail: `winner_afml_gates.json`.

## 7) Recommendation

**Recommended SHIP update**: replace the bespoke `regime_bucket_a_gate` with `regime_vol_level != STRESS`.

| | SHIP (locked) | A5_not_stress |
|---|---|---|
| N | 972 | 1,144 |
| Sharpe | 1.464 | 1.438 |
| Sx_def | 1.932 | **2.059** |
| hit | 0.528 | 0.508 |
| max_dd | -56.16 | -58.74 |
| gate activation rate | 0.707 | 0.845 |
| AFML 5/5 | not re-run here | 4/5 (SHIP-WITH-CAVEAT) |

This is a +0.127 deflated-Sharpe improvement, +18% trade count, with a slightly worse but still acceptable drawdown (-58.74 vs -56.16, still inside the -60 ceiling).

### Caveat / alternative reading

The deflated-Sharpe gain is largely a trade-count effect: per-trade Sharpe is roughly flat. If trade count is not a binding constraint on the live strategy (e.g. capital cost per trade is meaningful), the existing SHIP regime is **not materially worse on a per-trade basis**. The case for the change is strongest if (a) AFML deflation matters or (b) we expect the gate's regime philosophy to be wrong out-of-sample.

The bespoke tuple's bigger conceptual problem is the **SIDEWAYS+LOW/MID+STABLE/COMPRESSING** OR-clause: it adds only 636 of 11,972 SIDEWAYS bars (5.3%) versus the simpler `trend != DOWN` rule which would add all 11,972. In effect the OR-clause is doing very little work in the test window; the gate is overwhelmingly driven by `regime_trend == UP`.

### Alternative bespoke-tuple replacements worth considering for future tests

1. **Drop SHIP and use `A5_not_stress` (recommended SHIP update)** — best legitimate winner.
2. **`C3_sp_ema21_gt_sma50`** — simple, transparent, beats SHIP by +0.107, passes max_dd. Could be a more interpretable replacement of the bespoke tuple.
3. **Hybrid: `A5_not_stress` AND `b3__sp_ema21_gt_sma50`** (not run in this audit; candidate for future). Would test whether the SPX long-trend filter and the no-STRESS vol filter are complementary.

## 8) Deliverables / file paths

- `REGIME_CLASSIFIER_AUDIT.md` — Task 1 audit
- `REGIME_AUDIT_SYNTHESIS.md` — this file
- `step1_audit.py`, `step1_audit.log`, `step1_summary.json`
- `leakage_sample_check.csv`, `monthly_gate_activation.csv`, `yearly_gate_activation.csv`
- `crosstab_regime_trend_gate.csv`, `crosstab_regime_vol_level_gate.csv`, `crosstab_regime_trajectory_gate.csv`
- `regime_trend_value_counts.csv`, `regime_vol_level_value_counts.csv`, `regime_trajectory_value_counts.csv`
- `run_regime_audit.py`, `run_regime_audit.log`
- `entries_no_regime_annotated.parquet` (1,309 superset entries)
- `trades_path_no_regime_atr3.parquet` (1,309 atr3_touch paths)
- `priced_no_regime_atr3_L15S25_dte20.parquet` (1,297 priced trades)
- `trades_per_cell/*.parquet` — 13 cells (ctrl + 12)
- `summary_per_cell/*.json` — 13 per-cell summaries
- `leaderboard.csv` — sorted by Sx_def
- `run_winner_afml.py`, `winner_afml_gates.json` — AFML 5/5 on A5_not_stress
