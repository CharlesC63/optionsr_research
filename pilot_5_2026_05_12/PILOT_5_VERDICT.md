# Pilot 5 Sweep — Verdict

Date: 2026-05-12
Output dir: `/home/user/workspace/optionsr_research/pilot_5_2026_05_12/`
Universe: 103 active tickers (106 − {ABT, BA, KO})
Date window: 2024-01-04 → 2026-05-07
Sharpe formula (locked): `(mean_rop / std_rop) * sqrt(252 / mean_hold_days)`
Contract (locked, NOT swept): `spr_L15_S25_dte20_exit_atr3_touch`
(long_atr=1.5, short_atr=2.5, dte=20, exit=atr3_touch)

## Sweep design (37 cells)

- Family 1 — Entry threshold sweep (27 cells): 3 dot_count_min × 3 hist_color_filter × 3 dot_color_filter.
- Family 2 — Volume filter sweep (6 cells): control + 5 volume features applied on top of the Pilot 4 baseline entry rule.
- Family 3 — Secondary confirmation sweep (4 cells): each of `raf__major_buy_event`, `b3__b3_bull`, `ten_x__long_entry_bar`, `hilo__up_signal_any_major`.

Architecture: every Pilot 5 cell is a row-mask subset of the Pilot 4 winner trades parquet (no re-pricing required). Volume / confirmation filters merged from `feature_matrix_v3_regime_expanded_leakfree_plus_volume.parquet`; OBV directional check uses `obv_slope_20 > 0` (since `vol__obv` is the absolute OBV level, not directional).

## Sanity check — PASS

Three independent reproductions of Pilot 4 winner numbers, all exact to 1e-9:

| Reproduction | N | Sharpe | Sx_deflated | hit |
|---|---:|---:|---:|---:|
| Pilot 4 winner (reference) | 972 | 1.4641019475 | 1.9323569403 | 0.5277777778 |
| Master annotated trades (Pilot 5) | 972 | 1.4641019475 | 1.9323569403 | 0.5277777778 |
| Family 1 baseline cell `f1_dot5_h03_dc123` | 972 | 1.4641019475 | 1.9323569403 | 0.5277777778 |
| Family 2 control `f2_vol_control` | 972 | 1.4641019475 | 1.9323569403 | 0.5277777778 |

Filter pipeline confirmed clean. Proceeding with Pilot 5 results.

## Leaderboard — top 10 by deflated Sharpe

| Rank | Cell | Family | N | Sharpe | Sx_deflated | hit | max_dd |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | `f1_dot5_h03_dc123` (= P4 baseline) | entry_threshold | 972 | 1.4641 | 1.9324 | 0.528 | -56.16 |
| 2 | `f2_vol_control` (= P4 baseline) | volume_filter | 972 | 1.4641 | 1.9324 | 0.528 | -56.16 |
| 3 | `f1_dot7_h03_dc123` | entry_threshold | 933 | 1.4388 | 1.8604 | 0.527 | -55.02 |
| 4 | `f1_dot10_h03_dc123` | entry_threshold | 836 | 1.4148 | 1.7317 | 0.535 | -45.93 |
| 5 | `f1_dot5_h0_dc123` | entry_threshold | 361 | 2.1210 | 1.7060 | 0.584 | -25.47 |
| 6 | `f1_dot7_h0_dc123` | entry_threshold | 351 | 2.0599 | 1.6337 | 0.578 | -24.47 |
| 7 | `f2_vol_zscore20_pos` | volume_filter | 294 | 2.1338 | 1.5488 | 0.571 | -15.78 |
| 8 | `f1_dot10_h0_dc123` | entry_threshold | 317 | 1.9125 | 1.4415 | 0.568 | -23.35 |
| 9 | `f1_dot5_h03_dc23` | entry_threshold | 599 | 1.3465 | 1.3951 | 0.536 | -34.62 |
| 10 | `f1_dot5_h0_dc23` | entry_threshold | 268 | 2.0046 | 1.3893 | 0.586 | -17.50 |

Full table: `leaderboard.csv` (37 rows).

## Did any cell beat Pilot 4 baseline by ≥ +0.10 deflated with N ≥ 200?

**NO.** Zero cells clear the winner-selection hurdle:

- Required: Sx_deflated ≥ 1.9324 + 0.10 = **2.0324**, N ≥ 200, max_dd > -60, Sharpe ≥ 1.0.
- Best Pilot 5 cell other than the P4-baseline duplicates: `f1_dot7_h03_dc123` at Sx_deflated **1.8604** (Δ = **−0.072** vs baseline).
- Highest raw Sharpe (2.80, `f1_dot5_h3_dc3`) has N=57 — far too noisy to ship, and deflated Sharpe is only 0.895.
- No Family 2 (volume) or Family 3 (confirmation) cell clears the hurdle either.

## Family-by-family best vs Pilot 4 baseline

| Family | Best cell | N | Sharpe | Sx_deflated | Δ vs P4 baseline (Sx_def) | Beats P4? |
|---|---|---:|---:|---:|---:|:---:|
| F1 — entry threshold | `f1_dot5_h03_dc123` (= P4 baseline) | 972 | 1.4641 | 1.9324 | 0.000 | tie |
| F1 — best non-baseline | `f1_dot7_h03_dc123` | 933 | 1.4388 | 1.8604 | −0.072 | NO |
| F2 — volume | `f2_vol_zscore20_pos` | 294 | 2.1338 | 1.5488 | −0.384 | NO |
| F3 — confirmation | `f3_raf_major_buy_event` | 120 | 1.3787 | 0.6388 | −1.294 | NO |

## Special analysis — dot_count_min sweep (Carter's "wait til 5 dots")

For the broadest entry mode (`h03_dc123`, identical to Pilot 4 baseline except for the dot-count threshold):

| dot_count_min | N | Sharpe | Sx_deflated |
|---:|---:|---:|---:|
| 5 | 972 | 1.4641 | **1.9324** |
| 7 | 933 | 1.4388 | 1.8604 |
| 10 | 836 | 1.4148 | 1.7317 |

**Strictly monotone DECREASE** from 5 → 7 → 10. **5 wins.** This precisely validates Carter's discretionary rule "wait til 5 dots have printed": demanding more than 5 dots removes good entries without meaningfully tightening the loss tail, and the deflated Sharpe falls because both the raw Sharpe and the trade count drop. Same pattern holds for every histogram/dot-color combo where the result is statistically meaningful.

## Risk note — overly restrictive filters

Several cells produce eye-catching raw Sharpe but vanishingly small samples; their deflated Sharpe penalizes them correctly:

| Cell | N | Sharpe | Sx_def | Comment |
|---|---:|---:|---:|---|
| `f1_dot10_h3_dc3` | 41 | 3.153 | 0.855 | Far below the N≥200 floor — not shippable. |
| `f1_dot5_h3_dc3` | 57 | 2.800 | 0.895 | Same — sample too small. |
| `f3_ten_x_long_entry_bar` | 23 | 2.668 | 0.542 | Confirmation filter too restrictive. |
| `f2_vol_below_vwap` | 68 | 2.605 | 0.909 | Below-VWAP entries are rare here. |
| `f1_dot7_h3_dc3` | 53 | 2.836 | 0.874 | Sample too small. |
| `f1_dot5_h03_dc3` | 146 | 2.547 | 1.303 | Close to floor; orange-only dots over-tighten. |
| `f3_hilo_up_signal_any_major` | 63 | 1.363 | 0.458 | Confirmation filter trims to a non-representative slice. |

These are warnings, not signals — the deflation penalty correctly identifies them as noise.

## Confirmation-family weakness

Every Family 3 cell **lowers** hit rate from the 0.528 baseline (`raf__major_buy_event` 0.433, `b3__b3_bull` 0.429, `hilo__up_signal_any_major` 0.413). Adding a secondary momentum/breakout confirmation on top of the Squeeze Ultra entry over-conditions the entry and pushes the strategy into trades that have already moved — a worse spot for a debit spread. This family is dead.

## SHIP recommendation

**Pilot 4 winner `spr_L15_S25_dte20_exit_atr3_touch` remains the SHIP combo.** No Pilot 5 cell improves on it by enough margin (≥ +0.10 deflated Sharpe with N ≥ 200) to justify added filter complexity.

- Pilot 5 confirms two important things:
  1. The Pilot 4 baseline entry rule (Carter's literal rule) is the optimum on this universe and window — adding restrictions only reduces trade count and deflated Sharpe.
  2. Volume filters and secondary-confirmation filters as researched here add no edge on top of the locked Squeeze Ultra + EMA-stack + ATR-zone entry.

## Best Pilot 5 finding (future candidate, not shippable now)

`f1_dot7_h03_dc123` — N=933, Sharpe=1.4388, Sx_deflated=1.8604, hit=0.527, max_dd=-55.02. Functionally indistinguishable from baseline. Worth re-checking in a future window with more recent data, but not a SHIP candidate today.

## File paths

- Run script: `pilot_5_2026_05_12/run_pilot5.py`
- Log: `pilot_5_2026_05_12/logs/run_pilot5.log`
- Per-cell trades: `pilot_5_2026_05_12/trades_per_cell/<cell_name>.parquet` (37 files)
- Per-cell summary JSON: `pilot_5_2026_05_12/summary_per_cell/<cell_name>.json` (37 files)
- Leaderboard: `pilot_5_2026_05_12/leaderboard.csv`
- Verdict: this file
