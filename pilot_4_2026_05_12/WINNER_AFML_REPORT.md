# Pilot 4 Winner — AFML 5/5 Gates Report

Date: 2026-05-12
Winner cell: `spr_L15_S25_dte20_exit_atr3_touch`
N=972 trades over 79 active tickers (universe = 103 active after ABT/BA/KO drop).

## Headline metrics

| Metric | Value |
|---|---:|
| Sharpe (mean/std × sqrt(252/mean_hold)) | 1.4641 |
| Deflated Sharpe Sx × sqrt(N/558) | 1.9324 |
| Hit rate | 0.5278 |
| Max drawdown (ROP units) | -56.16 |
| Mean ROP | (see leaderboard.csv) |
| Skew(ROP) | 10.13 |
| Kurt(ROP) raw | 205.60 |

## Gate-by-gate

| Gate | Threshold | Observed | PASS/FAIL |
|---|---|---:|:---:|
| Gate 1 — CPCV split-Sharpe stability | mean ≥ 1.0 | mean=1.678, std=0.383 | PASS |
| Gate 2 — Hit-rate stability across paths | within ±0.05 | 15/15 within band | PASS |
| Gate 3 — Information ratio of path Sharpes | IR ≥ 1.5 | 4.384 | PASS |
| Gate 4 — Sharpe absolute & vs Pilot-1 baseline | ≥1.0 AND > 0.855 | 1.4641 | PASS |
| Gate 5a — Deflated Sharpe (n_trials=50) | DSR_p ≥ 0.95 | 0.9705 | PASS |
| Gate 5b — Sign-flip synthetic null (100 shuffles) | null_p < 0.05 | 0.0000 | PASS |
| Gate 5c — PBO via short_atr sweep (3 cells) | PBO ≤ 0.50 | 0.333 | PASS |
| Gate 5d — Economic battery (max_dd, turnover, capacity, cost shock) | all sub-checks | turnover=5.29/yr, capacity=61/79, sr_post_cost=1.397 | PASS |

Composite: 5 / 5  →  **SHIP-READY**

Files:
- Winner trades: `trades_per_cell/spr_L15_S25_dte20_exit_atr3_touch.parquet`
- Gates JSON: `winner_afml_gates.json`
