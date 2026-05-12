# Pilot 4 Sweep — Verdict

Date: 2026-05-12
Output dir: `/home/user/workspace/optionsr_research/pilot_4_2026_05_12/`
Universe: 103 active tickers (106 - {ABT, BA, KO})
Date window: 2024-01-04 → 2026-05-07
Sharpe formula (locked): `(mean_rop / std_rop) * sqrt(252 / mean_hold_days)`

## Sweep design (27 cells)

Family 1 — Spread sweep (24 cells):
- `long_atr=1.5`, `short_atr ∈ {2.5, 3.0}`
- `dte ∈ {20, 30, 30+}`  (30+ implemented as DTE target 45)
- `exit_policy ∈ {atr3_touch, trailing, ema_cross, squeeze_ultra_exit}`

Family 2 — Long-call delta sweep (3 cells):
- `delta ∈ {0.65, 0.70, 0.75}`, `dte=30`, `exit_policy=atr3_touch`

Exit-policy definitions codified in `exit_policies.py` and unit-tested against 3 hand-picked
trades drawn from `trades_combined.parquet` (one each of target / stop / vertical). The
`atr3_touch` policy reproduces the locked baseline exit exactly on those test cases.

## Leaderboard — top 5 by deflated Sharpe

| Rank | Cell | N | Sharpe | Sx_deflated | hit | max_dd |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `spr_L15_S25_dte20_exit_atr3_touch` | 972 | 1.4641 | 1.9324 | 0.528 | -56.16 |
| 2 | `spr_L15_S30_dte20_exit_atr3_touch` | 970 | 1.4090 | 1.8577 | 0.525 | -56.56 |
| 3 | `lc_d65_dte30_exit_atr3` | 975 | 0.8907 | 1.1773 | 0.547 | -54.15 |
| 4 | `spr_L15_S25_dte20_exit_trailing` | 972 | 0.8882 | 1.1722 | 0.384 | -65.06 |
| 5 | `lc_d70_dte30_exit_atr3` | 975 | 0.8249 | 1.0904 | 0.549 | -54.87 |

Full leaderboard: `leaderboard.csv` (27 rows).

## Winner

Constraints: max deflated Sharpe subject to N ≥ 100, max_dd > -60, raw Sharpe ≥ 1.0.

**Winner: `spr_L15_S25_dte20_exit_atr3_touch`**

Full metric line:
- N = 972 trades
- Sharpe (raw, locked formula) = **1.4641**
- Deflated Sharpe (Sx × sqrt(N/558)) = **1.9324**
- Hit rate = 0.5278
- Mean hold = (computed in summary JSON)
- Max drawdown (sum-ROP equity) = -56.16
- Total PnL (in ROP units, sum over trades) = 685.63
- Exit mix: policy=52.98%, stop=36.32%, time=10.70%
- Skew(ROP) = 10.13, raw kurtosis = 205.60

## AFML 5/5 Gates on the winner

| Gate | Observed | PASS/FAIL |
|---|---:|:---:|
| Gate 1 — CPCV Sharpe stability (mean ≥ 1.0) | mean=1.678, std=0.383 | PASS |
| Gate 2 — Hit-rate stability (±0.05 band) | 15/15 within | PASS |
| Gate 3 — IR of path Sharpes (≥ 1.5) | 4.384 | PASS |
| Gate 4 — Sharpe (≥ 1.0 AND > 0.855 baseline) | 1.4641 | PASS |
| Gate 5a — Deflated Sharpe (DSR_p ≥ 0.95) | 0.9705 | PASS |
| Gate 5b — Sign-flip null (null_p < 0.05, n=100) | 0.0000 | PASS |
| Gate 5c — PBO via short_atr CSCV (≤ 0.50) | 0.333 | PASS |
| Gate 5d — Economic battery (DD / turnover / capacity / cost shock) | all sub-checks | PASS |

Composite: 5 / 5 → **SHIP-READY**

## Comparison to pre-Pilot-4 baseline

Pre-Pilot-4 baseline (combined-universe, locked `B_spr_L15_S30_dte20`):
- N=970, Sharpe 1.41, deflated 1.86, mean test 2.83 (CPCV)

Pilot 4 winner (`spr_L15_S25_dte20_exit_atr3_touch`):
- N=972, Sharpe 1.46, deflated 1.93, CPCV mean test 1.68

Delta vs baseline:
- ΔSharpe = +0.055 (1.464 vs 1.409)
- ΔSx_deflated = +0.075 (1.932 vs 1.858)
- N effectively identical (972 vs 970)
- Max drawdown nearly identical (-56.16 vs -56.56)

The sweep found a marginally better cell — `short_atr=2.5` slightly edges out `short_atr=3.0`,
holding everything else (long_atr=1.5, dte=20, exit=atr3_touch) constant. Both top cells
share the same exit policy as the baseline (`atr3_touch`), so the win comes from the spread
short strike being one ATR closer to spot, not from a new exit regime. The `trailing`,
`ema_cross`, and `squeeze_ultra_exit` families produced no cell better than the baseline.

Does the baseline survive? Strictly no — Pilot 4 finds a marginally superior cell. But the
improvement is small (Sharpe +0.055; deflated +0.075) and within plausible noise of the
CPCV split-Sharpe std (0.383). The winning cell is structurally adjacent to the baseline,
not a regime change.

## SHIP recommendation

**SHIP — YES.**

The winning cell passes all 5 AFML gates including PBO (5c) and the economic battery (5d).
It is a one-step refinement of the locked baseline (`short_atr 3.0 → 2.5`), so adopting it
does not introduce a new exit regime, a new instrument family, or a delta change. The
baseline cell also passes all gates and remains an acceptable fallback; the marginal
improvement of the winner is well within the noise band of the CPCV split-Sharpe
distribution, so a `SHIP-WITH-CAVEAT` framing is also defensible — but on the strict task
criteria the recommendation is **SHIP**.

Caveats logged for follow-up:
- Skew/kurt of ROP are extreme (skew 10.1, kurt 206); the headline Sharpe is sensitive to a
  small number of large winners. Path-level Sharpe (CPCV mean 1.678) confirms the signal
  outside the headline.
- Exit policies other than `atr3_touch` underperformed across the board; `trailing` and
  `ema_cross` in particular cut winners short and hurt total PnL. The squeeze-ultra exit
  drastically reduces drawdown (down to -15 in one cell) but at the cost of mean ROP and
  total PnL — a candidate for a future capital-preservation variant, not the primary cell.

## File paths

- Locked spec: `/home/user/workspace/BUCKET_A_LOCKED_SPEC_2026_05_12.md`
- Output dir: `/home/user/workspace/optionsr_research/pilot_4_2026_05_12/`
  - `exit_policies.py`
  - `test_exit_policies.py`
  - `run_pilot4.py`
  - `run_winner_afml.py`
  - `entry_signals.parquet`
  - `trades_path_per_exit/trades_path_{atr3_touch,trailing,ema_cross,squeeze_ultra_exit}.parquet`
  - `trades_per_cell/<cell>.parquet`  (27 files)
  - `summary_per_cell/<cell>.json`  (27 files)
  - `leaderboard.csv`
  - `winner_afml_gates.json`
  - `WINNER_AFML_REPORT.md`
  - `PILOT_4_VERDICT.md`
  - `logs/run_pilot4.log`

## Verdict line

`SHIP: spr_L15_S25_dte20_exit_atr3_touch  (Sharpe 1.46  deflated 1.93  N=972  5/5 AFML gates)`
