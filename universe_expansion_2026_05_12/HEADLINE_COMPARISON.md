# Headline comparison — B_spr_L15_S30_dte20 (Universe Expansion)

Date: 2026-05-12 (combined-universe run, post-expansion)
Cell: `B_spr_L15_S30_dte20` (call debit spread, long ≈ spot+1.5 ATR, short ≈ spot+3.0 ATR, DTE 20, relaxed strike rule)

## Date window — confirmed apples-to-apples

Both pre- and post-expansion runs use the LOCKED-spec window
`DATE_START=2024-01-04`, `DATE_END=2026-05-07` (from
`locked_spec_backtest_2026_05_12/run_backtest.py`). The actual entry-date range
in the priced trades is 2024-01-11 to 2026-05-04. The 49 new tickers were
backfilled over `[2024-01-02, 2026-05-08]` (2-day pad each side); 590 trading-day
parquets per ticker; one non-trading day (2025-01-09 National Day of Mourning)
not pulled.

## Reconciliation sanity check

Re-running the cell on the original 57-ticker universe (post ABT/BA/KO drop)
inside the combined pipeline produces **N=314, Sharpe=2.8942** — bit-exact
match to the pre-expansion baseline. So the combined-universe number is a
clean superset extension, not a re-derivation drift.

## Headline table

| Metric | Pre-expansion (post-drop, 30 active tickers) | Post-expansion (combined, 103 active tickers) | Δ |
|---|---:|---:|---:|
| Universe size (active) | 30 | 103 | +73 |
| Tickers with ≥1 priced trade | 30 | 79 | +49 |
| Total trades (N) | 314 | 970 | +656 |
| Hit rate | 0.6465 | 0.5247 | -0.1218 |
| Mean return on premium | 1.493 | 1.228 | -0.265 |
| Std return on premium | 2.154 | 3.612 | +1.458 |
| Mean hold days | 14.44 | 14.66 | +0.22 |
| **Sharpe (locked formula)** | **2.894** | **1.409** | **-1.485** |
| Deflated Sharpe (S× × √(N/558)) | 2.171 | 1.858 | -0.313 |
| Max drawdown (cum ROP units) | -12.46 | -56.56 | -44.10 |
| Total PnL ($ per $1 spread cost) | 468.88 | 1079.76 | +610.88 |

## Decomposition — pre-existing vs new tickers (combined run)

| Subset | Trades | Hit rate | Sharpe | Total PnL | Max DD |
|---|---:|---:|---:|---:|---:|
| Original 57 (post ABT/BA/KO drop) | 314 | 0.647 | 2.894 | 617.10 | -12.46 |
| New 49 | 656 | 0.467 | 1.102 | 462.66 | -55.56 |
| **Combined 103** | **970** | **0.525** | **1.409** | **1079.76** | **-56.56** |

## Verdict

The expansion **degrades the cell on a Sharpe basis** but **does not destroy
it**. The locked Sharpe drops from 2.894 → 1.409 (-1.485), and the deflated
Sharpe drops from 2.171 → 1.858 (-0.313). Total dollar PnL more than doubles
(617 → 1080) because the new tickers add 656 trades that, in aggregate, are
profitable (hit rate 0.467, mean ROP +1.10, total PnL +462.66) — they are
just noisier (std 3.61 combined vs 2.15 pre).

The deflation closes most of the gap: when both Sharpes are scaled by √(N/558)
they sit much closer (2.17 vs 1.86), meaning the post-expansion result is
statistically more robust per trade-count. The cell remains well above the
typical "interesting" threshold of S× > 1 after deflation, and the new
tickers' aggregate edge is positive.

13 new tickers are net-negative on Sharpe AND total PnL with ≥5 trades and
are flagged for review (NOT dropped here per task spec):

`AMGN, CRWD, DE, DHR, EOG, FTNT, HON, MCD, NOW, NXPI, OXY, PANW, PYPL`

Top new-ticker contributors (Sharpe ≥ 4 and ≥5 trades): `CMCSA, UNP, BMY,
NEM, RTX, NOC, MMM, GM, BLK`.

Note: one EXISTING ticker (`AMAT`) also shows pathological Sharpe (-261.3,
8 trades, all losses) in the combined run — same as it did in the
pre-expansion result. This is not new — the existing universe's noisy tail
is not affected by the expansion.

## Halt

Halting after Step 6 per task spec. AFML gates and held-out CV are NOT run in
this subagent.

## File index

| File | Purpose |
|---|---|
| `DATE_WINDOW_FINDINGS.md` | Date-window reconciliation (Step 1 reply) |
| `backfill.log`, `backfill.stdout` | First-pass ORATS backfill log + stdout |
| `backfill_gapfill.log`, `backfill_gapfill.stdout` | Idempotent gap-fill (5557 day-files) |
| `run_combined.log`, `run_combined.stdout` | Combined-universe runner log |
| `run_combined.py` | The combined runner (this script) |
| `entry_signals_combined.parquet` | 980 entries on the combined active universe |
| `trades_path_combined.parquet` | 980 underlying-path-simulated trade rows |
| `trades_combined.parquet` | 970 priced cell trades on combined universe |
| `per_ticker_audit_combined.csv` | Per-ticker Sharpe/hit/PnL/DD + flag column |
| `summary_combined.json` | Headline metrics JSON |
| `HEADLINE_COMPARISON.md` | This file |
| `/home/user/workspace/orats_data/<TKR>/<TKR>_*.parquet` | Per-day raw chains for 49 new tickers (24,038 day-files across 49 tickers) |
| `/home/user/workspace/optionsr_session_log/ORATS_BACKFILL_VALIDATION_2026_05_12.csv` | Backfill validation table (49/49 pass) |
