# OptionsR Research

Research, backtests, and validation gates for a systematic options trading platform built around the **Bucket A** strategy family (squeeze-based call-debit spreads on a curated universe).

This repo is the **research surface**. The production runner lives in a separate `optionsr-platform` repo. Findings here are versioned, audited, and gated before any signal is promoted to live.

---

## Status

| Bucket | Status | Sharpe (annualized) | Deflated | AFML 5/5 | N |
| --- | --- | --- | --- | --- | --- |
| **A — Squeeze Ultra spread** | **SHIPPED 2026-05-12** | 1.464 | 1.932 | PASS | 972 |
| B–L (11 remaining buckets) | Template-pending | — | — | — | — |

Canonical reference: [`docs/bucket_a/BUCKET_A_FINAL_SHIP_REPORT_2026_05_12.md`](docs/bucket_a/BUCKET_A_FINAL_SHIP_REPORT_2026_05_12.md).

---

## Bucket A — locked spec

- **Timeframe:** daily
- **Regime gate:** S&P bullish or turning bullish (current gate; A5/C3 alternatives under review)
- **Entry zone:** within ±1 ATR of the 21 EMA
- **Indicator:** Squeeze Ultra — enter while dots are black, red, or orange (counts {1,2,3}), with a Carter ≥5-dot warmup, and momentum histogram ∈ {0 = yellow, 3 = cyan}
- **Contract:** call debit spread, long ≈ spot + 1.5 ATR, short ≈ spot + 2.5 ATR, DTE 20
- **Exit:** first close ≥ spot + 3 ATR target, OR two consecutive closes ≤ −2 ATR stop, OR 30 trading days
- **Universe:** 103 active tickers (canonical 106 minus ABT, BA, KO)
- **Date window:** 2024-01-04 → 2026-05-07

Full lock and rationale in [`docs/bucket_a/BUCKET_A_LOCKED_SPEC_2026_05_12.md`](docs/bucket_a/BUCKET_A_LOCKED_SPEC_2026_05_12.md).

---

## Sharpe formula (locked)

```
sharpe = (mean_rop / std_rop) * sqrt(252 / mean_hold_days)
```

Every other annualization in the codebase was treated as a bug and patched. Re-audit any new script against this form before trusting results.

---

## Layout

```
docs/bucket_a/                  Canonical SHIP report and locked spec
src/                            Backtest engine, feature builders, gates
scripts/                        Pipeline drivers and one-off audits
tests/                          Unit and regression tests
data/                           Reference manifests (universe, calendars)

# Bucket A research artifacts (this session)
locked_spec_backtest_2026_05_12/    Clean baseline on locked spec
spread_coverage_audit/              Strike availability audit
instrument_sweep_2026_05_12/        49-cell contract sweep — winner identified
universe_expansion_2026_05_12/      49 ORATS backfill, combined-universe results
bucket_a_combined_afml_gates/       AFML 5/5 (post-expansion) PASS
bucket_a_combined_held_out/         Held-out ticker robustness (mean 2.83)
pilot_4_2026_05_12/                 Contract dim sweep (27 cells)
pilot_5_2026_05_12/                 Entry threshold + volume + indicator stack (37 cells)
pilot_5R_2026_05_12/                RAF retest (13 cells)
regime_audit_2026_05_12/            Regime classifier audit (13 cells)
sharpe_audit_2026_05_12/            Sharpe-formula reconciliation

# Earlier methodology runs
pilot_2_8_revised_*/                Indicator/threshold sweeps (legacy)
pilot_3_*/                          Triple-barrier + meta-label work
m_a4/                               AFML M_A4 batch results
long_call_leakage/                  Long-call leakage diagnosis
bucket_a/                           Original Bucket A sleeve
```

---

## Raw data lives in S3, not git

Raw ORATS data (~4.3 GB, ~24K day-files) and large feature matrices (3 files at 57–61 MB each) are excluded by `.gitignore` and uploaded to S3.

- Raw chains: `s3://<bucket>/orats_data/`
- Feature matrices: `s3://<bucket>/optionsr_research/feature_matrices/`

Bucket name and pull script will be added once the upload completes.

---

## Reproducing the Bucket A SHIP result

1. Sync raw ORATS data from S3 to `../orats_data/`.
2. Sync `feature_matrix_v3_regime_expanded_leakfree_plus_volume.parquet` to the repo root.
3. Run the locked cell:
   ```bash
   python scripts/run_locked_spec_backtest.py --cell spr_L15_S25_dte20_exit_atr3_touch
   ```
4. Validate against the SHIP report metrics: N = 972, Sharpe 1.464, Deflated 1.932, hit 52.8%, max DD −56.16.

---

## Standing rules

1. Re-read the locked spec before any new pilot or sweep.
2. Use ORATS only — no ThetaData.
3. Universe is the 103-ticker active set unless explicitly expanding.
4. Import backtest functions via `importlib`; never copy-paste backtest logic.
5. If config deviates from the locked spec, halt and write `HALT_REASON.md` instead of running.

---

## License

Proprietary. Internal research repo.
