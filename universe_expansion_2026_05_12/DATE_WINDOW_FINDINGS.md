# Universe Expansion — Date-Window Confirmation (2026-05-12)

## Source of truth inspected

1. `optionsr_research/instrument_sweep_2026_05_12/trades_per_cell/B_spr_L15_S30_dte20.parquet`
   - rows: 382
   - entry_date min: **2024-01-11**
   - entry_date max: **2026-05-04**
   - exit_date min: 2024-01-19
   - exit_date max: 2026-05-07
   - tickers represented in trade output: 33 (out of 57-universe nominal)

2. `optionsr_research/locked_spec_backtest_2026_05_12/run_backtest.py`
   - Constants (lines 75-76): `DATE_START = pd.Timestamp("2024-01-04")`, `DATE_END = pd.Timestamp("2026-05-07")`
   - The entry-evaluation window is hard-coded to 2024-01-04 .. 2026-05-07
   - Indicator history is read from before DATE_START but the entry mask is bounded

3. `optionsr_research/feature_matrix_v3_regime_expanded_leakfree_plus_volume.parquet`
   - shape: 89034 x 384, **106 tickers** (existing 57 + the 49 new)
   - date span across all tickers: 2023-01-03 to 2026-05-08
   - All 49 new tickers are present in the feature matrix with full 840-row coverage each

4. `optionsr_research/bucket_a/pilot_2_8/_working_frame.parquet`
   - shape: 89034 x 18, 106 tickers (existing 57 + 49 new), 2023-01-03 to 2026-05-08
   - All 49 new tickers are also present in the working frame

## What is actually missing

The feature matrix and working frame already include the 49 new tickers with bars +
indicators. What is missing is the **per-ticker ORATS option-chain parquets** under
`/home/user/workspace/orats_data/<TICKER>/<TICKER>_<YYYY-MM-DD>.parquet`. The
dispatcher's resolution order (local API ingest > S3) returns None for all 49 new
tickers because neither path has files for them.

## Effective backfill window — DECISION

The instrument-sweep cell uses `entry_date in [2024-01-11, 2026-05-04]` and reads
chains at `entry_date` and `exit_date` (exit_date max 2026-05-07). The locked-spec
backtest enforces `DATE_START = 2024-01-04` and `DATE_END = 2026-05-07`.

We will pull ORATS chains for the 49 new tickers over `[2024-01-02, 2026-05-08]` —
a 2-day pad on either side of the locked-spec window so that the path simulator can
read chains for boundary exit dates if any signal fires on 2024-01-04 itself (the
existing universe was pulled over a wider span but the backtest only uses the 2024+
window). When we re-run the cell on the combined universe in Step 4, the entry mask
in `run_backtest.py` enforces 2024-01-04..2026-05-07 for BOTH old and new tickers,
so the comparison is apples-to-apples by construction.

No data is pulled from 2019-2023 for either side.

## Trading-day index source

`api_adapter_v1.py` derives the trading-day calendar from
`_orats_keys_index.json` (AAPL date list, 2023+). That index does not necessarily
cover dates before 2023 nor after the last existing S3 dump. For 2024-01-02 .. today
the index covers the entire window, and `pd.bdate_range` is the safety fallback.

## Plan

1. Backfill via `api_adapter_v1.py` parallel runner, 49 tickers x ~588 trading days
   over [2024-01-02, 2026-05-08]. Output goes to `orats_data/<TKR>/<TKR>_YYYY-MM-DD.parquet`.
2. Also stash per-symbol concatenated parquets in
   `_phase_2_5_per_symbol_expansion_2026_05_12/` (one parquet per ticker, all dates)
   to satisfy the task's per-symbol staging requirement.
3. Feature matrix already contains all 49 tickers — no recomputation needed.
4. Re-run `B_spr_L15_S30_dte20` cell on combined universe using the existing sweep
   `run.py` plumbing, replacing only the trades_path source (must include the 49
   new tickers' entries derived under the same locked spec).

This deviates from the task's literal Step 3 ("append new tickers to feature matrix")
because the matrix already contains them. It does NOT deviate from the locked spec —
the only thing being added is the option-chain data source.
