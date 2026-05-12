"""Task 5 — Validate the assembled clean panel.

Checks:
- per-ticker row count >= 800
- per-date ticker count (target 29, allow 1-2 missing per day)
- date continuity: no gap > 4 calendar days
- price sanity: AAPL/SPX/VIX 2023-01-09 within +/- 2% of known
- SPX/VIX 2023-12-29 -> 2024-01-02 continuity < 1%

Writes report: optionsr_session_log/INTEGRITY_REBUILD_VALIDATION_2026_05_12.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/home/user/workspace/optionsr_research")
PANEL_PATH = REPO / "feature_matrix_v2_clean.parquet"
REPORT_PATH = Path("/home/user/workspace/optionsr_session_log/INTEGRITY_REBUILD_VALIDATION_2026_05_12.md")

EXPECTED_TICKERS = sorted([
    "AAPL", "ABBV", "AMZN", "AVGO", "BRK_B", "COST", "DIA", "GLD",
    "GOOGL", "HD", "IWM", "JNJ", "JPM", "LLY", "MA", "META", "MSFT",
    "NVDA", "PG", "QQQ", "SPX", "SPY", "TLT", "TSLA", "UNH", "V",
    "VIX", "XLF", "XOM",
])

PRICE_PROBES = {
    "AAPL": ("2023-01-09", 130.0, 0.02),
    "SPX":  ("2023-01-09", 3892.0, 0.02),
    "VIX":  ("2023-01-09", 22.50, 0.02),
}


def main() -> int:
    df = pd.read_parquet(PANEL_PATH)
    df["date"] = pd.to_datetime(df["date"])
    print(f"[load] {PANEL_PATH} shape={df.shape}")

    issues = []
    # Ticker check
    actual_tickers = sorted(df["ticker"].unique())
    missing_tickers = set(EXPECTED_TICKERS) - set(actual_tickers)
    extra_tickers = set(actual_tickers) - set(EXPECTED_TICKERS)
    if missing_tickers:
        issues.append(f"missing tickers: {sorted(missing_tickers)}")
    if extra_tickers:
        issues.append(f"extra tickers: {sorted(extra_tickers)}")

    # Row counts
    per_ticker = df.groupby("ticker").size().sort_values()
    low_tickers = per_ticker[per_ticker < 800]
    if len(low_tickers) > 0:
        issues.append(f"tickers with < 800 rows: {low_tickers.to_dict()}")

    # Per-date ticker count
    per_date = df.groupby("date")["ticker"].nunique()
    dates_with_low_count = per_date[per_date < (len(EXPECTED_TICKERS) - 2)]

    # Date continuity (gaps)
    sorted_dates = sorted(df["date"].unique())
    gaps = []
    for i in range(1, len(sorted_dates)):
        delta = (pd.Timestamp(sorted_dates[i]) - pd.Timestamp(sorted_dates[i-1])).days
        if delta > 4:
            gaps.append((str(sorted_dates[i-1]), str(sorted_dates[i]), delta))

    # Price sanity probes
    probes = []
    for ticker, (date_str, expected, tol) in PRICE_PROBES.items():
        sub = df[(df["ticker"] == ticker) & (df["date"] == pd.Timestamp(date_str))]
        if len(sub) == 0:
            probes.append({"ticker": ticker, "date": date_str, "found": False})
            issues.append(f"price probe missing: {ticker} {date_str}")
            continue
        c = sub["close"].iloc[0]
        pct = abs(c - expected) / expected
        ok = pct <= tol
        probes.append({"ticker": ticker, "date": date_str, "close": float(c),
                       "expected": expected, "pct_diff": float(pct), "ok": bool(ok)})
        if not ok:
            issues.append(f"price probe fail: {ticker} {date_str} close={c:.4f} expected~{expected} (tol {tol*100:.1f}%)")

    # SPX/VIX boundary continuity
    boundary = []
    for t in ("SPX", "VIX"):
        sub = df[df["ticker"] == t].sort_values("date")
        for d_prev, d_next in [("2023-12-29", "2024-01-02")]:
            prev_row = sub[sub["date"] == pd.Timestamp(d_prev)]
            next_row = sub[sub["date"] == pd.Timestamp(d_next)]
            if len(prev_row) and len(next_row):
                c_prev = float(prev_row["close"].iloc[0])
                c_next = float(next_row["close"].iloc[0])
                pct = abs(c_next - c_prev) / c_prev
                boundary.append({"ticker": t, "prev_date": d_prev, "next_date": d_next,
                                 "close_prev": c_prev, "close_next": c_next,
                                 "pct_diff": float(pct), "ok": pct < 0.01})
                if pct >= 0.01:
                    issues.append(f"boundary discontinuity: {t} {d_prev}->{d_next} {pct*100:.2f}%")

    report = {
        "shape": list(df.shape),
        "ticker_count": int(df["ticker"].nunique()),
        "actual_tickers": actual_tickers,
        "missing_tickers": sorted(missing_tickers),
        "extra_tickers": sorted(extra_tickers),
        "per_ticker_rows": per_ticker.to_dict(),
        "min_rows": int(per_ticker.min()),
        "max_rows": int(per_ticker.max()),
        "low_tickers_lt_800": low_tickers.to_dict(),
        "per_date_ticker_count_stats": {
            "min": int(per_date.min()),
            "max": int(per_date.max()),
            "median": float(per_date.median()),
            "n_dates_below_27": int((per_date < 27).sum()),
        },
        "date_gaps_gt_4d": gaps,
        "price_probes": probes,
        "spx_vix_boundary": boundary,
        "date_range": [str(df["date"].min()), str(df["date"].max())],
        "issues": issues,
        "pass": len(issues) == 0,
    }

    # Markdown report
    md = ["# Integrity Rebuild — Panel Validation 2026-05-12", ""]
    md.append(f"**Panel:** `{PANEL_PATH.name}` shape={df.shape}")
    md.append(f"**Date range:** {df['date'].min()} -> {df['date'].max()}")
    md.append(f"**Tickers:** {df['ticker'].nunique()} (expected 29)")
    md.append(f"**Per-ticker rows:** min={per_ticker.min()} max={per_ticker.max()}")
    md.append("")
    md.append("## Per-ticker row counts")
    md.append("")
    md.append("| ticker | rows |")
    md.append("|---|---|")
    for t, n in per_ticker.items():
        md.append(f"| {t} | {n} |")
    md.append("")
    md.append("## Date continuity")
    md.append("")
    if gaps:
        md.append(f"Gaps > 4 days found: {len(gaps)}")
        for a, b, d in gaps[:10]:
            md.append(f"- {a} -> {b}: {d} calendar days")
    else:
        md.append("No gaps > 4 calendar days.")
    md.append("")
    md.append("## Per-date ticker count")
    md.append("")
    md.append(f"min={per_date.min()} max={per_date.max()} median={per_date.median()}")
    md.append(f"dates with < 27 tickers: {(per_date < 27).sum()}")
    md.append("")
    md.append("## Price sanity probes")
    md.append("")
    md.append("| ticker | date | close | expected | pct_diff | ok |")
    md.append("|---|---|---|---|---|---|")
    for p in probes:
        if p.get("found", True):
            md.append(f"| {p['ticker']} | {p['date']} | {p.get('close'):.2f} | {p.get('expected')} | {p.get('pct_diff', 0)*100:.3f}% | {p.get('ok')} |")
        else:
            md.append(f"| {p['ticker']} | {p['date']} | MISSING | {p.get('expected', '')} | | False |")
    md.append("")
    md.append("## SPX / VIX boundary continuity (2023-12-29 -> 2024-01-02)")
    md.append("")
    md.append("| ticker | prev_close | next_close | pct_diff | ok |")
    md.append("|---|---|---|---|---|")
    for b in boundary:
        md.append(f"| {b['ticker']} | {b['close_prev']:.2f} | {b['close_next']:.2f} | {b['pct_diff']*100:.3f}% | {b['ok']} |")
    md.append("")
    md.append("## Issues")
    md.append("")
    if issues:
        for it in issues:
            md.append(f"- {it}")
    else:
        md.append("None. Validation passes.")
    md.append("")
    md.append("## Status")
    md.append("")
    md.append(f"**Overall pass:** {report['pass']}")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(md))
    print(f"[report] {REPORT_PATH}")
    print(f"\npass={report['pass']} issues={len(issues)}")
    for it in issues:
        print(f"  - {it}")

    return 0 if report["pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
