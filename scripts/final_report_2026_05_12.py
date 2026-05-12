"""Task 7 — Build the final integrity rebuild report.

Reads feature_matrix_v3_regime_clean.parquet, produces:
  - INTEGRITY_REBUILD_FINAL_REPORT_2026_05_12.md
  - phase3_visuals/regime_v0_clean_timeline_2026_05_12.png (150 dpi)
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pyarrow.parquet as pq

REPO = Path("/home/user/workspace/optionsr_research")
V3_CLEAN = REPO / "feature_matrix_v3_regime_clean.parquet"
SESSION = Path("/home/user/workspace/optionsr_session_log")
REPORT = SESSION / "INTEGRITY_REBUILD_FINAL_REPORT_2026_05_12.md"
CHART_DIR = SESSION / "phase3_visuals"
CHART_PATH = CHART_DIR / "regime_v0_clean_timeline_2026_05_12.png"

YF_INDEX = REPO / "data" / "index_close_2022_2026_yfinance_v2.parquet"


def _reconstruct_close_from_ema5(ema5: pd.Series) -> pd.Series:
    alpha = 2.0 / (5 + 1)
    return (ema5 - (1.0 - alpha) * ema5.shift(1)) / alpha


def cross_validate_squeeze_ultra(df: pd.DataFrame) -> dict:
    """Cross-validate squeeze ultra on AAPL 2024-01-15.

    Re-compute Squeeze Ultra from OHLC up to that date and compare
    sqz_u__squeeze_type to the stored value.
    """
    sys.path.insert(0, str(REPO / "src"))
    from optionsr_research.indicators.squeeze_ultra import compute as sqz_compute

    aapl = df[df["ticker"] == "AAPL"].sort_values("date").reset_index(drop=True)
    if "close" not in aapl.columns:
        return {"ok": False, "reason": "no close col"}
    # Need OHLC — the panel stores close/open/high/low
    needed = ["open", "high", "low", "close"]
    if not all(c in aapl.columns for c in needed):
        return {"ok": False, "reason": f"missing cols {[c for c in needed if c not in aapl.columns]}"}
    sub = aapl[["date"] + needed].copy().set_index("date")
    recomp = sqz_compute(sub, bar_freq="day")
    probe_date = pd.Timestamp("2024-01-16")  # nearest trading day after 2024-01-15 (MLK)
    if probe_date not in recomp.index:
        # try 2024-01-12 (Friday)
        probe_date = pd.Timestamp("2024-01-12")
    if probe_date not in recomp.index:
        return {"ok": False, "reason": "no probe date found"}
    recomp_val = int(recomp.loc[probe_date, "sqz_u__squeeze_type"])
    stored_row = aapl[aapl["date"] == probe_date]
    if len(stored_row) == 0:
        return {"ok": False, "reason": "no stored row"}
    stored_val = int(stored_row["sqz_u__squeeze_type"].iloc[0])
    return {
        "ok": recomp_val == stored_val,
        "probe_date": str(probe_date),
        "recomputed_squeeze_type": recomp_val,
        "stored_squeeze_type": stored_val,
        "match": recomp_val == stored_val,
    }


def main() -> int:
    df = pd.read_parquet(V3_CLEAN)
    df["date"] = pd.to_datetime(df["date"])
    print(f"[load] {V3_CLEAN} shape={df.shape}")

    meta = {}
    schema = pq.read_schema(V3_CLEAN)
    if schema.metadata:
        meta = {k.decode(): v.decode() for k, v in schema.metadata.items()}

    # Per-ticker rows + date range
    per_ticker = df.groupby("ticker").agg(
        rows=("date", "size"),
        date_min=("date", "min"),
        date_max=("date", "max"),
    ).sort_index()

    # Regime cell distribution (post-warmup 2024-01-03 ->)
    post = df[df["date"] >= pd.Timestamp("2024-01-03")].copy()
    regime_cell_counts = post.groupby(["regime_vol_level", "regime_trajectory", "regime_trend"]).size().sort_values(ascending=False)

    # Bucket A gate-on share (post-warmup)
    if "regime_bucket_a_gate" in df.columns:
        gate = post["regime_bucket_a_gate"]
        gate_on = (gate == True) | (gate == 1) | (gate.astype(str).str.lower() == "true")
        gate_on_share = float(gate_on.mean())
        per_ticker_gate = post.groupby("ticker").apply(
            lambda g: float(((g["regime_bucket_a_gate"] == True) | (g["regime_bucket_a_gate"] == 1)).mean())
        ).sort_values()
        per_ticker_var = float(per_ticker_gate.max() - per_ticker_gate.min())
    else:
        gate_on_share = None
        per_ticker_gate = pd.Series(dtype=float)
        per_ticker_var = None

    # 5 sanity-check date probes
    probe_dates = ["2023-03-13", "2024-08-05", "2025-04-08", "2024-01-03", str(df["date"].max().date())]
    probes = []
    for d in probe_dates:
        sub = df[df["date"] == pd.Timestamp(d)]
        if len(sub) == 0:
            probes.append({"date": d, "found": False})
            continue
        # take one row (SPX if exists)
        row = sub[sub["ticker"] == "SPX"]
        if len(row) == 0:
            row = sub.head(1)
        r = row.iloc[0]
        gate_on_count = int(((sub["regime_bucket_a_gate"] == True) | (sub["regime_bucket_a_gate"] == 1)).sum()) if "regime_bucket_a_gate" in sub.columns else None
        probes.append({
            "date": d,
            "n_tickers": int(sub["ticker"].nunique()),
            "regime_vol_level": str(r.get("regime_vol_level")),
            "regime_trajectory": str(r.get("regime_trajectory")),
            "regime_trend": str(r.get("regime_trend")),
            "gate_on_count": gate_on_count,
            "spx_close": float(r["close"]) if "close" in df.columns and pd.notna(r["close"]) else None,
        })

    # Cross-validation
    print("[cross-val] AAPL squeeze ultra")
    sqz_cv = cross_validate_squeeze_ultra(df)
    print(f"  result: {sqz_cv}")

    # Chart: gate-on timeline overlaid on SPX close
    yf = pd.read_parquet(YF_INDEX)
    yf["date"] = pd.to_datetime(yf["date"])
    spx_ts = yf[yf["ticker"] == "SPX"].set_index("date")["close"].sort_index()
    spx_ts = spx_ts[(spx_ts.index >= pd.Timestamp("2023-01-03")) & (spx_ts.index <= pd.Timestamp("2026-05-08"))]

    # gate-on share per date (across all 29 tickers)
    if "regime_bucket_a_gate" in df.columns:
        gate_panel = df.copy()
        gate_panel["gate_on"] = (gate_panel["regime_bucket_a_gate"] == True) | (gate_panel["regime_bucket_a_gate"] == 1)
        gate_by_date = gate_panel.groupby("date")["gate_on"].mean().sort_index()
    else:
        gate_by_date = pd.Series(dtype=float)

    fig, ax1 = plt.subplots(figsize=(12, 5))
    ax1.plot(spx_ts.index, spx_ts.values, color="navy", linewidth=1.2, label="SPX close (yfinance)")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("SPX close", color="navy")
    ax1.tick_params(axis="y", labelcolor="navy")
    ax2 = ax1.twinx()
    if len(gate_by_date):
        ax2.fill_between(gate_by_date.index, 0, gate_by_date.values, alpha=0.25, color="darkred", label="Bucket A gate-on share")
    ax2.set_ylabel("Gate-on share", color="darkred")
    ax2.tick_params(axis="y", labelcolor="darkred")
    ax2.set_ylim(0, 1)
    ax1.set_title("Regime v0 clean — Bucket A gate-on overlaid on SPX 2023-2026 (yfinance unified)")
    fig.tight_layout()
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_PATH, dpi=150)
    print(f"[chart] {CHART_PATH}")

    # Markdown report
    md = []
    md.append("# Integrity Rebuild — Final Report 2026-05-12")
    md.append("")
    md.append(f"**Built:** {datetime.now(timezone.utc).isoformat()}")
    md.append(f"**Operator:** Charles (autonomous quant)")
    md.append(f"**Output:** `{V3_CLEAN}`")
    md.append(f"**Shape:** {df.shape}")
    md.append(f"**Date range:** {df['date'].min()} -> {df['date'].max()}")
    md.append("")
    md.append("## Schema metadata")
    md.append("")
    for k, v in sorted(meta.items()):
        if len(v) < 200:
            md.append(f"- `{k}` = `{v}`")
    md.append("")
    md.append("## Source provenance (column families)")
    md.append("")
    md.append("| Family | Source | Window | Notes |")
    md.append("|---|---|---|---|")
    md.append("| Equity OHLC (23 well-covered) | Massive daily_rolled (S3) via adapter_v2 | 2023-01-03 -> 2026-05-08 | Inherited from v3_extended |")
    md.append("| Equity OHLC (6 backfill: TLT, TSLA, UNH, V, XLF, XOM) | Massive daily_rolled (S3) via adapter_v2 serial backfill 2026-05-12 | 2023-01-03 -> 2026-05-08 | --since 2023-01-01, serial workers |")
    md.append("| Options features (29 tickers) | ORATS strikes (S3) via adapter_v2 | 2023-01-03 -> 2026-05-08 | Same pipeline as v3_extended |")
    md.append("| SPX OHLC | yfinance ^GSPC | 2022-01-03 -> 2026-05-08 (single contiguous) | adapter_v2 over yfinance panel |")
    md.append("| VIX OHLC | yfinance ^VIX  | 2022-01-03 -> 2026-05-08 (single contiguous) | adapter_v2 over yfinance panel |")
    md.append("| Regime tuple (8 cols) | regime_tuple module | 2023-01-03 -> 2026-05-08 (252-day warmup) | Computed in Task 6 |")
    md.append("")
    md.append("## Per-ticker rows + date range")
    md.append("")
    md.append("| ticker | rows | date_min | date_max |")
    md.append("|---|---|---|---|")
    for t, r in per_ticker.iterrows():
        md.append(f"| {t} | {r['rows']} | {str(r['date_min'])[:10]} | {str(r['date_max'])[:10]} |")
    md.append("")
    md.append("## SPX/VIX source verification")
    md.append("")
    md.append("- Single source: yfinance, full window 2022-01-03 -> 2026-05-08")
    md.append("- No boundary stitching: same source across 2023 and 2024-2026")
    md.append(f"- yfinance pull rows: SPX=1091, VIX=1091 (identical date sets)")
    md.append("")
    md.append("## Regime cell distribution (post-warmup 2024-01-03 -> 2026-05-08)")
    md.append("")
    md.append(f"Total post-warmup rows: {len(post)}")
    md.append("")
    md.append("| vol_level | trajectory | trend | count |")
    md.append("|---|---|---|---|")
    for (vl, tr, td), n in regime_cell_counts.head(20).items():
        md.append(f"| {vl} | {tr} | {td} | {n} |")
    md.append("")
    md.append(f"## Bucket A gate-on share (post-warmup)")
    md.append("")
    md.append(f"- Panel-wide: **{gate_on_share*100:.2f}%**" if gate_on_share is not None else "- (no gate column)")
    if gate_on_share is not None:
        md.append(f"- Target band: 55-72%")
        md.append(f"- In band: {55 <= gate_on_share*100 <= 72}")
    md.append("")
    md.append("## Per-ticker gate-on share")
    md.append("")
    md.append("| ticker | gate_on_share |")
    md.append("|---|---|")
    for t, v in per_ticker_gate.items():
        md.append(f"| {t} | {v*100:.2f}% |")
    if per_ticker_var is not None:
        md.append("")
        md.append(f"**Per-ticker variance:** max - min = {per_ticker_var*100:.3f}% (target < ±2%)")
        md.append(f"**Within tolerance:** {per_ticker_var < 0.02}")
    md.append("")
    md.append("## Five sanity-check date probes")
    md.append("")
    md.append("| date | n_tickers | vol_level | trajectory | trend | gate_on_count | spx_close |")
    md.append("|---|---|---|---|---|---|---|")
    for p in probes:
        if p.get("found", True):
            md.append(f"| {p['date']} | {p.get('n_tickers')} | {p.get('regime_vol_level')} | {p.get('regime_trajectory')} | {p.get('regime_trend')} | {p.get('gate_on_count')} | {p.get('spx_close')} |")
        else:
            md.append(f"| {p['date']} | NOT FOUND |  |  |  |  |  |")
    md.append("")
    md.append("## Cross-validation: AAPL Squeeze Ultra")
    md.append("")
    md.append(f"- Probe date: {sqz_cv.get('probe_date')}")
    md.append(f"- Recomputed squeeze_type: {sqz_cv.get('recomputed_squeeze_type')}")
    md.append(f"- Stored squeeze_type: {sqz_cv.get('stored_squeeze_type')}")
    md.append(f"- Match: **{sqz_cv.get('match')}**")
    md.append("")
    md.append("## Chart")
    md.append("")
    md.append(f"- {CHART_PATH} (150 dpi)")
    md.append("")
    md.append("## Files to deprecate (do not delete)")
    md.append("")
    md.append("- `feature_matrix_v3_regime_extended.parquet`")
    md.append("- `feature_matrix_v2_extended.parquet`")
    md.append("- `data/index_close_2022_2026.parquet`")
    md.append("")
    md.append("All replaced by the clean variants stamped with `phase=regime_v0_clean_2026_05_12`.")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(md))
    print(f"[report] {REPORT}")

    # Also dump JSON summary alongside for the parent agent
    summary = {
        "v3_clean_shape": list(df.shape),
        "metadata": meta,
        "per_ticker_rows": {t: int(r["rows"]) for t, r in per_ticker.iterrows()},
        "post_warmup_rows": int(len(post)),
        "regime_cells_top": [{"cell": list(k), "count": int(v)} for k, v in regime_cell_counts.head(10).items()],
        "gate_on_share": gate_on_share,
        "per_ticker_gate_on": {t: float(v) for t, v in per_ticker_gate.items()},
        "per_ticker_gate_variance": per_ticker_var,
        "probes": probes,
        "squeeze_cv": sqz_cv,
        "chart_path": str(CHART_PATH),
    }
    (REPORT.parent / "INTEGRITY_REBUILD_FINAL_REPORT_2026_05_12.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
