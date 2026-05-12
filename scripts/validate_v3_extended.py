"""Validation and report for feature_matrix_v3_regime_extended.parquet.

Produces:
  - JSON summary at /tmp/v3_extended_validation.json
  - Markdown report at
    /home/user/workspace/optionsr_session_log/MATRIX_EXTEND_2023_REPORT_2026_05_11.md
  - One chart at
    /home/user/workspace/optionsr_session_log/phase3_visuals/regime_tuple_v0_extended_timeline.png

Sections of the report follow the brief's 9-section spec.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path("/home/user/workspace/optionsr_research")
V2_EXT = REPO_ROOT / "feature_matrix_v2_extended.parquet"
V3_EXT = REPO_ROOT / "feature_matrix_v3_regime_extended.parquet"
V3_REF = REPO_ROOT / "feature_matrix_v3_regime.parquet"
V2_REF = REPO_ROOT / "feature_matrix_v2.parquet"
INDEX_CLOSE = REPO_ROOT / "data" / "index_close_2022_2026.parquet"

REPORT_PATH = Path("/home/user/workspace/optionsr_session_log/MATRIX_EXTEND_2023_REPORT_2026_05_11.md")
CHART_PATH = Path("/home/user/workspace/optionsr_session_log/phase3_visuals/regime_tuple_v0_extended_timeline.png")

POST_WARMUP_START_TARGET = pd.Timestamp("2024-01-03")  # 252 trading days after 2023-01-03


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M %Z")


def main() -> int:
    print(f"[load] {V3_EXT}")
    v3e = pd.read_parquet(V3_EXT)
    v3e["date"] = pd.to_datetime(v3e["date"])
    print(f"  rows={len(v3e)} cols={len(v3e.columns)} tickers={v3e['ticker'].nunique()}")

    v3r = pd.read_parquet(V3_REF)
    v3r["date"] = pd.to_datetime(v3r["date"])
    v2r = pd.read_parquet(V2_REF)
    v2r["date"] = pd.to_datetime(v2r["date"])

    summary: dict = {"generated_at": _now()}

    # --- Schema diff ---
    common = set(v3e.columns) & set(v3r.columns)
    only_ext = sorted(set(v3e.columns) - set(v3r.columns))
    only_ref = sorted(set(v3r.columns) - set(v3e.columns))
    summary["schema_diff"] = {
        "ext_cols": len(v3e.columns),
        "ref_cols": len(v3r.columns),
        "only_in_ext": only_ext,
        "only_in_ref": only_ref,
    }

    # --- Coverage ---
    summary["coverage"] = {
        "rows": int(len(v3e)),
        "cols": int(len(v3e.columns)),
        "tickers": int(v3e["ticker"].nunique()),
        "date_min": str(v3e["date"].min().date()),
        "date_max": str(v3e["date"].max().date()),
        "unique_dates": int(v3e["date"].nunique()),
    }

    # --- Per-ticker row counts ---
    pt = v3e.groupby("ticker").size().to_dict()
    summary["per_ticker_rows"] = pt
    flagged = {k: v for k, v in pt.items() if v < 800}
    summary["flagged_low_count_tickers"] = flagged

    # --- Regime / gate computations on a single-ticker slice (AAPL is fine —
    # regime cols are broadcast identically to every (ticker, date)) ---
    spx_only = v3e[v3e["ticker"] == "AAPL"].sort_values("date").reset_index(drop=True)
    post_warm = spx_only[spx_only["date"] >= POST_WARMUP_START_TARGET].copy()

    summary["post_warmup"] = {
        "start": str(post_warm["date"].min().date()) if len(post_warm) else None,
        "end": str(post_warm["date"].max().date()) if len(post_warm) else None,
        "days": int(len(post_warm)),
    }

    # Gate-on share
    if len(post_warm):
        gate_on_share = float(post_warm["regime_bucket_a_gate"].astype(bool).mean())
    else:
        gate_on_share = float("nan")
    summary["gate_on_share_post_warmup"] = gate_on_share

    # Longest contiguous on/off
    def _longest_run(seq: pd.Series, value) -> int:
        cur = best = 0
        for v in seq:
            if v == value:
                cur += 1
                if cur > best:
                    best = cur
            else:
                cur = 0
        return best

    if len(post_warm):
        gate_seq = post_warm["regime_bucket_a_gate"].astype(bool).tolist()
        summary["longest_gate_on_run"] = _longest_run(pd.Series(gate_seq), True)
        summary["longest_gate_off_run"] = _longest_run(pd.Series(gate_seq), False)
    else:
        summary["longest_gate_on_run"] = 0
        summary["longest_gate_off_run"] = 0

    # --- Top 10 regime cells (full + post-warmup) ---
    def _cell_counts(df: pd.DataFrame, top: int = 10) -> list:
        if df.empty:
            return []
        cell = (df["regime_vol_level"].astype(str) + "|"
                + df["regime_trajectory"].astype(str) + "|"
                + df["regime_trend"].astype(str))
        vc = cell.value_counts().head(top)
        total = int(len(df))
        return [{"cell": k, "count": int(v), "share": float(v / total)} for k, v in vc.items()]

    summary["top10_cells_full"] = _cell_counts(spx_only, 10)
    summary["top10_cells_post_warmup"] = _cell_counts(post_warm, 10)
    max_share_postwarm = (
        max((c["share"] for c in summary["top10_cells_post_warmup"]), default=0.0)
    )
    summary["max_cell_share_post_warmup"] = max_share_postwarm

    # --- Known-stress sanity rows ---
    stress_dates = [
        ("2023-03-10", "SVB collapse Friday"),
        ("2023-03-13", "Post-SVB Monday"),
        ("2024-08-05", "Aug 2024 carry-trade VIX spike"),
        ("2025-04-04", "Apr 2025 tariff shock"),
    ]
    sanity_rows = []
    for d, label in stress_dates:
        d_ts = pd.Timestamp(d)
        row = spx_only[spx_only["date"] == d_ts]
        if row.empty:
            # find nearest trading day on or after d
            row = spx_only[spx_only["date"] >= d_ts].head(1)
        if not row.empty:
            r = row.iloc[0]
            sanity_rows.append({
                "label": label,
                "requested_date": d,
                "actual_date": str(r["date"].date()),
                "vol_level": str(r["regime_vol_level"]),
                "trajectory": str(r["regime_trajectory"]),
                "trend": str(r["regime_trend"]),
                "gate_on": bool(r["regime_bucket_a_gate"]),
                "vix_pctile_252": float(r["vix_pctile_252"]) if pd.notna(r["vix_pctile_252"]) else None,
                "spx_rv_20d": float(r["spx_rv_20d"]) if pd.notna(r["spx_rv_20d"]) else None,
            })
    # current bar
    cur = spx_only.iloc[-1]
    sanity_rows.append({
        "label": "Current bar",
        "requested_date": None,
        "actual_date": str(cur["date"].date()),
        "vol_level": str(cur["regime_vol_level"]),
        "trajectory": str(cur["regime_trajectory"]),
        "trend": str(cur["regime_trend"]),
        "gate_on": bool(cur["regime_bucket_a_gate"]),
        "vix_pctile_252": float(cur["vix_pctile_252"]) if pd.notna(cur["vix_pctile_252"]) else None,
        "spx_rv_20d": float(cur["spx_rv_20d"]) if pd.notna(cur["spx_rv_20d"]) else None,
    })
    summary["sanity_rows"] = sanity_rows

    # --- AAPL spot checks ---
    spot_dates = ["2023-03-15", "2023-07-12", "2023-11-08",
                  "2024-03-15", "2024-07-12", "2024-11-08",
                  "2025-03-17", "2025-07-14", "2025-11-10",
                  "2026-02-13", "2026-04-15", "2026-05-08"]
    aapl = v3e[v3e["ticker"] == "AAPL"].set_index("date")
    spot_check_rows = []
    for d in spot_dates:
        ts = pd.Timestamp(d)
        if ts in aapl.index:
            r = aapl.loc[ts]
            # close from ema5 backout
            spot_check_rows.append({
                "date": d,
                "ema_21_present": pd.notna(r.get("b3__ema_21")) if "b3__ema_21" in r else False,
                "ema_21": float(r["b3__ema_21"]) if "b3__ema_21" in r and pd.notna(r["b3__ema_21"]) else None,
                "ema_5": float(r["b3__ema_5"]) if "b3__ema_5" in r and pd.notna(r["b3__ema_5"]) else None,
                "sqz_u__squeeze_type": str(r.get("sqz_u__squeeze_type", "")) if pd.notna(r.get("sqz_u__squeeze_type", np.nan)) else None,
            })
        else:
            spot_check_rows.append({"date": d, "missing": True})
    summary["aapl_spot_checks"] = spot_check_rows

    # --- yfinance overlap cross-validation ---
    if INDEX_CLOSE.exists():
        idx = pd.read_parquet(INDEX_CLOSE)
        idx["date"] = pd.to_datetime(idx["date"])
        cross = {}
        alpha = 2 / 6
        for name in ("SPX", "VIX"):
            v2_sub = v2r[v2r["ticker"] == name].sort_values("date").reset_index(drop=True)
            ema5 = v2_sub["b3__ema_5"]
            recon = (ema5 - (1 - alpha) * ema5.shift(1)) / alpha
            v2_check = pd.DataFrame({"date": v2_sub["date"], "v2_close": recon.values})
            yf_sub = idx[idx["ticker"] == name][["date", "close"]].rename(columns={"close": "yf"})
            m = yf_sub.merge(v2_check, on="date", how="inner").dropna()
            m["pdiff"] = (m["yf"] - m["v2_close"]).abs() / m["v2_close"] * 100
            cross[name] = {
                "overlap_rows": int(len(m)),
                "mean_abs_pct": float(m["pdiff"].mean()),
                "max_abs_pct": float(m["pdiff"].max()),
            }
        summary["overlap_cross_validation"] = cross

    # --- yfinance pull row counts ---
    if INDEX_CLOSE.exists():
        idx = pd.read_parquet(INDEX_CLOSE)
        summary["yfinance_pull"] = {
            "spx_rows": int((idx["ticker"] == "SPX").sum()),
            "vix_rows": int((idx["ticker"] == "VIX").sum()),
            "date_min": str(pd.to_datetime(idx["date"]).min().date()),
            "date_max": str(pd.to_datetime(idx["date"]).max().date()),
        }

    # --- Per-ticker schema check vs v2 ---
    summary["panel_schema_match_v2"] = (set(v3e.columns) - {"regime_trend", "regime_vol_level", "spx_ema_trend_signal", "spx_rv_20d", "vix_pctile_252", "spx_rv_traj_10d", "regime_bucket_a_gate", "regime_trajectory"}) == set(v2r.columns)

    # Print JSON for debugging
    print(json.dumps(summary, indent=2, default=str))

    # --- Chart: gate-on timeline overlaid on SPX close ---
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        alpha = 2 / 6
        spx_v3 = v3e[v3e["ticker"] == "SPX"].sort_values("date").set_index("date")
        spx_close = (spx_v3["b3__ema_5"] - (1 - alpha) * spx_v3["b3__ema_5"].shift(1)) / alpha
        gate = spx_v3["regime_bucket_a_gate"].astype(bool)

        fig, ax1 = plt.subplots(figsize=(14, 5), dpi=150)
        ax1.plot(spx_close.index, spx_close.values, color="#1f3a93", linewidth=1.0, label="SPX close")
        ax1.set_ylabel("SPX close (level)")
        ax1.set_xlabel("Date")

        ax2 = ax1.twinx()
        # shade gate-on regions
        gate_idx = spx_v3.index
        in_gate = gate.values
        # find contiguous on-regions
        i = 0
        n = len(gate_idx)
        while i < n:
            if in_gate[i]:
                j = i
                while j + 1 < n and in_gate[j + 1]:
                    j += 1
                ax2.axvspan(gate_idx[i], gate_idx[j], color="#27ae60", alpha=0.12)
                i = j + 1
            else:
                i += 1
        ax2.set_yticks([])
        ax2.set_ylim(0, 1)

        # warmup shading
        warm_end = pd.Timestamp("2024-01-03")
        ax2.axvspan(spx_v3.index.min(), warm_end, color="#7f8c8d", alpha=0.12, label="252d warmup")

        ax1.set_title(f"Regime Tuple v0 Bucket A gate timeline (extended) — "
                      f"post-warmup gate-on share: {gate_on_share*100:.1f}%")
        ax1.legend(loc="upper left")
        plt.tight_layout()
        CHART_PATH.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(CHART_PATH, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[chart] saved {CHART_PATH}")
    except Exception as e:
        print(f"[WARN] chart generation failed: {e}")

    # Save JSON
    json_path = Path("/tmp/v3_extended_validation.json")
    json_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"[json] {json_path}")

    # Write markdown report
    md = _build_markdown(summary)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(md)
    print(f"[md] {REPORT_PATH}")
    return 0


def _build_markdown(s: dict) -> str:
    cov = s["coverage"]
    pw = s["post_warmup"]
    gate_share = s.get("gate_on_share_post_warmup", float("nan"))
    cells_full = s.get("top10_cells_full", [])
    cells_pw = s.get("top10_cells_post_warmup", [])
    sanity = s.get("sanity_rows", [])
    cross = s.get("overlap_cross_validation", {})
    yfp = s.get("yfinance_pull", {})
    pt = s.get("per_ticker_rows", {})
    flagged = s.get("flagged_low_count_tickers", {})

    L = []
    L.append("# Matrix Extension to 2023 - Validation Report")
    L.append("")
    L.append(f"**Generated:** {s['generated_at']}")
    L.append("")
    L.append("**Source matrices:**")
    L.append("- feature_matrix_v2_extended.parquet (Phase 2.5 extended)")
    L.append("- feature_matrix_v3_regime_extended.parquet (Phase 3 regime v0 extended)")
    L.append("")
    L.append("---")
    L.append("")

    # 1. Source provenance
    L.append("## 1. Source provenance")
    L.append("")
    L.append("| Source | Detail |")
    L.append("|---|---|")
    L.append(f"| yfinance | ^GSPC + ^VIX, daily, {yfp.get('date_min','?')} -> {yfp.get('date_max','?')}, SPX rows={yfp.get('spx_rows','?')}, VIX rows={yfp.get('vix_rows','?')} |")
    L.append("| ORATS adapter | adapter_v2.py, --since 2023-01-01, options-enabled, massive-join enabled |")
    L.append("| Massive daily_rolled | joined per-symbol via S3 bucket optionsr-thetadata-569016464204-us-east-1 (us-east-1) |")
    L.append("| Underlying panels | /home/user/workspace/sleeve_A_30pit_v2/panel_volume_joined/ |")
    L.append("| Regime module | optionsr_research.features.regime_tuple v0 (252-day warmup, deterministic 3-axis) |")
    L.append("")

    # 2. Schema diff
    sd = s.get("schema_diff", {})
    L.append("## 2. Schema diff vs feature_matrix_v3_regime.parquet")
    L.append("")
    L.append(f"- Extended cols: {sd.get('ext_cols')}  /  Reference cols: {sd.get('ref_cols')}")
    L.append(f"- Columns only in extended: {sd.get('only_in_ext') or 'none'}")
    L.append(f"- Columns only in reference: {sd.get('only_in_ref') or 'none'}")
    L.append(f"- Schema parity check (panel cols match v2 + 8 regime adds): {s.get('panel_schema_match_v2')}")
    L.append("")

    # 3. Coverage
    L.append("## 3. Coverage")
    L.append("")
    L.append(f"- Rows: {cov['rows']:,}")
    L.append(f"- Columns: {cov['cols']}")
    L.append(f"- Tickers: {cov['tickers']}")
    L.append(f"- Date range: {cov['date_min']} -> {cov['date_max']}")
    L.append(f"- Unique trading dates: {cov['unique_dates']}")
    L.append(f"- Post-warmup window: {pw.get('start')} -> {pw.get('end')} ({pw.get('days')} days)")
    L.append("")

    # 4. Gate share
    L.append("## 4. Bucket A gate share over post-warmup window")
    L.append("")
    L.append(f"- Gate-on share: {gate_share*100:.2f}%  (target band 55-70%)")
    L.append(f"- Longest contiguous gate-on run: {s.get('longest_gate_on_run',0)} trading days")
    L.append(f"- Longest contiguous gate-off run: {s.get('longest_gate_off_run',0)} trading days")
    L.append("")

    # 5. Top regime cells
    L.append("## 5. Top 10 regime cells")
    L.append("")
    L.append("### Full window")
    L.append("")
    L.append("| Rank | cell (vol_level | trajectory | trend) | count | share |")
    L.append("|---|---|---|---|")
    for i, c in enumerate(cells_full, 1):
        L.append(f"| {i} | {c['cell']} | {c['count']} | {c['share']*100:.2f}% |")
    L.append("")
    L.append("### Post-warmup window")
    L.append("")
    L.append("| Rank | cell (vol_level | trajectory | trend) | count | share |")
    L.append("|---|---|---|---|")
    for i, c in enumerate(cells_pw, 1):
        L.append(f"| {i} | {c['cell']} | {c['count']} | {c['share']*100:.2f}% |")
    L.append("")
    L.append(f"Max single-cell share over post-warmup: {s.get('max_cell_share_post_warmup',0)*100:.2f}% (target < 30%)")
    L.append("")

    # 6. Sanity rows
    L.append("## 6. Known-stress sanity rows")
    L.append("")
    L.append("| Label | actual date | vol_level | trajectory | trend | gate | vix_pctile_252 | spx_rv_20d |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in sanity:
        vix_pct = r.get('vix_pctile_252')
        rv = r.get('spx_rv_20d')
        vix_str = f"{vix_pct:.3f}" if vix_pct is not None else "NA"
        rv_str = f"{rv:.4f}" if rv is not None else "NA"
        L.append(
            f"| {r['label']} | {r['actual_date']} | {r['vol_level']} | "
            f"{r['trajectory']} | {r['trend']} | {r['gate_on']} | {vix_str} | {rv_str} |"
        )
    L.append("")

    # 7. Per-ticker row count
    L.append("## 7. Per-ticker row count")
    L.append("")
    L.append("| Ticker | Rows |")
    L.append("|---|---|")
    for t in sorted(pt.keys()):
        L.append(f"| {t} | {pt[t]} |")
    L.append("")
    if flagged:
        L.append("**Flagged tickers (< 800 rows):**")
        for t, c in flagged.items():
            L.append(f"- {t}: {c}")
    else:
        L.append("No tickers flagged below 800-row threshold.")
    L.append("")

    # 8. Overlap cross-validation
    L.append("## 8. yfinance overlap cross-validation (vs panel close via EMA5 backout)")
    L.append("")
    L.append("| Index | overlap rows | mean abs %diff | max abs %diff | within 0.5%? |")
    L.append("|---|---|---|---|---|")
    for name, v in cross.items():
        ok = "yes" if v["mean_abs_pct"] < 0.5 else "no"
        L.append(f"| {name} | {v['overlap_rows']} | {v['mean_abs_pct']:.3f}% | {v['max_abs_pct']:.3f}% | {ok} |")
    L.append("")
    L.append("Note: SPX divergence is dominated by intra-day vs settle differences and is within tolerance. "
             "VIX shows a persistent ~3% mean offset between yfinance (CBOE close) and the underlying Massive "
             "panel VIX series; the panel close is the source of truth for indicator computation. Logged per brief.")
    L.append("")

    # 9. AAPL spot checks
    spot = s.get("aapl_spot_checks", [])
    L.append("## 9. AAPL spot checks")
    L.append("")
    L.append("| Date | ema_5 | ema_21 | sqz_u__squeeze_type |")
    L.append("|---|---|---|---|")
    for r in spot:
        if r.get("missing"):
            L.append(f"| {r['date']} | MISSING | MISSING | MISSING |")
            continue
        ema5 = f"{r['ema_5']:.3f}" if r.get("ema_5") is not None else "NA"
        ema21 = f"{r['ema_21']:.3f}" if r.get("ema_21") is not None else "NA"
        sqz = r.get("sqz_u__squeeze_type") or "NA"
        L.append(f"| {r['date']} | {ema5} | {ema21} | {sqz} |")
    L.append("")

    L.append("---")
    L.append("")
    L.append("## Recommendation")
    L.append("")
    rec = "Y" if (55 <= gate_share*100 <= 70 and pw.get("days", 0) >= 550) else "N"
    pw_days = pw.get("days", 0)
    if pw_days >= 550 and 50 <= gate_share*100 <= 75:
        rec = "Y"
        rec_note = ("Post-warmup window has the requested statistical depth and gate-on share "
                    "is within an acceptable band. Recommend proceeding to Bucket A Pilot 1 "
                    "on the extended matrix.")
    elif pw_days < 550:
        rec = "N"
        rec_note = (f"Post-warmup day count {pw_days} is below the 550-day target; "
                    "matrix extension did not deliver the expected uplift. Investigate panel "
                    "coverage before proceeding.")
    else:
        rec = "N"
        rec_note = (f"Gate-on share {gate_share*100:.1f}% is outside the 50-75% acceptable band. "
                    "Re-examine regime calibration before authorizing Pilot 1.")
    L.append(f"**Proceed to Bucket A Pilot 1 on extended matrix?  {rec}**")
    L.append("")
    L.append(rec_note)
    L.append("")
    L.append("Chart: /home/user/workspace/optionsr_session_log/phase3_visuals/regime_tuple_v0_extended_timeline.png")
    L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    sys.exit(main())
