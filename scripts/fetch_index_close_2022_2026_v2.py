"""Pull SPX (^GSPC) and VIX (^VIX) daily OHLC from yfinance 2022-01-03 -> 2026-05-08.

Single contiguous window, single source. No fallback (per integrity rebuild brief).
Writes:
- /home/user/workspace/optionsr_research/data/index_close_2022_2026_yfinance_v2.parquet
- /home/user/workspace/optionsr_research/data/index_close_2022_2026_yfinance_v2.meta.json
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

OUT_PATH = Path("/home/user/workspace/optionsr_research/data/index_close_2022_2026_yfinance_v2.parquet")
META_PATH = Path("/home/user/workspace/optionsr_research/data/index_close_2022_2026_yfinance_v2.meta.json")
START = "2022-01-03"
END = "2026-05-09"  # yfinance end is exclusive

SYMBOLS = {"^GSPC": "SPX", "^VIX": "VIX"}


def _pull_yfinance(symbol: str) -> pd.DataFrame:
    import yfinance as yf
    last_err = None
    for attempt in range(3):
        try:
            df = yf.download(
                symbol,
                start=START,
                end=END,
                interval="1d",
                auto_adjust=False,
                progress=False,
                threads=False,
            )
            if df is not None and len(df) > 0:
                return df
        except Exception as e:
            last_err = e
            print(f"[yf attempt {attempt+1}] {symbol}: {e}")
            time.sleep(2 ** attempt)
    raise RuntimeError(f"yfinance failed for {symbol}: {last_err}")


def fetch_one(yf_sym: str, name: str) -> pd.DataFrame:
    df = _pull_yfinance(yf_sym)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    df = df.reset_index().rename(columns={
        "Date": "date", "Open": "open", "High": "high",
        "Low": "low", "Close": "close", "Volume": "volume",
        "Adj Close": "adj_close",
    })
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    keep = ["date", "open", "high", "low", "close", "volume", "adj_close"]
    df = df[[c for c in keep if c in df.columns]].copy()
    if "adj_close" not in df.columns:
        df["adj_close"] = df["close"]
    df["ticker"] = name
    df["source"] = "yfinance"
    return df


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    fetch_ts = datetime.now(timezone.utc).isoformat()
    frames = []
    per_sym = {}
    for yf_sym, name in SYMBOLS.items():
        print(f"[fetch] {yf_sym} as {name}")
        df = fetch_one(yf_sym, name)
        df = df[(df["date"] >= pd.Timestamp(START)) & (df["date"] <= pd.Timestamp("2026-05-08"))]
        df = df.sort_values("date").reset_index(drop=True)
        per_sym[name] = {
            "rows": int(len(df)),
            "date_min": str(df["date"].min()),
            "date_max": str(df["date"].max()),
        }
        print(f"  rows={len(df)} {df['date'].min()} -> {df['date'].max()}")
        frames.append(df)

    panel = pd.concat(frames, axis=0, ignore_index=True)
    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)

    # Integrity: SPX and VIX must share identical date sets
    spx_dates = set(panel.loc[panel["ticker"] == "SPX", "date"])
    vix_dates = set(panel.loc[panel["ticker"] == "VIX", "date"])
    only_spx = sorted(spx_dates - vix_dates)
    only_vix = sorted(vix_dates - spx_dates)
    if only_spx or only_vix:
        print(f"[warn] date set mismatch: only_spx={only_spx[:5]} only_vix={only_vix[:5]}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(OUT_PATH, compression="snappy", index=False)
    print(f"[write] {OUT_PATH} rows={len(panel)}")

    checksum = md5_file(OUT_PATH)
    meta = {
        "source": "yfinance",
        "symbols": SYMBOLS,
        "start": START,
        "end_exclusive": END,
        "fetch_ts_utc": fetch_ts,
        "per_symbol": per_sym,
        "total_rows": int(len(panel)),
        "md5": checksum,
        "size_bytes": OUT_PATH.stat().st_size,
        "out_path": str(OUT_PATH),
        "phase": "integrity_rebuild_2026_05_12",
        "schema": list(panel.columns),
        "date_set_aligned": (not only_spx) and (not only_vix),
        "only_spx_dates": [str(d) for d in only_spx],
        "only_vix_dates": [str(d) for d in only_vix],
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    print(f"[meta] {META_PATH}")
    print(json.dumps(meta, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
