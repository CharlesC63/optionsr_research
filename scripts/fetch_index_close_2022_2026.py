"""Pull SPX (^GSPC) and VIX (^VIX) daily OHLC from yfinance 2022-01-03 to 2026-05-08.

Cross-validate the 2024-2026 overlap against existing feature_matrix_v2 SPX/VIX
rows (the v2 close is the panel close — same upstream as the underlying panel).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

OUT_PATH = Path("/home/user/workspace/optionsr_research/data/index_close_2022_2026.parquet")
START = "2022-01-03"
END = "2026-05-09"  # yfinance end is exclusive

SYMBOLS = {"^GSPC": "SPX", "^VIX": "VIX"}


def _try_yfinance(symbol: str, start: str, end: str) -> pd.DataFrame:
    import yfinance as yf
    for attempt in range(3):
        try:
            df = yf.download(
                symbol,
                start=start,
                end=end,
                interval="1d",
                auto_adjust=False,
                progress=False,
                threads=False,
            )
            if df is not None and len(df) > 0:
                return df
        except Exception as e:
            print(f"[yf attempt {attempt+1}] {symbol}: {e}")
            time.sleep(2 ** attempt)
    return pd.DataFrame()


def _try_stooq(symbol: str, ticker_name: str) -> pd.DataFrame:
    """Fallback: Stooq has SPX and VIX history with no auth."""
    import urllib.request
    mapping = {"SPX": "^spx", "VIX": "^vix"}
    code = mapping.get(ticker_name)
    if code is None:
        return pd.DataFrame()
    url = f"https://stooq.com/q/d/l/?s={code}&i=d"
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
        from io import StringIO
        df = pd.read_csv(StringIO(raw))
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.rename(columns={"Date": "date"}).set_index("date")
        return df
    except Exception as e:
        print(f"[stooq] {ticker_name}: {e}")
        return pd.DataFrame()


def fetch_one(yf_sym: str, name: str) -> pd.DataFrame:
    df = _try_yfinance(yf_sym, START, END)
    source = "yfinance"
    if df.empty:
        print(f"[fallback] yfinance returned empty for {yf_sym}, trying Stooq")
        df = _try_stooq(yf_sym, name)
        source = "stooq"
    if df.empty:
        raise RuntimeError(f"all sources failed for {yf_sym}")
    # yfinance multiindex columns sometimes — flatten
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    df = df.reset_index().rename(columns={
        "Date": "date", "Open": "open", "High": "high",
        "Low": "low", "Close": "close", "Volume": "volume",
    })
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    keep = ["date", "open", "high", "low", "close", "volume"]
    df = df[[c for c in keep if c in df.columns]].copy()
    df["ticker"] = name
    df["source"] = source
    return df


def main() -> int:
    frames = []
    for yf_sym, name in SYMBOLS.items():
        print(f"[fetch] {yf_sym} as {name}")
        df = fetch_one(yf_sym, name)
        print(f"  rows={len(df)} {df['date'].min()} -> {df['date'].max()} source={df['source'].iloc[0]}")
        frames.append(df)
    panel = pd.concat(frames, axis=0, ignore_index=True)
    panel = panel[(panel["date"] >= pd.Timestamp(START)) & (panel["date"] <= pd.Timestamp("2026-05-08"))]
    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(OUT_PATH, compression="snappy", index=False)
    print(f"[write] {OUT_PATH} rows={len(panel)}")

    # Cross-validate vs existing v2 (uses b3__ema_5 backout)
    v2 = pd.read_parquet("/home/user/workspace/optionsr_research/feature_matrix_v2.parquet")
    alpha = 2.0 / (5 + 1)
    for name in ["SPX", "VIX"]:
        v2_sub = v2[v2["ticker"] == name].sort_values("date").reset_index(drop=True)
        ema5 = v2_sub["b3__ema_5"]
        recon_close = (ema5 - (1 - alpha) * ema5.shift(1)) / alpha
        v2_check = pd.DataFrame({"date": v2_sub["date"], "v2_close": recon_close.values})
        yf_sub = panel[panel["ticker"] == name][["date", "close"]].rename(columns={"close": "yf_close"})
        merged = yf_sub.merge(v2_check, on="date", how="inner").dropna()
        merged["pct_diff"] = (merged["yf_close"] - merged["v2_close"]) / merged["v2_close"] * 100
        mean_abs = merged["pct_diff"].abs().mean()
        max_abs = merged["pct_diff"].abs().max()
        print(f"[validate] {name}: overlap rows={len(merged)} mean|diff|={mean_abs:.3f}% max|diff|={max_abs:.3f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
