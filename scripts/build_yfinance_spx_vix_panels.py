"""Build yfinance-sourced SPX/VIX underlying panels that match the format
of sleeve_A_30pit_v2/panel_volume_joined/{SPX,VIX}.parquet so the existing
adapter_v2 pipeline can build full indicator columns from yfinance OHLC.

Why: adapter_v2 reads the underlying panel and derives all 371 columns. By
swapping in a yfinance-sourced underlying with proper OHLC (rather than the
Massive-derived close-only series with degenerate open=high=low=close), we
get a single-source SPX/VIX feature row family.

Source: /home/user/workspace/optionsr_research/data/index_close_2022_2026_yfinance_v2.parquet
Output:
  /home/user/workspace/optionsr_research/data/yfinance_panels_v2/SPX.parquet
  /home/user/workspace/optionsr_research/data/yfinance_panels_v2/VIX.parquet

Schema match (verified against existing panels):
  ticker (str), date (datetime64[ns]), open (float64), high (float64),
  low (float64), close (float64), volume (float64), transactions (int64),
  volume_real_flag (bool)

Notes on volume/transactions:
- yfinance ^GSPC volume is the SPY-proxy index aggregate; for the indicator
  pipeline this is used only by a handful of v3 carry-overs. We set
  volume = adj_close-based realised volume proxy from yfinance Volume column.
- yfinance ^VIX volume is always 0. We keep 0; adapter handles zero-volume.
- transactions set to 1 (panel convention for index symbols).
- volume_real_flag set to True since yfinance is the canonical source here.

Historical extension: the existing panels go back to 2007. We keep that
window by overlaying yfinance values for 2022-01-03 -> 2026-05-08 onto the
existing panel for older rows (pre-2022). Since adapter_v2 runs with
--since 2023-01-01, only the 2023-2026 window matters in practice, but we
preserve the full history for any longer-window calcs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

YF_PATH = Path("/home/user/workspace/optionsr_research/data/index_close_2022_2026_yfinance_v2.parquet")
EXISTING_PANEL_DIR = Path("/home/user/workspace/sleeve_A_30pit_v2/panel_volume_joined")
OUT_DIR = Path("/home/user/workspace/optionsr_research/data/yfinance_panels_v2")


def build_one(ticker: str) -> dict:
    yf = pd.read_parquet(YF_PATH)
    yf = yf[yf["ticker"] == ticker].copy()
    yf["date"] = pd.to_datetime(yf["date"])
    yf = yf.sort_values("date").reset_index(drop=True)

    existing = pd.read_parquet(EXISTING_PANEL_DIR / f"{ticker}.parquet")
    existing["date"] = pd.to_datetime(existing["date"])

    # Build target dataframe with the existing schema.
    yf_panel = pd.DataFrame({
        "ticker": ticker,
        "date": yf["date"],
        "open": yf["open"].astype("float64"),
        "high": yf["high"].astype("float64"),
        "low": yf["low"].astype("float64"),
        "close": yf["close"].astype("float64"),
        "volume": yf["volume"].astype("float64"),
        "transactions": 1,
        "volume_real_flag": True,
    })
    yf_panel["transactions"] = yf_panel["transactions"].astype("int64")

    # Keep pre-2022 history from the existing panel (for any long-window
    # indicators that look back > the yfinance start). Drop existing rows
    # in the yfinance window — yfinance is the canonical source there.
    cutoff = pd.Timestamp("2022-01-03")
    older = existing[existing["date"] < cutoff].copy()
    # Coerce dtypes to match yf_panel
    older["ticker"] = ticker
    older["transactions"] = older["transactions"].astype("int64")
    older["volume_real_flag"] = older["volume_real_flag"].astype(bool)
    combined = pd.concat([older, yf_panel], axis=0, ignore_index=True)
    combined = combined.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{ticker}.parquet"
    combined.to_parquet(out_path, compression="snappy", index=False)

    return {
        "ticker": ticker,
        "out": str(out_path),
        "rows_total": int(len(combined)),
        "rows_yf_window": int(len(yf_panel)),
        "date_min": str(combined["date"].min()),
        "date_max": str(combined["date"].max()),
        "yf_2023_01_09_close": float(yf_panel.loc[yf_panel["date"]==pd.Timestamp("2023-01-09"), "close"].iloc[0]),
        "yf_2024_01_02_close": float(yf_panel.loc[yf_panel["date"]==pd.Timestamp("2024-01-02"), "close"].iloc[0]),
    }


def main() -> int:
    for t in ("SPX", "VIX"):
        info = build_one(t)
        print(info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
