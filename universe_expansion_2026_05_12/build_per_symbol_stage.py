"""Concatenate per-day ORATS parquets for the 49 new tickers into single
per-symbol files under _phase_2_5_per_symbol_expansion_2026_05_12/.

Output schema matches the per-day canonical schema
(trade_date, root, expiration, strike, callPut, delta, gamma, theta, vega,
IV, OI, vol, bid, ask, mid, underlying_price, dte).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path("/home/user/workspace/orats_data")
OUT = Path("/home/user/workspace/orats_adapter/_phase_2_5_per_symbol_expansion_2026_05_12")
OUT.mkdir(parents=True, exist_ok=True)

TICKERS = [
    "AMGN","BKNG","BLK","BMY","CMCSA","COIN","CRWD","DDOG","DE","DHR",
    "DIS","EMR","EOG","F","FCX","FTNT","GD","GILD","GM","HON",
    "HPE","ISRG","LMT","MCD","MDT","MMM","MPC","NEM","NKE","NOC",
    "NOW","NXPI","OXY","PANW","PEP","PFE","PLTR","PYPL","RTX","SBUX",
    "SCHW","SLB","T","TMO","TMUS","UBER","UNP","USB","ZTS",
]

def concat_one(tk: str) -> dict:
    d = ROOT / tk
    files = sorted(d.glob(f"{tk}_*.parquet"))
    if not files:
        return dict(ticker=tk, files=0, rows=0, ok=False, error="no files")
    dfs = []
    for fp in files:
        try:
            dfs.append(pd.read_parquet(fp))
        except Exception as e:
            return dict(ticker=tk, files=len(files), rows=0, ok=False, error=f"read:{fp.name}:{e}")
    out_df = pd.concat(dfs, ignore_index=True)
    out_path = OUT / f"{tk}.parquet"
    out_df.to_parquet(out_path, compression="snappy", index=False)
    return dict(
        ticker=tk, files=len(files), rows=len(out_df), ok=True,
        out=str(out_path),
        dte_min=int(out_df["dte"].min()),
        dte_max=int(out_df["dte"].max()),
        trade_date_min=str(out_df["trade_date"].min().date()),
        trade_date_max=str(out_df["trade_date"].max().date()),
    )

def main():
    results = []
    for tk in TICKERS:
        r = concat_one(tk)
        results.append(r)
        print(f"{r['ticker']:6s} ok={r['ok']} files={r.get('files',0)} rows={r.get('rows',0)}", flush=True)
    df = pd.DataFrame(results)
    df.to_csv(OUT.parent / "_phase_2_5_per_symbol_expansion_2026_05_12_summary.csv", index=False)
    n_ok = int(df["ok"].sum())
    print(f"\nDONE: {n_ok}/{len(df)} OK   wrote staging to {OUT}")

if __name__ == "__main__":
    main()
