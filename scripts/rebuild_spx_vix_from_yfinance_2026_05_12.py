"""Rebuild SPX and VIX feature rows using yfinance-sourced underlying panels.

Why this exists: the existing SPX/VIX rows in feature_matrix_v3_regime_extended.parquet
were built from Massive-derived close-only series (open=high=low=close, degenerate
OHLC). The integrity rebuild requires single-sourced yfinance OHLC for SPX/VIX.

We run adapter_v2._build_one_symbol() with panel_path pointing to the yfinance
panels at data/yfinance_panels_v2/{SPX,VIX}.parquet, since=2023-01-01, options
on (so ORATS-derived option columns are populated for SPX where applicable).
SPX has ORATS strikes; VIX is index-only so options pipeline returns NaN
columns same as before.

Output:
  /home/user/workspace/orats_adapter/_phase_2_5_per_symbol_2023_yf/SPX.parquet
  /home/user/workspace/orats_adapter/_phase_2_5_per_symbol_2023_yf/VIX.parquet
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, "/home/user/workspace/orats_adapter")
import adapter_v2  # noqa: E402

PANEL_DIR = Path("/home/user/workspace/optionsr_research/data/yfinance_panels_v2")
OUT_DIR = Path("/home/user/workspace/orats_adapter/_phase_2_5_per_symbol_2023_yf")
CACHE_DIR = Path("/home/user/workspace/orats_adapter/_local_cache")
SINCE = "2023-01-01"

os.environ.setdefault("AWS_PROFILE", "optionsr")
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("rebuild_spx_vix_yf")


def clear_cache() -> None:
    if not CACHE_DIR.exists():
        return
    subprocess.run(["find", str(CACHE_DIR), "-mindepth", "1", "-delete"], check=False)


def build_one(symbol: str) -> dict:
    args = adapter_v2.BuildArgs(
        symbol=symbol,
        panel_path=PANEL_DIR / f"{symbol}.parquet",
        since=SINCE,
        enable_options=True,
        enable_massive_join=True,
    )
    t0 = time.time()
    res = adapter_v2._build_one_symbol(args)
    wall = time.time() - t0
    if res.error is not None or res.df is None:
        return {"symbol": symbol, "ok": False, "error": str(res.error), "wall_s": wall}
    out = OUT_DIR / f"{symbol}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    res.df.to_parquet(out, compression="snappy", index=False)
    return {
        "symbol": symbol,
        "ok": True,
        "rows": int(res.rows),
        "cols": int(res.cols),
        "wall_s": wall,
        "path": str(out),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    results = []
    for sym in ("SPX", "VIX"):
        log.info("[rebuild_yf] start %s", sym)
        res = build_one(sym)
        results.append(res)
        log.info("[rebuild_yf] done %s: ok=%s rows=%s cols=%s wall=%.1fs err=%s",
                 sym, res.get("ok"), res.get("rows"), res.get("cols"),
                 res["wall_s"], res.get("error"))
        clear_cache()
    elapsed = (datetime.now(timezone.utc) - started).total_seconds()
    log.info("RUN COMPLETE wall=%.1fs results=%s", elapsed, results)
    if any(not r.get("ok") for r in results):
        return 2
    if any(r.get("rows", 0) < 800 for r in results):
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
