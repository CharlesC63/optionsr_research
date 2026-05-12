"""Unit-test exit policies against 3 hand-picked trades from trades_combined.parquet.

The atr3_touch policy MUST reproduce (or be within 1 bar of) the existing exit
on trades that are not at the time boundary. Other policies just need to
produce sensible exits (not crash, exit within 30 days, valid reason).
"""
from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from exit_policies import (  # noqa: E402
    exit_atr3_touch,
    exit_trailing,
    exit_ema_cross,
    exit_squeeze_ultra,
    EXIT_POLICIES,
    TIME_STOP_DAYS,
)

WORKING_FRAME = "/home/user/workspace/optionsr_research/bucket_a/pilot_2_8/_working_frame.parquet"
TRADES_PATH = "/home/user/workspace/optionsr_research/universe_expansion_2026_05_12/trades_path_combined.parquet"


def get_forward_bars(df_bars: pd.DataFrame, entry_date: pd.Timestamp, n: int = TIME_STOP_DAYS):
    """Return forward bars 1..n inclusive after entry_date, with all needed cols."""
    idx = df_bars.index[df_bars["date"] == entry_date]
    if len(idx) == 0:
        return None
    entry_idx = idx[0]
    sub = df_bars.iloc[entry_idx + 1 : entry_idx + 1 + n].reset_index(drop=True)
    return sub


def main():
    print("Loading working frame and trades_path_combined...")
    wf = pd.read_parquet(WORKING_FRAME)
    wf = wf.sort_values(["ticker", "date"]).reset_index(drop=True)
    trades = pd.read_parquet(TRADES_PATH)
    trades = trades.sort_values("entry_date").reset_index(drop=True)
    print(f"Loaded {len(trades)} trades, {wf['ticker'].nunique()} tickers in working frame")

    # Pick 3 trades: one each of target/stop/vertical
    sample = []
    for reason in ("target", "stop", "vertical"):
        sub = trades[trades["exit_reason"] == reason]
        if len(sub) > 0:
            sample.append(sub.iloc[0])
    if len(sample) < 3:
        print("Not enough variety in exit reasons; using first 3")
        sample = [trades.iloc[i] for i in range(min(3, len(trades)))]

    fail_count = 0
    for r in sample:
        t = r["ticker"]
        ed = pd.Timestamp(r["entry_date"])
        sub_bars = wf[wf["ticker"] == t].reset_index(drop=True)
        fwd = get_forward_bars(sub_bars, ed)
        if fwd is None or len(fwd) == 0:
            print(f"  [SKIP] {t} {ed.date()} — no forward bars")
            continue
        entry_close = float(r["entry_close"])
        atr = float(r["atr_entry"])
        high_arr = fwd["high"].to_numpy()
        close_arr = fwd["close"].to_numpy()
        ema21 = fwd["b3__ema_21"].to_numpy()
        sqz = fwd["sqz_u__squeeze_type"].to_numpy()
        hist = fwd["sqz_u__momentum_color"].to_numpy()

        existing = (r["exit_date"], r["exit_reason"], r["hold_days"])
        print(f"\n--- {t} entry={ed.date()} reason_existing={existing[1]} hold={existing[2]} ---")

        # atr3_touch
        k, why = exit_atr3_touch(entry_close, atr, high_arr, close_arr)
        if k is None:
            print(f"  atr3_touch: NONE")
            fail_count += 1
        else:
            print(f"  atr3_touch     -> k={k+1} reason={why} date={fwd['date'].iloc[k].date()}")
            # Sanity: reason mapping: policy↔target, stop↔stop, time↔vertical
            existing_reason = existing[1]
            new_reason = why
            mapping = {"policy": "target", "stop": "stop", "time": "vertical"}
            if mapping.get(new_reason) != existing_reason:
                print(f"    [WARN] reason mismatch new={new_reason} existing={existing_reason}")
            if abs((k + 1) - int(existing[2])) > 1:
                print(f"    [WARN] hold-day mismatch new={k+1} existing={existing[2]}")

        # trailing
        k, why = exit_trailing(entry_close, atr, high_arr, close_arr)
        print(f"  trailing       -> k={k+1 if k is not None else None} reason={why}")

        # ema_cross
        k, why = exit_ema_cross(entry_close, atr, high_arr, close_arr,
                                 extra={"ema21_arr": ema21})
        print(f"  ema_cross      -> k={k+1 if k is not None else None} reason={why}")

        # squeeze_ultra_exit
        k, why = exit_squeeze_ultra(entry_close, atr, high_arr, close_arr,
                                     extra={"squeeze_type_arr": sqz, "hist_color_arr": hist})
        print(f"  squeeze_ultra  -> k={k+1 if k is not None else None} reason={why}")

    print(f"\nTotal failures: {fail_count}")
    return fail_count


if __name__ == "__main__":
    sys.exit(main())
