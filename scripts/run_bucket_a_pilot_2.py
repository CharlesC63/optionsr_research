"""Run Bucket A Pilot 2 (univariate IC scoring round)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from optionsr_research.buckets.bucket_a.pilot_2_univariate_ic import (
    DEFAULT_MATRIX,
    DEFAULT_OUT,
    DEFAULT_TRADES_B_H5,
    run_pilot_2,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--matrix", default=DEFAULT_MATRIX)
    p.add_argument("--trades", default=DEFAULT_TRADES_B_H5)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--rho-max", type=float, default=0.7)
    p.add_argument("--top-n", type=int, default=25)
    p.add_argument("--top-pool", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    t0 = time.time()
    out = run_pilot_2(
        matrix_path=args.matrix,
        trades_path=args.trades,
        out_dir=args.out,
        n_boot=args.n_boot,
        rho_max=args.rho_max,
        top_n=args.top_n,
        top_for_orth_pool=args.top_pool,
        seed=args.seed,
    )
    elapsed = time.time() - t0
    print(f"[pilot2] complete in {elapsed/60:.2f} min")
    print(f"[pilot2] feature pool size: {out['summary']['feature_pool_size']}")
    print(f"[pilot2] random control IC_A: {out['summary']['random_control_ic_a']:.5f}")
    print(f"[pilot2] selected top: {out['summary']['n_selected']}")
    for i, f in enumerate(out["summary"]["top_25_features"], 1):
        row = out["ranked"][out["ranked"]["feature"] == f].iloc[0]
        print(f"  {i:2d}. {f:<45s} IC_A={row['IC_A']:+.4f} IC_B={row['IC_B']:+.4f} sign_ok={row['sign_consistent']}")


if __name__ == "__main__":
    main()
