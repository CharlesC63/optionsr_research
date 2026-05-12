"""Check Massive S3 daily_rolled coverage for the add-list tickers.

For each candidate ticker, verify presence of at least one file in:
  s3://optionsr-thetadata-569016464204-us-east-1/massive/daily_rolled/
in the sample months: 2023-01, 2024-06, 2025-06, 2026-04.
"""
from __future__ import annotations
import boto3
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BUCKET = "optionsr-thetadata-569016464204-us-east-1"
PREFIX = "massive/daily_rolled/"
SAMPLE_MONTHS = [(2023, 1), (2024, 6), (2025, 6), (2026, 4)]

ADD_LIST_PATH = Path("/home/user/workspace/optionsr_research/data/expanded_universe_2026_05_12.txt")

tickers = [
    line.strip() for line in ADD_LIST_PATH.read_text().splitlines()
    if line.strip() and not line.startswith("#")
]
print(f"checking {len(tickers)} tickers x {len(SAMPLE_MONTHS)} months")

session = boto3.Session(profile_name="optionsr", region_name="us-east-1")
s3 = session.client("s3")


def check_one(ticker: str) -> tuple[str, dict[tuple[int, int], int]]:
    """Return (ticker, {(year, month): n_files})."""
    found: dict[tuple[int, int], int] = {}
    for y, m in SAMPLE_MONTHS:
        prefix = f"{PREFIX}year={y}/month={m:02d}/symbol={ticker}/"
        resp = s3.list_objects_v2(Bucket=BUCKET, Prefix=prefix, MaxKeys=5)
        found[(y, m)] = resp.get("KeyCount", 0)
    return ticker, found


covered: list[str] = []
dropped: list[tuple[str, dict]] = []

with ThreadPoolExecutor(max_workers=16) as ex:
    futures = {ex.submit(check_one, t): t for t in tickers}
    for fut in as_completed(futures):
        ticker, found = fut.result()
        # require ALL 4 sample months to have at least one file
        if all(found[m] > 0 for m in SAMPLE_MONTHS):
            covered.append(ticker)
        else:
            dropped.append((ticker, found))

covered = sorted(covered)
print(f"\ncovered: {len(covered)}")
print(f"dropped: {len(dropped)}")
for t, f in dropped:
    print(f"  DROP {t}: {f}")

# Write the FINAL S3-verified list (keep header), overwrite the same file
header_lines = [
    "# Bucket A expanded universe — add list (2026-05-12)",
    "# Methodology: hand-curated top liquid optionable single names + ETFs not in",
    "# the retained 27-ticker universe. Massive REST aggregate-options-volume",
    "# endpoint was not reachable in-environment (no API key), so the fallback",
    "# from the brief was used. Names sourced from standard top-options-volume",
    "# leaders (CBOE volume leaders, optionscharts.com top tables) as of",
    "# 2026-05-08. Filtered to those with Massive S3 daily_rolled coverage in all",
    "# four sample months (2023-01, 2024-06, 2025-06, 2026-04).",
    "# Anchor date: 2026-05-08",
    f"# Count: {len(covered)}",
    f"# Dropped (no S3 coverage): {', '.join(t for t, _ in dropped) or 'none'}",
]
out = "\n".join(header_lines) + "\n" + "\n".join(covered) + "\n"
ADD_LIST_PATH.write_text(out)
print(f"\nwrote {ADD_LIST_PATH} ({len(covered)} tickers)")
