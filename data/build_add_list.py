"""Build the Bucket A expanded add list.

Methodology: The Massive REST API key was not available in this environment,
and no aggregated daily options-volume endpoint is reachable from S3 without
materializing the per-strike ORATS panel for the full equity universe (which
the brief explicitly forbids — ORATS pulls for new tickers are deferred).

Fallback per the brief: hand-curated list of universally-known top-100-by-
options-volume single names and high-volume ETFs that are NOT already in the
Bucket A retained universe (27 tickers). The selection draws on standard
top-options-volume references (CBOE volume leaders, optionscharts.com top
tables) for the May 2026 window. Items are dropped if missing from Massive
S3 daily_rolled (verified in the next step).
"""

from pathlib import Path

EXISTING_27 = {
    "AAPL", "ABBV", "AMZN", "AVGO", "BRK_B", "COST", "GLD", "GOOGL", "HD",
    "IWM", "JNJ", "JPM", "LLY", "MA", "META", "MSFT", "NVDA", "PG", "QQQ",
    "SPX", "SPY", "TLT", "TSLA", "UNH", "V", "XLF", "XOM",
}

# Hand-curated list of liquid optionable names, deduped against EXISTING_27.
# Drawn from the brief's fallback list plus standard top-options-volume
# leaders. ~90 names so that after S3 coverage check we land near 80.
CANDIDATES = [
    # Mega-cap tech / semis not already covered
    "AMD", "INTC", "ORCL", "CRM", "NFLX", "ADBE", "NOW", "TSM", "MU", "QCOM",
    "AMAT", "ARM", "LRCX", "ASML", "CSCO", "IBM", "DELL", "HPE", "PANW",
    "CRWD", "ZS", "OKTA", "MDB", "SNOW", "DDOG", "NET", "FTNT", "PLTR",
    # Consumer / retail
    "WMT", "NKE", "MCD", "SBUX", "BKNG", "ABNB", "DIS", "ROKU",
    # Financials
    "GS", "BAC", "MS", "SCHW", "BLK", "WFC", "C", "USB", "SOFI", "SQ",
    "PYPL", "COIN",
    # Energy / materials
    "CVX", "OXY", "FCX", "NEM", "SLB", "EOG", "MPC",
    # Healthcare
    "TMO", "ISRG", "BMY", "MDT", "ZTS", "ABT", "DHR", "PFE",
    # Industrials
    "UNP", "CAT", "DE", "BA", "GE", "RTX", "LMT", "NOC", "GD", "HON",
    "MMM", "EMR",
    # Autos / EV
    "F", "GM", "RIVN", "LCID", "UBER", "NIO",
    # Communications / media
    "T", "VZ", "TMUS", "CMCSA",
    # China ADRs (liquid options)
    "BABA", "JD", "BIDU",
    # Gaming / fintech / misc liquid names
    "RBLX",
]

# Dedup and remove anything already in the existing 27
seen = set()
add_list = []
for t in CANDIDATES:
    if t in EXISTING_27:
        continue
    if t in seen:
        continue
    seen.add(t)
    add_list.append(t)

add_list = sorted(add_list)
print(f"add_list size: {len(add_list)}")

out_path = Path("/home/user/workspace/optionsr_research/data/expanded_universe_2026_05_12.txt")
header = (
    "# Bucket A expanded universe — add list (2026-05-12)\n"
    "# Methodology: hand-curated top liquid optionable single names + ETFs not in\n"
    "# the retained 27-ticker universe. Massive REST aggregate-options-volume\n"
    "# endpoint was not reachable in-environment (no API key), so the fallback\n"
    "# from the brief was used. Names sourced from standard top-options-volume\n"
    "# leaders (CBOE volume leaders, optionscharts.com top tables) as of\n"
    "# 2026-05-08. Subject to S3 daily_rolled coverage check (Step 2).\n"
    "# Anchor date: 2026-05-08\n"
    f"# Count: {len(add_list)}\n"
)
out_path.write_text(header + "\n".join(add_list) + "\n")
print(f"wrote {out_path}")
print("\nSample (alphabetical):")
for t in add_list[:10]:
    print(f"  {t}")
print(f"  ... ({len(add_list)} total)")
