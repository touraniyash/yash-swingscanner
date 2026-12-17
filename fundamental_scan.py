
import csv
import gzip
import json
from collections import Counter, defaultdict
from io import BytesIO
from urllib.request import Request, urlopen

URL = (
    "https://assets.upstox.com/market-quote/"
    "instruments/exchange/complete.json.gz"
)

print("Downloading Upstox instrument master...")

request = Request(URL, headers={"User-Agent": "Mozilla/5.0"})

with urlopen(request, timeout=120) as response:
    compressed_data = response.read()

with gzip.GzipFile(fileobj=BytesIO(compressed_data)) as gz:
    instruments = json.load(gz)

if isinstance(instruments, dict):
    instruments = instruments.get("data", [])

print("Total instrument records:", len(instruments))

# Keep equity securities from NSE and BSE.
equities = []

for item in instruments:
    if item.get("segment") not in ("NSE_EQ", "BSE_EQ"):
        continue

    isin = item.get("isin", "").strip()

    if not isin:
        continue

    if item.get("instrument_type") not in ("EQ", "BE"):
        continue

    equities.append({
        "isin": isin,
        "name": item.get("name", ""),
        "symbol": item.get("trading_symbol", ""),
        "exchange": item.get("exchange", ""),
        "segment": item.get("segment", ""),
        "instrument_type": item.get("instrument_type", ""),
        "instrument_key": item.get("instrument_key", ""),
        "security_type": item.get("security_type", "")
    })

# Save every exchange listing.
listing_fields = list(equities[0].keys()) if equities else []

with open("exchange_listings.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=listing_fields)
    writer.writeheader()
    writer.writerows(equities)

# Deduplicate companies by ISIN.
grouped = defaultdict(list)

for item in equities:
    grouped[item["isin"]].append(item)

companies = []

for isin, listings in grouped.items():
    # Prefer NSE if the company is listed on both exchanges.
    primary = sorted(
        listings,
        key=lambda x: 0 if x["exchange"] == "NSE" else 1
    )[0]

    row = primary.copy()
    row["exchanges"] = ",".join(
        sorted(set(x["exchange"] for x in listings))
    )
    companies.append(row)

company_fields = list(companies[0].keys()) if companies else []

with open("company_universe.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=company_fields)
    writer.writeheader()
    writer.writerows(companies)

print("\nUNIVERSE DOWNLOAD SUCCESSFUL")
print("Exchange listings:", len(equities))
print("Unique companies:", len(companies))
print("NSE listings:", sum(x["exchange"] == "NSE" for x in equities))
print("BSE listings:", sum(x["exchange"] == "BSE" for x in equities))

print("\nInstrument types:", dict(Counter(
    x["instrument_type"] for x in equities
)))

print("\nSecurity types:", dict(Counter(
    x["security_type"] or "Not specified" for x in equities
)))

print("\nFiles created:")
print("- company_universe.csv")
print("- exchange_listings.csv")
