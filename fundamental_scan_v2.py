
import csv
import gzip
import json
from io import BytesIO
from collections import defaultdict, Counter
from urllib.request import Request, urlopen

URL = (
    "https://assets.upstox.com/market-quote/"
    "instruments/exchange/complete.json.gz"
)

print("Downloading complete NSE and BSE instrument master...")

request = Request(URL, headers={"User-Agent": "Mozilla/5.0"})

with urlopen(request, timeout=180) as response:
    compressed = response.read()

with gzip.GzipFile(fileobj=BytesIO(compressed)) as gz:
    data = json.load(gz)

if isinstance(data, dict):
    data = data.get("data", [])

print("Total records received:", len(data))

# Keep all equity-segment instruments.
# Do NOT restrict instrument_type to EQ or BE.
equities = []

for item in data:
    segment = item.get("segment", "")

    if segment not in ("NSE_EQ", "BSE_EQ"):
        continue

    isin = str(item.get("isin") or "").strip()

    if not isin:
        continue

    exchange = item.get("exchange", "")

    if exchange not in ("NSE", "BSE"):
        continue

    equities.append({
        "isin": isin,
        "name": item.get("name", ""),
        "symbol": item.get("trading_symbol", ""),
        "exchange": exchange,
        "segment": segment,
        "instrument_type": item.get("instrument_type", ""),
        "instrument_key": item.get("instrument_key", ""),
        "security_type": item.get("security_type", ""),
        "lot_size": item.get("lot_size", 1)
    })

if not equities:
    raise RuntimeError("No NSE/BSE equity instruments found.")

# Save individual exchange listings.
listing_fields = list(equities[0].keys())

with open(
    "exchange_listings_v2.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:
    writer = csv.DictWriter(file, fieldnames=listing_fields)
    writer.writeheader()
    writer.writerows(equities)

# Group listings by ISIN.
grouped = defaultdict(list)

for item in equities:
    grouped[item["isin"]].append(item)

companies = []

for isin, listings in grouped.items():

    # Prefer NSE listing when available.
    listings.sort(
        key=lambda x: 0 if x["exchange"] == "NSE" else 1
    )

    primary = listings[0].copy()

    primary["exchanges"] = ",".join(
        sorted(set(x["exchange"] for x in listings))
    )

    primary["all_symbols"] = ",".join(
        sorted(set(x["symbol"] for x in listings))
    )

    companies.append(primary)

company_fields = list(companies[0].keys())

with open(
    "company_universe_v2.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:
    writer = csv.DictWriter(file, fieldnames=company_fields)
    writer.writeheader()
    writer.writerows(companies)

# Exchange-wise statistics.
exchange_counts = Counter(
    item["exchange"] for item in equities
)

type_counts = Counter(
    (item["exchange"], item["instrument_type"])
    for item in equities
)

print("\n========== SCANNER V2 RESULTS ==========")

print("Total exchange listings:", len(equities))
print("Unique companies:", len(companies))

print("\nNSE listings:", exchange_counts["NSE"])
print("BSE listings:", exchange_counts["BSE"])

print("\nInstrument types by exchange:")

for (exchange, instrument_type), count in sorted(type_counts.items()):
    print(exchange, instrument_type, count)

print("\nFiles generated:")
print("1. company_universe_v2.csv")
print("2. exchange_listings_v2.csv")

if exchange_counts["NSE"] == 0:
    raise RuntimeError("NSE equity listings missing.")

if exchange_counts["BSE"] == 0:
    raise RuntimeError(
        "BSE equity listings are still missing. "
        "Check instrument master data."
    )

print("\nSUCCESS: NSE AND BSE EQUITY UNIVERSE DOWNLOADED")
