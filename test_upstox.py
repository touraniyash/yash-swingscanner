
import os
import requests
from datetime import date, timedelta
from urllib.parse import quote

token = os.getenv("UPSTOX_ACCESS_TOKEN")

if not token:
    raise ValueError("Missing UPSTOX_ACCESS_TOKEN")

instrument = quote("NSE_EQ|INE002A01018", safe="")

to_date = date.today()
from_date = to_date - timedelta(days=10)

url = (
    f"https://api.upstox.com/v3/historical-candle/"
    f"{instrument}/days/1/{to_date}/{from_date}"
)

headers = {
    "Accept": "application/json",
    "Authorization": f"Bearer {token}"
}

response = requests.get(url, headers=headers, timeout=30)

print("HTTP Status:", response.status_code)

response.raise_for_status()

data = response.json()

if data.get("status") == "success":
    candles = data.get("data", {}).get("candles", [])
    print("SUCCESS: Upstox Market Data Connected!")
    print("Candles received:", len(candles))
    print("Latest candle:", candles[0] if candles else "No candles")
else:
    raise RuntimeError(f"API error: {data}")
