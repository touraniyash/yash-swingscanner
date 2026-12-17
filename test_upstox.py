
import os
import requests

token = os.getenv("UPSTOX_ACCESS_TOKEN")

url = "https://api.upstox.com/v2/fundamentals/INE002A01018/income-statement"

params = {
    "type": "consolidated",
    "time_period": "yearly",
    "fs": "true"
}

headers = {
    "Accept": "application/json",
    "Authorization": f"Bearer {token}"
}

response = requests.get(
    url, params=params, headers=headers, timeout=30
)

print("HTTP Status:", response.status_code)
response.raise_for_status()

data = response.json()

for item in data.get("data", {}).get("income_statement", []):
    print("\nCategory:", item["category"])
    for year in item.get("history", []):
        print(year)

for item in data.get("data", {}).get("full_statement", []):
    if item.get("particular") in ["EPS - Basic", "EPS - Diluted"]:
        print("\n", item["particular"], item["history"])

print("\nFUNDAMENTALS API TEST SUCCESSFUL")
