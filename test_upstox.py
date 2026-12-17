
import os
import requests

access_token = os.getenv("UPSTOX_ACCESS_TOKEN")

if not access_token:
    raise ValueError("UPSTOX_ACCESS_TOKEN secret is missing")

url = "https://api.upstox.com/v2/user/profile"

headers = {
    "Accept": "application/json",
    "Authorization": f"Bearer {access_token}"
}

response = requests.get(url, headers=headers, timeout=30)

print("HTTP Status:", response.status_code)
print("Upstox Response:", response.text)

response.raise_for_status()

data = response.json()

if data.get("status") == "success":
    print("SUCCESS: Upstox API connected!")
else:
    raise RuntimeError("Upstox API connection was not successful")
