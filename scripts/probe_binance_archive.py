import io
import zipfile

import requests

BASE = "https://data.binance.vision/data/futures/um/monthly"
FILES = {
    "trade_15m": f"{BASE}/klines/BTCUSDT/15m/BTCUSDT-15m-2025-01.zip",
    "mark_15m": f"{BASE}/markPriceKlines/BTCUSDT/15m/BTCUSDT-15m-2025-01.zip",
    "funding": f"{BASE}/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2025-01.zip",
}

for name, url in FILES.items():
    try:
        response = requests.get(url, timeout=45)
        print(f"{name}: HTTP {response.status_code}, bytes={len(response.content)}")
        if response.status_code != 200:
            continue
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            csv_name = next(x for x in archive.namelist() if x.lower().endswith(".csv"))
            with archive.open(csv_name) as f:
                print(f"{name} CSV first lines:")
                for _ in range(2):
                    line = f.readline().decode("utf-8", errors="replace").strip()
                    if not line:
                        break
                    print(line[:500])
    except Exception as exc:
        print(f"{name}: ERROR {type(exc).__name__}: {exc}")
