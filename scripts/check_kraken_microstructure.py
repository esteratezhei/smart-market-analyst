"""Non-blocking live smoke check for Kraken BTC/USD order book and trades."""
from __future__ import annotations

from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


import json
import requests

from market_microstructure import parse_kraken_order_book, parse_kraken_recent_trades


def main() -> None:
    result = {}
    endpoints = (
        ("depth", "https://api.kraken.com/0/public/Depth", {"pair": "XBTUSD", "count": 100}),
        ("trades", "https://api.kraken.com/0/public/Trades", {"pair": "XBTUSD"}),
    )
    for name, url, params in endpoints:
        try:
            response = requests.get(
                url, params=params,
                headers={"User-Agent": "SmartMarketAnalyst/4.0"},
                timeout=15,
            )
            response.raise_for_status()
            payload = response.json()
            parsed = (
                parse_kraken_order_book(payload) if name == "depth"
                else parse_kraken_recent_trades(payload)
            )
            result[name] = {
                "status": "ok",
                "levels": parsed.get("bid_levels"),
                "trades": parsed.get("trade_count"),
            }
        except Exception as exc:
            result[name] = {"status": "unavailable", "error": str(exc)}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
