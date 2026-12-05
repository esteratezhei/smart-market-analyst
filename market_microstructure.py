"""Validated snapshot analytics for Kraken BTC/USD spot order book and trades.

These are venue-local, short-horizon observations. Order-book depth can be
cancelled/spoofed; recent-trade CVD covers only the returned sample. Neither
identifies whales, off-exchange flows or institutional intent.
"""
from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any


def _pair_result(payload: dict[str, Any]) -> dict[str, Any]:
    errors = payload.get("error") or []
    if errors:
        raise RuntimeError("; ".join(str(item) for item in errors))
    result = payload.get("result") or {}
    pairs = [key for key in result if key != "last"]
    if not pairs:
        raise ValueError("Kraken response contains no BTC/USD market data.")
    value = result[pairs[0]]
    if not isinstance(value, (dict, list)):
        raise ValueError("Kraken market-data payload is malformed.")
    return value


def _levels(raw: Any, label: str) -> list[tuple[float, float]]:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Kraken order book {label} side is empty.")
    levels: list[tuple[float, float]] = []
    for row in raw:
        if not isinstance(row, (list, tuple)) or len(row) < 2:
            raise ValueError("Malformed Kraken order book level.")
        price, quantity = float(row[0]), float(row[1])
        if not math.isfinite(price) or not math.isfinite(quantity) or price <= 0 or quantity <= 0:
            raise ValueError("Order book prices and quantities must be finite and positive.")
        levels.append((price, quantity))
    return levels


def parse_kraken_order_book(payload: dict[str, Any]) -> dict[str, Any]:
    """Parse a current Kraken Depth snapshot and calculate banded depth."""
    book = _pair_result(payload)
    if not isinstance(book, dict):
        raise ValueError("Kraken order book payload must be an object.")
    bids = _levels(book.get("bids"), "bid")
    asks = _levels(book.get("asks"), "ask")
    best_bid = max(price for price, _ in bids)
    best_ask = min(price for price, _ in asks)
    if best_bid >= best_ask:
        raise ValueError("Crossed or locked order book snapshot.")
    mid = (best_bid + best_ask) / 2.0
    bands: dict[str, dict[str, float]] = {}
    for band in (0.001, 0.0025, 0.005):
        bid_usd = sum(p * q for p, q in bids if p >= mid * (1 - band))
        ask_usd = sum(p * q for p, q in asks if p <= mid * (1 + band))
        total = bid_usd + ask_usd
        bands[f"{band * 100:.2f}%"] = {
            "bid_depth_usd": bid_usd,
            "ask_depth_usd": ask_usd,
            "imbalance": (bid_usd - ask_usd) / total if total else 0.0,
        }
    return {
        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid": mid,
        "spread_bps": (best_ask - best_bid) / mid * 10_000,
        "bands": bands,
        "bid_levels": len(bids),
        "ask_levels": len(asks),
    }


def parse_kraken_recent_trades(payload: dict[str, Any]) -> dict[str, Any]:
    """Summarize the last up-to-1000 public trades returned by Kraken."""
    trades = _pair_result(payload)
    rows = trades.get("trades") if isinstance(trades, dict) else trades
    if not isinstance(rows, list) or not rows:
        raise ValueError("Kraken returned no recent BTC/USD trades.")
    buy_qty = sell_qty = buy_usd = sell_usd = 0.0
    buy_count = sell_count = 0
    latest_ts = None
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) < 4:
            raise ValueError("Malformed Kraken trade record.")
        price, quantity, timestamp = float(row[0]), float(row[1]), float(row[2])
        side = str(row[3]).lower()
        if (
            not math.isfinite(price) or not math.isfinite(quantity)
            or not math.isfinite(timestamp) or price <= 0 or quantity <= 0
            or side not in ("b", "s")
        ):
            raise ValueError("Invalid Kraken trade price, quantity, timestamp or side.")
        notional = price * quantity
        if side == "b":
            buy_qty += quantity
            buy_usd += notional
            buy_count += 1
        else:
            sell_qty += quantity
            sell_usd += notional
            sell_count += 1
        latest_ts = timestamp if latest_ts is None else max(latest_ts, timestamp)

    return {
        "trade_count": len(rows),
        "buy_count": buy_count,
        "sell_count": sell_count,
        "buy_volume_btc": buy_qty,
        "sell_volume_btc": sell_qty,
        "cvd_btc": buy_qty - sell_qty,
        "buy_notional_usd": buy_usd,
        "sell_notional_usd": sell_usd,
        "cvd_usd": buy_usd - sell_usd,
        "last_trade_at": datetime.fromtimestamp(latest_ts, tz=timezone.utc).isoformat(),
    }


def combine_microstructure_snapshot(
    order_book: dict[str, Any],
    trades: dict[str, Any],
    *,
    fetched_at: datetime | None = None,
    stale_after_seconds: int = 300,
) -> dict[str, Any]:
    fetched_at = fetched_at or datetime.now(timezone.utc)
    if fetched_at.tzinfo is None:
        raise ValueError("fetched_at must be timezone-aware.")
    trade_time = datetime.fromisoformat(trades["last_trade_at"])
    age = max(0.0, (fetched_at.astimezone(timezone.utc) - trade_time).total_seconds())
    return {
        "source": "Kraken XBT/USD Spot",
        "fetched_at": fetched_at.astimezone(timezone.utc).isoformat(),
        "order_book": order_book,
        "trades": trades,
        "trade_age_seconds": age,
        "trades_stale": age > stale_after_seconds,
    }
