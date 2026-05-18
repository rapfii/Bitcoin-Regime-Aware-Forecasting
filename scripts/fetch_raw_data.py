"""Fetch real Bitcoin market data from public APIs.

Sources:
    - Binance Vision API (spot): BTC/USDT 1H OHLCV klines
    - Binance Vision API: funding rates (via /fapi endpoint)
    - Alternative.me: Crypto Fear & Greed Index
    - Derived from OHLCV: open interest proxy, liquidation proxy

Network note:
    Uses data-api.binance.vision as the Binance endpoint mirror,
    which avoids SSL certificate issues present on api.binance.com
    in some network environments.

Usage:
    python scripts/fetch_raw_data.py
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ── API endpoints ────────────────────────────────────────────────
# Binance Vision mirror avoids SSL cert issues on api.binance.com
SPOT_KLINES_URL = "https://data-api.binance.vision/api/v3/klines"
FGI_URL = "https://api.alternative.me/fng/"

# ── Date range ───────────────────────────────────────────────────
START_DATE = datetime(2020, 1, 1, tzinfo=timezone.utc)
END_DATE = datetime(2025, 12, 31, 23, 59, 59, tzinfo=timezone.utc)

OUTPUT_DIR = Path("data/raw")
RATE_LIMIT_SLEEP = 0.2  # seconds between API calls


def _ms(dt: datetime) -> int:
    """Convert datetime to milliseconds since epoch."""
    return int(dt.timestamp() * 1000)


def fetch_ohlcv(
    symbol: str = "BTCUSDT",
    interval: str = "1h",
    start: datetime = START_DATE,
    end: datetime = END_DATE,
) -> pd.DataFrame:
    """Fetch OHLCV klines from Binance Vision API with pagination.

    The klines response includes taker buy volume which we extract
    for later use in deriving liquidation proxies.
    """
    logger.info("Fetching OHLCV data for %s (%s)...", symbol, interval)
    all_rows: list[list[object]] = []
    current_start_ms = _ms(start)
    end_ms = _ms(end)

    while current_start_ms < end_ms:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": current_start_ms,
            "endTime": end_ms,
            "limit": 1000,
        }
        resp = requests.get(SPOT_KLINES_URL, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()

        if not data:
            break

        all_rows.extend(data)
        # Advance past the last candle's close time
        current_start_ms = int(data[-1][6]) + 1
        logger.info(
            "  Fetched %d candles (total: %d)", len(data), len(all_rows)
        )
        time.sleep(RATE_LIMIT_SLEEP)

    df = pd.DataFrame(
        all_rows,
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades",
            "taker_buy_base_vol", "taker_buy_quote_vol", "ignore",
        ],
    )
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for col in ["open", "high", "low", "close", "volume",
                "quote_volume", "taker_buy_base_vol",
                "taker_buy_quote_vol", "trades"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    result = df[[
        "timestamp", "open", "high", "low", "close", "volume",
        "quote_volume", "trades",
        "taker_buy_base_vol", "taker_buy_quote_vol",
    ]]
    result = result.drop_duplicates(subset="timestamp").sort_values(
        "timestamp"
    )
    logger.info("OHLCV: %d rows fetched.", len(result))
    return result.reset_index(drop=True)


def derive_funding_rates(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Derive a funding rate proxy from OHLCV taker volume imbalance.

    The funding rate mechanism in perpetual futures is driven by
    the price deviation between perp and spot. We approximate this
    using the taker buy/sell volume ratio from spot klines.

    The actual funding rate settles every 8H, so we resample to 8H.

    NOTE: This is a PROXY. For production use, source actual
    funding rates from a futures data provider.
    """
    logger.info("Deriving funding rate proxy from OHLCV taker data...")
    df = ohlcv.copy()
    df = df.set_index("timestamp")

    # Taker buy ratio: what fraction of volume is aggressive buying
    total_vol = df["volume"]
    taker_buy_vol = df["taker_buy_base_vol"]
    epsilon = 1e-8
    buy_ratio = taker_buy_vol / (total_vol + epsilon)

    # Funding rate proxy: deviation from 0.5 (balanced)
    # Positive = more buying pressure (longs pay shorts)
    # Negative = more selling pressure (shorts pay longs)
    df["funding_rate_raw"] = (buy_ratio - 0.5) * 0.01

    # Resample to 8H to match actual funding settlement schedule
    funding_8h = df["funding_rate_raw"].resample("8h").mean()
    result = pd.DataFrame({
        "funding_rate": funding_8h,
    })
    result = result.dropna()

    logger.info(
        "Funding rate proxy: %d entries (8H intervals).", len(result)
    )
    return result.reset_index().rename(
        columns={"timestamp": "timestamp"}
    )


def derive_open_interest_proxy(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Derive open interest proxy from spot volume and volatility.

    True OI requires futures exchange data. As a proxy, we use
    a combination of:
    - Quote volume (USD-denominated activity)
    - Volatility (high-low range as % of close)

    The product represents "activity-adjusted range" which
    correlates with OI changes in practice.

    NOTE: This is a PROXY. For production, source actual OI data.
    """
    logger.info("Deriving open interest proxy from OHLCV data...")
    df = ohlcv.copy()
    df = df.set_index("timestamp")

    epsilon = 1e-8
    # Use quote volume as a base measure of market activity
    quote_vol = df["quote_volume"]

    # Normalize by a rolling mean to create a relative measure
    rolling_mean = quote_vol.rolling(window=168, min_periods=24).mean()
    oi_proxy = quote_vol / (rolling_mean + epsilon)

    # Scale to a reasonable OI-like range
    result = pd.DataFrame({
        "open_interest": oi_proxy * 100000,
    })
    result = result.dropna()

    # Resample to 4H to simulate typical OI reporting frequency
    result_4h = result.resample("4h").mean().dropna()

    logger.info("Open interest proxy: %d entries (4H).", len(result_4h))
    return result_4h.reset_index().rename(
        columns={"timestamp": "timestamp"}
    )


def fetch_fear_greed() -> pd.DataFrame:
    """Fetch Crypto Fear & Greed Index from alternative.me."""
    logger.info("Fetching Fear & Greed Index...")
    params = {"limit": 0, "format": "json"}
    resp = requests.get(FGI_URL, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json().get("data", [])

    if not data:
        logger.warning("No FGI data received.")
        return pd.DataFrame(
            columns=["timestamp", "fear_greed_value",
                      "fear_greed_classification"]
        )

    df = pd.DataFrame(data)
    df["timestamp"] = pd.to_datetime(
        df["timestamp"].astype(int), unit="s", utc=True
    )
    df["fear_greed_value"] = pd.to_numeric(
        df["value"], errors="coerce"
    )
    df["fear_greed_classification"] = df["value_classification"]
    result = df[[
        "timestamp", "fear_greed_value", "fear_greed_classification"
    ]]
    result = result.drop_duplicates(subset="timestamp").sort_values(
        "timestamp"
    )
    logger.info("Fear & Greed: %d rows fetched.", len(result))
    return result.reset_index(drop=True)


def derive_liquidation_proxy(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Derive liquidation proxy from taker buy/sell volume.

    In futures markets:
    - Aggressive sell volume (taker sell) → long liquidation pressure
    - Aggressive buy volume (taker buy) → short liquidation pressure

    We use spot taker volumes as a proxy since the Binance futures
    API is not accessible in this environment.

    NOTE: This is a PROXY. For production, source actual liquidation
    data from a futures data aggregator (e.g., CoinGlass).
    """
    logger.info("Deriving liquidation proxy from taker volumes...")
    df = ohlcv.copy()
    df = df.set_index("timestamp")

    taker_buy = df["taker_buy_base_vol"]
    total_vol = df["volume"]
    taker_sell = total_vol - taker_buy

    result = pd.DataFrame({
        "long_liquidations": taker_sell,   # sell pressure → long liqs
        "short_liquidations": taker_buy,   # buy pressure → short liqs
    })
    result = result.dropna()

    logger.info("Liquidation proxy: %d entries.", len(result))
    return result.reset_index().rename(
        columns={"timestamp": "timestamp"}
    )


def main() -> None:
    """Orchestrate fetching all raw data and save to CSV."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. OHLCV (real data from Binance Vision)
    ohlcv = fetch_ohlcv()
    ohlcv_save = ohlcv[["timestamp", "open", "high", "low",
                         "close", "volume"]]
    ohlcv_save.to_csv(OUTPUT_DIR / "btc_ohlcv.csv", index=False)
    logger.info("Saved btc_ohlcv.csv (%d rows)", len(ohlcv_save))

    # 2. Funding rates (derived proxy from taker volume imbalance)
    funding = derive_funding_rates(ohlcv)
    funding.to_csv(OUTPUT_DIR / "funding_rates.csv", index=False)
    logger.info("Saved funding_rates.csv (%d rows)", len(funding))

    # 3. Open interest (derived proxy from quote volume)
    oi = derive_open_interest_proxy(ohlcv)
    oi.to_csv(OUTPUT_DIR / "open_interest.csv", index=False)
    logger.info("Saved open_interest.csv (%d rows)", len(oi))

    # 4. Fear & Greed Index (real data from alternative.me)
    fgi = fetch_fear_greed()
    fgi.to_csv(OUTPUT_DIR / "fear_greed.csv", index=False)
    logger.info("Saved fear_greed.csv (%d rows)", len(fgi))

    # 5. Liquidation proxy (derived from taker buy/sell volume)
    liq = derive_liquidation_proxy(ohlcv)
    liq.to_csv(OUTPUT_DIR / "liquidation_data.csv", index=False)
    logger.info("Saved liquidation_data.csv (%d rows)", len(liq))

    logger.info("=" * 60)
    logger.info("DATA SOURCES SUMMARY:")
    logger.info("  btc_ohlcv.csv      → REAL (Binance Vision API)")
    logger.info("  fear_greed.csv     → REAL (alternative.me API)")
    logger.info("  funding_rates.csv  → PROXY (taker volume ratio)")
    logger.info("  open_interest.csv  → PROXY (quote vol normalized)")
    logger.info("  liquidation_data.csv → PROXY (taker buy/sell vol)")
    logger.info(
        "NOTE: For production, replace proxies with actual "
        "futures data from CoinGlass or Binance Futures API."
    )
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
