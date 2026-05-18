"""Raw CSV data loader with schema validation and UTC enforcement.

Loads each data source from data/raw/, validates expected columns
and dtypes, normalizes timestamps to UTC, and deduplicates rows.
Every loaded DataFrame has a UTC-aware DatetimeIndex named 'timestamp'.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Schema definitions ───────────────────────────────────────────
# Maps source name -> (filename, required_columns, numeric_columns)
_SCHEMAS: dict[str, tuple[str, list[str], list[str]]] = {
    "ohlcv": (
        "btc_ohlcv.csv",
        ["timestamp", "open", "high", "low", "close", "volume"],
        ["open", "high", "low", "close", "volume"],
    ),
    "funding_rates": (
        "funding_rates.csv",
        ["timestamp", "funding_rate"],
        ["funding_rate"],
    ),
    "open_interest": (
        "open_interest.csv",
        ["timestamp", "open_interest"],
        ["open_interest"],
    ),
    "fear_greed": (
        "fear_greed.csv",
        ["timestamp", "fear_greed_value"],
        ["fear_greed_value"],
    ),
    "liquidation_data": (
        "liquidation_data.csv",
        ["timestamp", "long_liquidations", "short_liquidations"],
        ["long_liquidations", "short_liquidations"],
    ),
}


class SchemaValidationError(Exception):
    """Raised when a loaded CSV does not match expected schema."""


class RawDataLoader:
    """Loads and validates raw CSV data from the data/raw/ directory.

    Each loader method returns a DataFrame with:
    - UTC-aware DatetimeIndex named 'timestamp'
    - Validated numeric columns
    - No duplicate timestamps
    - Chronologically sorted rows

    Args:
        data_dir: Path to the raw data directory. Defaults to
            project-root/data/raw.
    """

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = data_dir or Path("data/raw")
        if not self.data_dir.exists():
            raise FileNotFoundError(
                f"Data directory not found: {self.data_dir}"
            )

    def _load_and_validate(
        self,
        source_name: str,
        parse_dates: list[str] | None = None,
    ) -> pd.DataFrame:
        """Generic loader: read CSV, validate schema, enforce UTC.

        Args:
            source_name: Key into _SCHEMAS defining file and columns.
            parse_dates: Columns to parse as dates. Defaults to
                ['timestamp'].

        Returns:
            Validated DataFrame with UTC DatetimeIndex.

        Raises:
            SchemaValidationError: If required columns are missing.
            FileNotFoundError: If the CSV file does not exist.
        """
        if parse_dates is None:
            parse_dates = ["timestamp"]

        filename, required_cols, numeric_cols = _SCHEMAS[source_name]
        filepath = self.data_dir / filename

        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")

        df = pd.read_csv(filepath, parse_dates=parse_dates)
        logger.info(
            "Loaded %s: %d rows, %d columns",
            filename, len(df), len(df.columns),
        )

        # Validate required columns
        missing = set(required_cols) - set(df.columns)
        if missing:
            raise SchemaValidationError(
                f"{filename} missing columns: {missing}"
            )

        # Enforce numeric dtypes
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Enforce UTC on timestamp
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

        # Assert timezone is UTC
        assert df["timestamp"].dt.tz is not None, (
            f"Timestamps in {filename} must be timezone-aware"
        )
        assert str(df["timestamp"].dt.tz) == "UTC", (
            f"Timestamps in {filename} must be UTC, "
            f"got {df['timestamp'].dt.tz}"
        )

        # Deduplicate and sort
        n_before = len(df)
        df = df.drop_duplicates(subset="timestamp", keep="last")
        n_dupes = n_before - len(df)
        if n_dupes > 0:
            logger.warning(
                "Removed %d duplicate timestamps from %s",
                n_dupes, filename,
            )

        df = df.sort_values("timestamp").reset_index(drop=True)
        df = df.set_index("timestamp")

        # Replace inf with NaN in numeric columns
        for col in numeric_cols:
            df[col] = df[col].replace(
                [np.inf, -np.inf], np.nan
            )

        return df

    def load_ohlcv(self) -> pd.DataFrame:
        """Load BTC OHLCV 1H candle data.

        Returns:
            DataFrame with columns: open, high, low, close, volume.
            Index: UTC-aware DatetimeIndex.
        """
        df = self._load_and_validate("ohlcv")
        # Validate OHLC price integrity
        mask = df["high"] < df["low"]
        if mask.any():
            n_invalid = int(mask.sum())
            logger.warning(
                "Found %d candles where high < low; clamping.", n_invalid
            )
            df.loc[mask, "high"] = df.loc[mask, ["high", "low"]].max(
                axis=1
            )

        # Volume must be non-negative
        df["volume"] = df["volume"].clip(lower=0.0)
        return df

    def load_funding_rates(self) -> pd.DataFrame:
        """Load BTC perpetual funding rates.

        Returns:
            DataFrame with column: funding_rate.
            Index: UTC-aware DatetimeIndex.
        """
        return self._load_and_validate("funding_rates")

    def load_open_interest(self) -> pd.DataFrame:
        """Load BTC futures aggregate open interest.

        Returns:
            DataFrame with column: open_interest.
            Index: UTC-aware DatetimeIndex.
        """
        df = self._load_and_validate("open_interest")
        df["open_interest"] = df["open_interest"].clip(lower=0.0)
        return df

    def load_fear_greed(self) -> pd.DataFrame:
        """Load Crypto Fear & Greed Index (daily).

        Returns:
            DataFrame with column: fear_greed_value (0-100 scale).
            Index: UTC-aware DatetimeIndex.
        """
        df = self._load_and_validate("fear_greed")
        df["fear_greed_value"] = df["fear_greed_value"].clip(
            lower=0.0, upper=100.0
        )
        return df

    def load_liquidation_data(self) -> pd.DataFrame:
        """Load liquidation data (taker volume proxy).

        Returns:
            DataFrame with columns: long_liquidations,
            short_liquidations.
            Index: UTC-aware DatetimeIndex.
        """
        df = self._load_and_validate("liquidation_data")
        df["long_liquidations"] = df["long_liquidations"].clip(lower=0.0)
        df["short_liquidations"] = df["short_liquidations"].clip(
            lower=0.0
        )
        return df

    def load_all(self) -> dict[str, pd.DataFrame]:
        """Load all available data sources.

        Returns:
            Dictionary mapping source name to validated DataFrame.
            Only includes sources whose CSV files exist.
        """
        sources: dict[str, Any] = {
            "ohlcv": self.load_ohlcv,
            "funding_rates": self.load_funding_rates,
            "open_interest": self.load_open_interest,
            "fear_greed": self.load_fear_greed,
            "liquidation_data": self.load_liquidation_data,
        }
        result: dict[str, pd.DataFrame] = {}
        for name, loader_fn in sources.items():
            try:
                result[name] = loader_fn()
            except FileNotFoundError:
                logger.warning("Skipping %s: file not found.", name)
        return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    loader = RawDataLoader()
    datasets = loader.load_all()
    for name, df in datasets.items():
        print(f"{name}: shape={df.shape}, "
              f"range=[{df.index.min()}, {df.index.max()}]")
        print(f"  dtypes: {dict(df.dtypes)}")
        print(f"  nulls: {dict(df.isnull().sum())}")
        print()
