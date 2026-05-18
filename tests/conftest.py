"""Shared test fixtures for the bitcoin-regime-forecasting test suite.

Provides small, deterministic DataFrames that mirror the schema
of each real data source for fast, isolated unit testing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def tmp_raw_dir(tmp_path: object) -> object:
    """Create a temporary data/raw directory structure."""
    from pathlib import Path
    raw_dir = Path(str(tmp_path)) / "data" / "raw"
    raw_dir.mkdir(parents=True)
    return raw_dir


@pytest.fixture
def sample_ohlcv_df() -> pd.DataFrame:
    """Small OHLCV DataFrame: 24 hourly candles."""
    timestamps = pd.date_range(
        "2024-01-01", periods=24, freq="h", tz="UTC"
    )
    rng = np.random.default_rng(42)
    close = 42000.0 + rng.standard_normal(24).cumsum() * 100
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": close - rng.uniform(10, 50, 24),
            "high": close + rng.uniform(50, 200, 24),
            "low": close - rng.uniform(50, 200, 24),
            "close": close,
            "volume": rng.uniform(100, 5000, 24),
        }
    )


@pytest.fixture
def sample_funding_df() -> pd.DataFrame:
    """Small funding rates DataFrame: 3 settlements per day."""
    timestamps = pd.date_range(
        "2024-01-01", periods=9, freq="8h", tz="UTC"
    )
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "funding_rate": rng.uniform(-0.001, 0.001, 9),
        }
    )


@pytest.fixture
def sample_oi_df() -> pd.DataFrame:
    """Small open interest DataFrame: 4H intervals."""
    timestamps = pd.date_range(
        "2024-01-01", periods=18, freq="4h", tz="UTC"
    )
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open_interest": rng.uniform(50000, 100000, 18),
        }
    )


@pytest.fixture
def sample_fgi_df() -> pd.DataFrame:
    """Small Fear & Greed DataFrame: daily values."""
    timestamps = pd.date_range(
        "2024-01-01", periods=3, freq="D", tz="UTC"
    )
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "fear_greed_value": [25, 50, 75],
            "fear_greed_classification": [
                "Extreme Fear", "Neutral", "Greed",
            ],
        }
    )


@pytest.fixture
def sample_liquidation_df() -> pd.DataFrame:
    """Small liquidation proxy DataFrame: hourly."""
    timestamps = pd.date_range(
        "2024-01-01", periods=24, freq="h", tz="UTC"
    )
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "long_liquidations": rng.uniform(1000, 50000, 24),
            "short_liquidations": rng.uniform(1000, 50000, 24),
        }
    )


def write_csv_fixture(
    df: pd.DataFrame,
    directory: object,
    filename: str,
) -> None:
    """Helper to write a fixture DataFrame as CSV."""
    from pathlib import Path
    path = Path(str(directory)) / filename
    df.to_csv(path, index=False)
