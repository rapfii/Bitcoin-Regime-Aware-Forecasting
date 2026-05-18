"""Unit tests for src.data.data_loader.RawDataLoader.

Coverage targets:
    - Schema validation (missing columns, wrong dtypes)
    - UTC enforcement and timezone handling
    - Deduplication of timestamps
    - OHLC integrity checks (high >= low)
    - Handling of missing files
    - Infinity/NaN replacement
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.data_loader import RawDataLoader, SchemaValidationError

# ── Helpers ──────────────────────────────────────────────────────


def _write_csv(
    df: pd.DataFrame,
    directory: Path,
    filename: str,
) -> Path:
    """Write a DataFrame to CSV in the given directory."""
    path = directory / filename
    df.to_csv(path, index=False)
    return path


# ── Test: Directory handling ─────────────────────────────────────


class TestDirectoryHandling:
    def test_missing_directory_raises(self, tmp_path: Path) -> None:
        nonexistent = tmp_path / "does_not_exist"
        with pytest.raises(FileNotFoundError):
            RawDataLoader(data_dir=nonexistent)

    def test_valid_directory(self, tmp_path: Path) -> None:
        loader = RawDataLoader(data_dir=tmp_path)
        assert loader.data_dir == tmp_path


# ── Test: OHLCV loading ─────────────────────────────────────────


class TestLoadOHLCV:
    def test_valid_ohlcv(
        self, tmp_path: Path, sample_ohlcv_df: pd.DataFrame
    ) -> None:
        _write_csv(sample_ohlcv_df, tmp_path, "btc_ohlcv.csv")
        loader = RawDataLoader(data_dir=tmp_path)
        df = loader.load_ohlcv()

        assert isinstance(df.index, pd.DatetimeIndex)
        assert str(df.index.tz) == "UTC"
        assert df.index.is_monotonic_increasing
        assert set(["open", "high", "low", "close", "volume"]).issubset(
            set(df.columns)
        )
        assert len(df) == 24

    def test_ohlcv_numeric_enforcement(
        self, tmp_path: Path
    ) -> None:
        """Non-numeric values in price columns become NaN."""
        df = pd.DataFrame({
            "timestamp": pd.date_range(
                "2024-01-01", periods=3, freq="h", tz="UTC"
            ),
            "open": [100.0, "bad", 102.0],
            "high": [105.0, 106.0, 107.0],
            "low": [95.0, 94.0, 93.0],
            "close": [101.0, 103.0, 104.0],
            "volume": [1000, 2000, 3000],
        })
        _write_csv(df, tmp_path, "btc_ohlcv.csv")
        loader = RawDataLoader(data_dir=tmp_path)
        result = loader.load_ohlcv()

        assert pd.isna(result.iloc[1]["open"])
        assert result.iloc[0]["open"] == 100.0

    def test_ohlcv_deduplication(
        self, tmp_path: Path
    ) -> None:
        """Duplicate timestamps are removed (keep last)."""
        ts = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
        df = pd.DataFrame({
            "timestamp": [ts, ts, ts + pd.Timedelta(hours=1)],
            "open": [100.0, 101.0, 102.0],
            "high": [105.0, 106.0, 107.0],
            "low": [95.0, 96.0, 97.0],
            "close": [101.0, 102.0, 103.0],
            "volume": [1000, 2000, 3000],
        })
        _write_csv(df, tmp_path, "btc_ohlcv.csv")
        loader = RawDataLoader(data_dir=tmp_path)
        result = loader.load_ohlcv()

        assert len(result) == 2

    def test_ohlcv_high_low_clamp(
        self, tmp_path: Path
    ) -> None:
        """Candles where high < low are clamped."""
        df = pd.DataFrame({
            "timestamp": pd.date_range(
                "2024-01-01", periods=2, freq="h", tz="UTC"
            ),
            "open": [100.0, 100.0],
            "high": [90.0, 110.0],   # first row: high < low
            "low": [95.0, 95.0],
            "close": [92.0, 105.0],
            "volume": [1000, 2000],
        })
        _write_csv(df, tmp_path, "btc_ohlcv.csv")
        loader = RawDataLoader(data_dir=tmp_path)
        result = loader.load_ohlcv()

        assert result.iloc[0]["high"] >= result.iloc[0]["low"]

    def test_ohlcv_negative_volume_clipped(
        self, tmp_path: Path
    ) -> None:
        df = pd.DataFrame({
            "timestamp": pd.date_range(
                "2024-01-01", periods=2, freq="h", tz="UTC"
            ),
            "open": [100.0, 101.0],
            "high": [105.0, 106.0],
            "low": [95.0, 96.0],
            "close": [101.0, 102.0],
            "volume": [-100, 2000],
        })
        _write_csv(df, tmp_path, "btc_ohlcv.csv")
        loader = RawDataLoader(data_dir=tmp_path)
        result = loader.load_ohlcv()
        assert result.iloc[0]["volume"] == 0.0

    def test_ohlcv_inf_replaced(
        self, tmp_path: Path
    ) -> None:
        df = pd.DataFrame({
            "timestamp": pd.date_range(
                "2024-01-01", periods=2, freq="h", tz="UTC"
            ),
            "open": [100.0, float("inf")],
            "high": [105.0, 106.0],
            "low": [95.0, 96.0],
            "close": [101.0, 102.0],
            "volume": [1000, 2000],
        })
        _write_csv(df, tmp_path, "btc_ohlcv.csv")
        loader = RawDataLoader(data_dir=tmp_path)
        result = loader.load_ohlcv()
        assert not np.isinf(result["open"]).any()

    def test_missing_file_raises(
        self, tmp_path: Path
    ) -> None:
        loader = RawDataLoader(data_dir=tmp_path)
        with pytest.raises(FileNotFoundError):
            loader.load_ohlcv()


# ── Test: Schema validation ─────────────────────────────────────


class TestSchemaValidation:
    def test_missing_column_raises(
        self, tmp_path: Path
    ) -> None:
        """Missing required columns raise SchemaValidationError."""
        df = pd.DataFrame({
            "timestamp": pd.date_range(
                "2024-01-01", periods=2, freq="h", tz="UTC"
            ),
            "open": [100.0, 101.0],
            # Missing: high, low, close, volume
        })
        _write_csv(df, tmp_path, "btc_ohlcv.csv")
        loader = RawDataLoader(data_dir=tmp_path)
        with pytest.raises(SchemaValidationError):
            loader.load_ohlcv()


# ── Test: Funding rates loading ──────────────────────────────────


class TestLoadFundingRates:
    def test_valid_funding(
        self, tmp_path: Path, sample_funding_df: pd.DataFrame
    ) -> None:
        _write_csv(sample_funding_df, tmp_path, "funding_rates.csv")
        loader = RawDataLoader(data_dir=tmp_path)
        df = loader.load_funding_rates()

        assert "funding_rate" in df.columns
        assert str(df.index.tz) == "UTC"
        assert len(df) == 9


# ── Test: Open interest loading ──────────────────────────────────


class TestLoadOpenInterest:
    def test_valid_oi(
        self, tmp_path: Path, sample_oi_df: pd.DataFrame
    ) -> None:
        _write_csv(sample_oi_df, tmp_path, "open_interest.csv")
        loader = RawDataLoader(data_dir=tmp_path)
        df = loader.load_open_interest()

        assert "open_interest" in df.columns
        assert (df["open_interest"] >= 0).all()

    def test_oi_negative_clipped(
        self, tmp_path: Path
    ) -> None:
        df = pd.DataFrame({
            "timestamp": pd.date_range(
                "2024-01-01", periods=2, freq="4h", tz="UTC"
            ),
            "open_interest": [-100, 50000],
        })
        _write_csv(df, tmp_path, "open_interest.csv")
        loader = RawDataLoader(data_dir=tmp_path)
        result = loader.load_open_interest()
        assert result.iloc[0]["open_interest"] == 0.0


# ── Test: Fear & Greed loading ───────────────────────────────────


class TestLoadFearGreed:
    def test_valid_fgi(
        self, tmp_path: Path, sample_fgi_df: pd.DataFrame
    ) -> None:
        _write_csv(sample_fgi_df, tmp_path, "fear_greed.csv")
        loader = RawDataLoader(data_dir=tmp_path)
        df = loader.load_fear_greed()

        assert "fear_greed_value" in df.columns
        assert (df["fear_greed_value"] >= 0).all()
        assert (df["fear_greed_value"] <= 100).all()

    def test_fgi_clamped_to_100(
        self, tmp_path: Path
    ) -> None:
        df = pd.DataFrame({
            "timestamp": pd.date_range(
                "2024-01-01", periods=2, freq="D", tz="UTC"
            ),
            "fear_greed_value": [150, -10],
        })
        _write_csv(df, tmp_path, "fear_greed.csv")
        loader = RawDataLoader(data_dir=tmp_path)
        result = loader.load_fear_greed()
        assert result.iloc[0]["fear_greed_value"] == 100.0
        assert result.iloc[1]["fear_greed_value"] == 0.0


# ── Test: Liquidation data loading ───────────────────────────────


class TestLoadLiquidation:
    def test_valid_liquidation(
        self, tmp_path: Path, sample_liquidation_df: pd.DataFrame
    ) -> None:
        _write_csv(
            sample_liquidation_df, tmp_path, "liquidation_data.csv"
        )
        loader = RawDataLoader(data_dir=tmp_path)
        df = loader.load_liquidation_data()

        assert "long_liquidations" in df.columns
        assert "short_liquidations" in df.columns
        assert (df["long_liquidations"] >= 0).all()


# ── Test: load_all ───────────────────────────────────────────────


class TestLoadAll:
    def test_load_all_with_partial_data(
        self,
        tmp_path: Path,
        sample_ohlcv_df: pd.DataFrame,
        sample_funding_df: pd.DataFrame,
    ) -> None:
        """load_all should skip missing files gracefully."""
        _write_csv(sample_ohlcv_df, tmp_path, "btc_ohlcv.csv")
        _write_csv(sample_funding_df, tmp_path, "funding_rates.csv")
        loader = RawDataLoader(data_dir=tmp_path)
        datasets = loader.load_all()

        assert "ohlcv" in datasets
        assert "funding_rates" in datasets
        assert "open_interest" not in datasets  # file missing
        assert "fear_greed" not in datasets

    def test_load_all_complete(
        self,
        tmp_path: Path,
        sample_ohlcv_df: pd.DataFrame,
        sample_funding_df: pd.DataFrame,
        sample_oi_df: pd.DataFrame,
        sample_fgi_df: pd.DataFrame,
        sample_liquidation_df: pd.DataFrame,
    ) -> None:
        _write_csv(sample_ohlcv_df, tmp_path, "btc_ohlcv.csv")
        _write_csv(sample_funding_df, tmp_path, "funding_rates.csv")
        _write_csv(sample_oi_df, tmp_path, "open_interest.csv")
        _write_csv(sample_fgi_df, tmp_path, "fear_greed.csv")
        _write_csv(
            sample_liquidation_df, tmp_path, "liquidation_data.csv"
        )
        loader = RawDataLoader(data_dir=tmp_path)
        datasets = loader.load_all()

        assert len(datasets) == 5
        for name, df in datasets.items():
            assert isinstance(df.index, pd.DatetimeIndex), (
                f"{name} must have DatetimeIndex"
            )
            assert str(df.index.tz) == "UTC", (
                f"{name} must be UTC"
            )


# ── Test: UTC enforcement ────────────────────────────────────────


class TestUTCEnforcement:
    def test_naive_timestamps_get_utc(
        self, tmp_path: Path
    ) -> None:
        """Naive (no timezone) timestamps are converted to UTC."""
        df = pd.DataFrame({
            "timestamp": pd.date_range(
                "2024-01-01", periods=3, freq="h"
            ),  # naive
            "open": [100.0, 101.0, 102.0],
            "high": [105.0, 106.0, 107.0],
            "low": [95.0, 96.0, 97.0],
            "close": [101.0, 102.0, 103.0],
            "volume": [1000, 2000, 3000],
        })
        _write_csv(df, tmp_path, "btc_ohlcv.csv")
        loader = RawDataLoader(data_dir=tmp_path)
        result = loader.load_ohlcv()
        assert str(result.index.tz) == "UTC"
