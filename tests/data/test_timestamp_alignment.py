"""Unit tests for src.data.timestamp_alignment.TimestampAligner.

Coverage targets:
    - Master timeline creation from OHLCV
    - Single source alignment via merge_asof(backward)
    - Multi-source alignment
    - No future data leakage (temporal ordering)
    - Handling of empty/missing sources
    - Validation assertions
    - Full pipeline run with fixture data
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.data_loader import RawDataLoader
from src.data.publication_lag import PublicationLagHandler
from src.data.timestamp_alignment import TimestampAligner

# ── Helpers ──────────────────────────────────────────────────────


def _make_utc_df(
    start: str,
    periods: int,
    freq: str,
    columns: dict[str, list[float]],
) -> pd.DataFrame:
    """Create a DataFrame with UTC DatetimeIndex."""
    idx = pd.date_range(start, periods=periods, freq=freq, tz="UTC")
    df = pd.DataFrame(columns, index=idx)
    df.index.name = "timestamp"
    return df


def _write_csv(
    df: pd.DataFrame,
    directory: Path,
    filename: str,
) -> None:
    """Write a DataFrame to CSV."""
    path = directory / filename
    # Reset index so timestamp becomes a column
    df_out = df.reset_index()
    df_out.to_csv(path, index=False)


# ── Test: Master timeline ────────────────────────────────────────


class TestMasterTimeline:
    def test_creates_from_ohlcv(self) -> None:
        ohlcv = _make_utc_df(
            "2024-01-01", 24, "h",
            {
                "open": list(range(24)),
                "high": list(range(1, 25)),
                "low": list(range(24)),
                "close": list(range(24)),
                "volume": list(range(24)),
            },
        )
        aligner = TimestampAligner.__new__(TimestampAligner)
        aligner.loader = None  # type: ignore[assignment]
        aligner.lag_handler = PublicationLagHandler()
        aligner.output_dir = Path(".")

        master = aligner.create_master_timeline(ohlcv)
        assert len(master) == 24
        assert master.index.is_monotonic_increasing

    def test_too_few_rows_raises(self) -> None:
        ohlcv = _make_utc_df(
            "2024-01-01", 1, "h",
            {
                "open": [100.0],
                "high": [105.0],
                "low": [95.0],
                "close": [101.0],
                "volume": [1000.0],
            },
        )
        aligner = TimestampAligner.__new__(TimestampAligner)
        aligner.loader = None  # type: ignore[assignment]
        aligner.lag_handler = PublicationLagHandler()
        aligner.output_dir = Path(".")

        with pytest.raises(ValueError, match="at least 2 rows"):
            aligner.create_master_timeline(ohlcv)

    def test_non_utc_raises(self) -> None:
        idx = pd.date_range("2024-01-01", periods=3, freq="h")
        ohlcv = pd.DataFrame(
            {"close": [100.0, 101.0, 102.0]}, index=idx
        )
        aligner = TimestampAligner.__new__(TimestampAligner)
        aligner.loader = None  # type: ignore[assignment]
        aligner.lag_handler = PublicationLagHandler()
        aligner.output_dir = Path(".")

        with pytest.raises(ValueError, match="UTC-aware"):
            aligner.create_master_timeline(ohlcv)


# ── Test: Single source alignment ────────────────────────────────


class TestAlignSource:
    def test_backward_merge_asof(self) -> None:
        """merge_asof(backward) picks most recent source <= master."""
        master = _make_utc_df(
            "2024-01-01", 6, "h",
            {
                "open": [100.0] * 6,
                "close": [101.0] * 6,
            },
        )
        # Funding settles every 8h → only 1 data point in range
        source = _make_utc_df(
            "2024-01-01", 1, "8h",
            {"funding_rate": [0.001]},
        )
        aligner = TimestampAligner.__new__(TimestampAligner)
        aligner.loader = None  # type: ignore[assignment]
        aligner.lag_handler = PublicationLagHandler()
        aligner.output_dir = Path(".")

        result = aligner.align_source(
            master, source, ["funding_rate"]
        )

        # First row should get the value (same timestamp)
        assert result.iloc[0]["funding_rate"] == 0.001
        # All subsequent rows should also get 0.001
        # (backward fill from t=0)
        assert (result["funding_rate"].dropna() == 0.001).all()

    def test_no_future_leakage(self) -> None:
        """Source data after master timestamp must NOT appear."""
        master = _make_utc_df(
            "2024-01-01 00:00", 3, "h",
            {"close": [100.0, 101.0, 102.0]},
        )
        # Source data at 04:00 — after all master timestamps
        source = _make_utc_df(
            "2024-01-01 04:00", 1, "h",
            {"funding_rate": [0.999]},
        )
        aligner = TimestampAligner.__new__(TimestampAligner)
        aligner.loader = None  # type: ignore[assignment]
        aligner.lag_handler = PublicationLagHandler()
        aligner.output_dir = Path(".")

        result = aligner.align_source(
            master, source, ["funding_rate"]
        )

        # No master timestamp should have the future value
        assert result["funding_rate"].isna().all()

    def test_daily_to_hourly_alignment(self) -> None:
        """Daily FGI aligned to hourly OHLCV via backward merge."""
        master = _make_utc_df(
            "2024-01-01", 48, "h",
            {"close": [100.0] * 48},
        )
        # Daily FGI: Jan 1 = 25, Jan 2 = 50
        source = _make_utc_df(
            "2024-01-01", 2, "D",
            {"fear_greed_value": [25.0, 50.0]},
        )
        aligner = TimestampAligner.__new__(TimestampAligner)
        aligner.loader = None  # type: ignore[assignment]
        aligner.lag_handler = PublicationLagHandler()
        aligner.output_dir = Path(".")

        result = aligner.align_source(
            master, source, ["fear_greed_value"]
        )

        # Hours 0-23 (Jan 1) should have FGI = 25
        jan1_values = result.iloc[:24]["fear_greed_value"]
        assert (jan1_values == 25.0).all()

        # Hours 24-47 (Jan 2) should have FGI = 50
        jan2_values = result.iloc[24:48]["fear_greed_value"]
        assert (jan2_values == 50.0).all()


# ── Test: Multi-source alignment ─────────────────────────────────


class TestAlignAll:
    def test_all_sources_merged(self) -> None:
        ohlcv = _make_utc_df(
            "2024-01-01", 24, "h",
            {
                "open": [100.0] * 24,
                "high": [105.0] * 24,
                "low": [95.0] * 24,
                "close": [101.0] * 24,
                "volume": [1000.0] * 24,
            },
        )
        funding = _make_utc_df(
            "2024-01-01", 3, "8h",
            {"funding_rate": [0.001, 0.002, -0.001]},
        )
        oi = _make_utc_df(
            "2024-01-01", 6, "4h",
            {"open_interest": [50000.0] * 6},
        )
        fgi = _make_utc_df(
            "2024-01-01", 1, "D",
            {"fear_greed_value": [42.0]},
        )
        liq = _make_utc_df(
            "2024-01-01", 24, "h",
            {
                "long_liquidations": [1000.0] * 24,
                "short_liquidations": [2000.0] * 24,
            },
        )

        datasets = {
            "ohlcv": ohlcv,
            "funding_rates": funding,
            "open_interest": oi,
            "fear_greed": fgi,
            "liquidation_data": liq,
        }

        aligner = TimestampAligner.__new__(TimestampAligner)
        aligner.loader = None  # type: ignore[assignment]
        aligner.lag_handler = PublicationLagHandler()
        aligner.output_dir = Path(".")

        result = aligner.align_all(datasets)

        # All expected columns present
        expected_cols = {
            "open", "high", "low", "close", "volume",
            "funding_rate", "open_interest",
            "fear_greed_value",
            "long_liquidations", "short_liquidations",
        }
        assert expected_cols.issubset(set(result.columns))
        assert len(result) == 24

    def test_missing_ohlcv_raises(self) -> None:
        aligner = TimestampAligner.__new__(TimestampAligner)
        aligner.loader = None  # type: ignore[assignment]
        aligner.lag_handler = PublicationLagHandler()
        aligner.output_dir = Path(".")

        with pytest.raises(KeyError, match="ohlcv"):
            aligner.align_all({"funding_rates": pd.DataFrame()})

    def test_missing_source_fills_nan(self) -> None:
        """Missing auxiliary sources are filled with NaN."""
        ohlcv = _make_utc_df(
            "2024-01-01", 3, "h",
            {
                "open": [100.0, 101.0, 102.0],
                "high": [105.0, 106.0, 107.0],
                "low": [95.0, 96.0, 97.0],
                "close": [101.0, 102.0, 103.0],
                "volume": [1000.0, 2000.0, 3000.0],
            },
        )
        aligner = TimestampAligner.__new__(TimestampAligner)
        aligner.loader = None  # type: ignore[assignment]
        aligner.lag_handler = PublicationLagHandler()
        aligner.output_dir = Path(".")

        result = aligner.align_all({"ohlcv": ohlcv})

        assert result["funding_rate"].isna().all()
        assert result["fear_greed_value"].isna().all()

    def test_empty_source_fills_nan(self) -> None:
        ohlcv = _make_utc_df(
            "2024-01-01", 3, "h",
            {
                "open": [100.0] * 3,
                "high": [105.0] * 3,
                "low": [95.0] * 3,
                "close": [101.0] * 3,
                "volume": [1000.0] * 3,
            },
        )
        empty_funding = _make_utc_df(
            "2024-01-01", 0, "8h",
            {"funding_rate": []},
        )
        aligner = TimestampAligner.__new__(TimestampAligner)
        aligner.loader = None  # type: ignore[assignment]
        aligner.lag_handler = PublicationLagHandler()
        aligner.output_dir = Path(".")

        result = aligner.align_all({
            "ohlcv": ohlcv,
            "funding_rates": empty_funding,
        })
        assert result["funding_rate"].isna().all()


# ── Test: Leakage validation ────────────────────────────────────


class TestLeakageValidation:
    def test_valid_aligned_passes(self) -> None:
        aligned = _make_utc_df(
            "2024-01-01", 10, "h",
            {"close": list(range(10))},
        )
        aligner = TimestampAligner.__new__(TimestampAligner)
        aligner.loader = None  # type: ignore[assignment]
        aligner.lag_handler = PublicationLagHandler()
        aligner.output_dir = Path(".")

        # Should not raise
        aligner.validate_no_leakage(aligned)

    def test_non_monotonic_fails(self) -> None:
        idx = pd.DatetimeIndex(
            [
                "2024-01-01 02:00",
                "2024-01-01 01:00",
                "2024-01-01 03:00",
            ],
            tz="UTC",
        )
        df = pd.DataFrame({"close": [1.0, 2.0, 3.0]}, index=idx)
        aligner = TimestampAligner.__new__(TimestampAligner)
        aligner.loader = None  # type: ignore[assignment]
        aligner.lag_handler = PublicationLagHandler()
        aligner.output_dir = Path(".")

        with pytest.raises(AssertionError):
            aligner.validate_no_leakage(df)


# ── Test: Full pipeline with file I/O ────────────────────────────


class TestFullPipeline:
    def test_run_produces_csv(
        self,
        tmp_path: Path,
        sample_ohlcv_df: pd.DataFrame,
        sample_funding_df: pd.DataFrame,
        sample_fgi_df: pd.DataFrame,
    ) -> None:
        """Full run() pipeline: load → align → save."""
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        processed_dir = tmp_path / "processed"

        _write_csv(sample_ohlcv_df.set_index("timestamp"), raw_dir, "btc_ohlcv.csv")
        _write_csv(
            sample_funding_df.set_index("timestamp"),
            raw_dir, "funding_rates.csv",
        )
        _write_csv(
            sample_fgi_df.set_index("timestamp"),
            raw_dir, "fear_greed.csv",
        )

        loader = RawDataLoader(data_dir=raw_dir)
        aligner = TimestampAligner(
            loader=loader,
            output_dir=processed_dir,
        )
        result = aligner.run()

        assert (processed_dir / "aligned_dataset.csv").exists()
        assert len(result) == 24
        assert "funding_rate" in result.columns
        assert "fear_greed_value" in result.columns
        assert result.index.is_monotonic_increasing

    def test_run_without_ohlcv_raises(
        self, tmp_path: Path
    ) -> None:
        """run() without OHLCV file raises FileNotFoundError."""
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()

        loader = RawDataLoader(data_dir=raw_dir)
        aligner = TimestampAligner(
            loader=loader,
            output_dir=tmp_path / "processed",
        )
        with pytest.raises(FileNotFoundError, match="OHLCV"):
            aligner.run()


# ── Test: Source with wrong columns ──────────────────────────────


class TestSourceWithWrongColumns:
    def test_source_missing_expected_columns_fills_nan(self) -> None:
        """Source DF present but lacks expected columns → NaN fill."""
        ohlcv = _make_utc_df(
            "2024-01-01", 3, "h",
            {
                "open": [100.0] * 3,
                "high": [105.0] * 3,
                "low": [95.0] * 3,
                "close": [101.0] * 3,
                "volume": [1000.0] * 3,
            },
        )
        # Source has wrong column names
        bad_source = _make_utc_df(
            "2024-01-01", 3, "8h",
            {"wrong_column": [0.001, 0.002, 0.003]},
        )
        aligner = TimestampAligner.__new__(TimestampAligner)
        aligner.loader = None  # type: ignore[assignment]
        aligner.lag_handler = PublicationLagHandler()
        aligner.output_dir = Path(".")

        result = aligner.align_all({
            "ohlcv": ohlcv,
            "funding_rates": bad_source,
        })
        assert result["funding_rate"].isna().all()

    def test_source_with_partial_columns(self) -> None:
        """Source has only some expected columns."""
        ohlcv = _make_utc_df(
            "2024-01-01", 3, "h",
            {
                "open": [100.0] * 3,
                "high": [105.0] * 3,
                "low": [95.0] * 3,
                "close": [101.0] * 3,
                "volume": [1000.0] * 3,
            },
        )
        # Liquidation source has only long_liquidations
        partial = _make_utc_df(
            "2024-01-01", 3, "h",
            {"long_liquidations": [1000.0, 2000.0, 3000.0]},
        )
        aligner = TimestampAligner.__new__(TimestampAligner)
        aligner.loader = None  # type: ignore[assignment]
        aligner.lag_handler = PublicationLagHandler()
        aligner.output_dir = Path(".")

        result = aligner.align_all({
            "ohlcv": ohlcv,
            "liquidation_data": partial,
        })
        # long_liquidations should be present and populated
        assert not result["long_liquidations"].isna().all()
        # short_liquidations should be NaN (missing from source)
        assert result["short_liquidations"].isna().all()

