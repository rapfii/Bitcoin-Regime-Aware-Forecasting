"""Unit tests for src.features.feature_engineering.FeatureEngineer."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.feature_engineering import FeatureEngineer


@pytest.fixture
def sample_aligned_df() -> pd.DataFrame:
    """Minimal aligned dataset for feature testing."""
    n = 250  # Enough for rolling windows
    rng = np.random.default_rng(42)
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    close = 42000.0 + rng.standard_normal(n).cumsum() * 100
    return pd.DataFrame(
        {
            "open": close - rng.uniform(10, 50, n),
            "high": close + rng.uniform(50, 200, n),
            "low": close - rng.uniform(50, 200, n),
            "close": close,
            "volume": rng.uniform(100, 5000, n),
            "funding_rate": rng.uniform(-0.001, 0.001, n),
            "open_interest": rng.uniform(50000, 100000, n),
            "fear_greed_value": rng.uniform(10, 90, n),
            "long_liquidations": rng.uniform(1000, 50000, n),
            "short_liquidations": rng.uniform(1000, 50000, n),
        },
        index=idx,
    )


class TestPriceStructureFeatures:
    def test_ema_ratios_near_one(
        self, sample_aligned_df: pd.DataFrame
    ) -> None:
        fe = FeatureEngineer()
        result = fe.price_structure_features(sample_aligned_df)
        # EMA ratios should be close to 1.0
        for col in ["price_to_ema_21", "price_to_ema_50"]:
            valid = result[col].dropna()
            assert abs(valid.mean() - 1.0) < 0.1

    def test_bollinger_bounded(
        self, sample_aligned_df: pd.DataFrame
    ) -> None:
        fe = FeatureEngineer()
        result = fe.price_structure_features(sample_aligned_df)
        valid = result["bollinger_pct"].dropna()
        # Should mostly be between 0 and 1
        assert valid.between(-0.5, 1.5).mean() > 0.8

    def test_no_raw_prices(
        self, sample_aligned_df: pd.DataFrame
    ) -> None:
        """Verify no column contains raw price-scale values."""
        fe = FeatureEngineer()
        result = fe.price_structure_features(sample_aligned_df)
        for col in result.columns:
            valid = result[col].dropna()
            if len(valid) > 0:
                # No feature should be in the 40000+ range
                assert valid.abs().max() < 10000, (
                    f"{col} contains raw-scale values"
                )


class TestVolatilityFeatures:
    def test_log_return_present(
        self, sample_aligned_df: pd.DataFrame
    ) -> None:
        fe = FeatureEngineer()
        result = fe.volatility_features(sample_aligned_df)
        assert "log_return" in result.columns

    def test_vol_ratio_positive(
        self, sample_aligned_df: pd.DataFrame
    ) -> None:
        fe = FeatureEngineer()
        result = fe.volatility_features(sample_aligned_df)
        valid = result["vol_ratio"].dropna()
        assert (valid >= 0).all()

    def test_garman_klass_computed(
        self, sample_aligned_df: pd.DataFrame
    ) -> None:
        fe = FeatureEngineer()
        result = fe.volatility_features(sample_aligned_df)
        assert "garman_klass_vol" in result.columns
        assert result["garman_klass_vol"].dropna().shape[0] > 0


class TestVolumeFeatures:
    def test_volume_ratio_around_one(
        self, sample_aligned_df: pd.DataFrame
    ) -> None:
        fe = FeatureEngineer()
        result = fe.volume_features(sample_aligned_df)
        valid = result["volume_ratio_24"].dropna()
        assert abs(valid.mean() - 1.0) < 0.5

    def test_vwap_distance_small(
        self, sample_aligned_df: pd.DataFrame
    ) -> None:
        fe = FeatureEngineer()
        result = fe.volume_features(sample_aligned_df)
        valid = result["vwap_distance"].dropna()
        assert valid.abs().max() < 1.0


class TestMomentumFeatures:
    def test_rsi_bounded(
        self, sample_aligned_df: pd.DataFrame
    ) -> None:
        fe = FeatureEngineer()
        result = fe.momentum_features(sample_aligned_df)
        valid = result["rsi_14"].dropna()
        assert (valid >= 0).all()
        assert (valid <= 100).all()

    def test_roc_present(
        self, sample_aligned_df: pd.DataFrame
    ) -> None:
        fe = FeatureEngineer()
        result = fe.momentum_features(sample_aligned_df)
        assert "roc_12" in result.columns
        assert "roc_24" in result.columns


class TestMicrostructureFeatures:
    def test_liq_ratio_bounded(
        self, sample_aligned_df: pd.DataFrame
    ) -> None:
        fe = FeatureEngineer()
        result = fe.microstructure_features(sample_aligned_df)
        valid = result["liq_ratio"].dropna()
        assert (valid >= 0).all()
        assert (valid <= 1).all()

    def test_missing_columns_handled(self) -> None:
        """Features gracefully handle missing optional columns."""
        idx = pd.date_range(
            "2024-01-01", periods=50, freq="h", tz="UTC"
        )
        df = pd.DataFrame(
            {"close": np.ones(50) * 100}, index=idx
        )
        fe = FeatureEngineer()
        result = fe.microstructure_features(df)
        assert len(result.columns) == 0


class TestSentimentFeatures:
    def test_fgi_features_computed(
        self, sample_aligned_df: pd.DataFrame
    ) -> None:
        fe = FeatureEngineer()
        result = fe.sentiment_features(sample_aligned_df)
        assert "fgi_zscore" in result.columns
        assert "fgi_percentile" in result.columns


class TestFullPipeline:
    def test_generate_features_shape(
        self, sample_aligned_df: pd.DataFrame
    ) -> None:
        fe = FeatureEngineer()
        result = fe.generate_features(sample_aligned_df)
        # Should have original columns + all features
        assert result.shape[1] > sample_aligned_df.shape[1]
        assert result.shape[0] == sample_aligned_df.shape[0]

    def test_no_infinities(
        self, sample_aligned_df: pd.DataFrame
    ) -> None:
        fe = FeatureEngineer()
        result = fe.generate_features(sample_aligned_df)
        for col in result.select_dtypes(include=[np.number]).columns:
            assert not np.isinf(result[col]).any(), (
                f"Infinity found in {col}"
            )

    def test_run_saves_csv(
        self, sample_aligned_df: pd.DataFrame, tmp_path: Path
    ) -> None:
        input_csv = tmp_path / "aligned.csv"
        output_csv = tmp_path / "features.csv"
        df_save = sample_aligned_df.copy()
        df_save.index.name = "timestamp"
        df_save.to_csv(input_csv)

        fe = FeatureEngineer(
            input_path=input_csv, output_path=output_csv
        )
        result = fe.run()
        assert output_csv.exists()
        assert "close_frac_diff" in result.columns
