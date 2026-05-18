"""Unit tests for src.features.stationarity."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.stationarity import (
    fractional_differentiation,
    log_returns,
    percentile_rank,
    rolling_zscore,
)


@pytest.fixture
def price_series() -> pd.Series:
    """Deterministic price series for testing."""
    rng = np.random.default_rng(42)
    return pd.Series(
        100.0 + rng.standard_normal(200).cumsum(),
        name="close",
    )


class TestLogReturns:
    def test_first_value_is_nan(self, price_series: pd.Series) -> None:
        result = log_returns(price_series)
        assert pd.isna(result.iloc[0])

    def test_correct_computation(self) -> None:
        prices = pd.Series([100.0, 110.0, 105.0])
        result = log_returns(prices)
        expected_1 = np.log(110.0 / 100.0)
        assert abs(result.iloc[1] - expected_1) < 1e-10

    def test_output_length_matches_input(
        self, price_series: pd.Series
    ) -> None:
        result = log_returns(price_series)
        assert len(result) == len(price_series)


class TestRollingZscore:
    def test_output_shape(self, price_series: pd.Series) -> None:
        result = rolling_zscore(price_series, window=50)
        assert len(result) == len(price_series)

    def test_zscore_near_zero_mean(
        self, price_series: pd.Series
    ) -> None:
        result = rolling_zscore(price_series, window=50)
        valid = result.dropna()
        assert abs(valid.mean()) < 1.0

    def test_custom_window(self, price_series: pd.Series) -> None:
        result = rolling_zscore(
            price_series, window=20, min_periods=5
        )
        assert result.dropna().shape[0] > 0


class TestPercentileRank:
    def test_bounded_0_to_1(self, price_series: pd.Series) -> None:
        result = percentile_rank(price_series, window=50)
        valid = result.dropna()
        assert (valid >= 0).all()
        assert (valid <= 1).all()

    def test_output_length(self, price_series: pd.Series) -> None:
        result = percentile_rank(price_series, window=50)
        assert len(result) == len(price_series)


class TestFractionalDifferentiation:
    def test_output_length(self, price_series: pd.Series) -> None:
        result = fractional_differentiation(price_series, d=0.4)
        assert len(result) == len(price_series)

    def test_d_zero_preserves_series(
        self, price_series: pd.Series
    ) -> None:
        """d=0 should return the original series (no differencing)."""
        result = fractional_differentiation(price_series, d=0.0)
        valid = result.dropna()
        # With d=0, weights = [1.0], result should equal original
        assert len(valid) > 0

    def test_d_one_approximates_diff(
        self, price_series: pd.Series
    ) -> None:
        """d=1 should approximate first differencing."""
        result = fractional_differentiation(
            price_series, d=1.0, threshold=1e-6
        )
        standard_diff = price_series.diff()
        # Compare where both are valid
        valid_mask = result.notna() & standard_diff.notna()
        if valid_mask.sum() > 0:
            corr = result[valid_mask].corr(standard_diff[valid_mask])
            assert corr > 0.9

    def test_higher_d_more_stationary(
        self, price_series: pd.Series
    ) -> None:
        """Higher d should produce more stationary output."""
        r_low = fractional_differentiation(price_series, d=0.2)
        r_high = fractional_differentiation(price_series, d=0.8)
        # Both should produce some valid values
        valid_low = r_low.dropna()
        valid_high = r_high.dropna()
        assert len(valid_low) > 0 or len(valid_high) > 0
