"""Stationary feature transformations for financial time series.

Provides transformations that convert raw price/volume data into
stationary, scale-invariant features suitable for ML models across
different market regimes and price levels.

Key principle: NEVER use raw absolute values (e.g., EMA_200 = 45000).
Always use relative ratios, percentage changes, or z-scores that
remain meaningful regardless of the current price level.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

EPSILON = 1e-8  # Protects against division by zero


def fractional_differentiation(
    series: pd.Series,
    d: float = 0.4,
    threshold: float = 1e-4,
) -> pd.Series:
    """Apply fractional differentiation to achieve stationarity.

    Fractional differencing preserves memory (unlike full diff)
    while achieving stationarity. The order d is typically chosen
    via ADF test to find the minimum d that makes the series
    stationary.

    Args:
        series: Input time series.
        d: Fractional differencing order (0 < d < 1).
            d=0 → no differencing, d=1 → full differencing.
        threshold: Minimum weight magnitude to include in the
            convolution. Controls the effective window size.

    Returns:
        Fractionally differenced series.
    """
    weights = _get_frac_diff_weights(d, threshold, len(series))
    n_weights = len(weights)

    result = pd.Series(index=series.index, dtype=np.float64)
    for i in range(n_weights - 1, len(series)):
        window = series.iloc[i - n_weights + 1: i + 1].values
        result.iloc[i] = np.dot(weights[::-1], window)

    return result


def _get_frac_diff_weights(
    d: float,
    threshold: float,
    max_size: int,
) -> np.ndarray:
    """Compute fractional differencing weights.

    Weights follow: w_k = -w_{k-1} * (d - k + 1) / k

    Args:
        d: Fractional differencing order.
        threshold: Minimum absolute weight to include.
        max_size: Maximum number of weights.

    Returns:
        Array of weights.
    """
    weights: list[float] = [1.0]
    for k in range(1, max_size):
        w = -weights[-1] * (d - k + 1) / k
        if abs(w) < threshold:
            break
        weights.append(w)
    return np.array(weights, dtype=np.float64)


def log_returns(series: pd.Series) -> pd.Series:
    """Compute log returns: ln(p_t / p_{t-1}).

    Log returns are additive over time and approximately normally
    distributed, making them suitable for statistical modeling.

    Args:
        series: Price series.

    Returns:
        Log return series (first value is NaN).
    """
    return np.log(series / series.shift(1))


def rolling_zscore(
    series: pd.Series,
    window: int = 168,
    min_periods: int = 24,
) -> pd.Series:
    """Compute rolling z-score for mean-reversion detection.

    z = (x - rolling_mean) / (rolling_std + epsilon)

    Args:
        series: Input series.
        window: Rolling window size.
        min_periods: Minimum observations required.

    Returns:
        Rolling z-score series.
    """
    rolling_mean = series.rolling(window, min_periods=min_periods).mean()
    rolling_std = series.rolling(window, min_periods=min_periods).std()
    return (series - rolling_mean) / (rolling_std + EPSILON)


def percentile_rank(
    series: pd.Series,
    window: int = 168,
    min_periods: int = 24,
) -> pd.Series:
    """Compute rolling percentile rank (0 to 1).

    Scale-invariant measure of where current value sits relative
    to its recent distribution.

    Args:
        series: Input series.
        window: Rolling window size.
        min_periods: Minimum observations required.

    Returns:
        Percentile rank series (0 to 1).
    """
    def _rank_fn(x: np.ndarray) -> float:
        if len(x) < min_periods:
            return np.nan
        return float(np.sum(x[-1] >= x[:-1]) / (len(x) - 1))

    return series.rolling(window, min_periods=min_periods).apply(
        _rank_fn, raw=True
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # Smoke test with random walk
    rng = np.random.default_rng(42)
    prices = pd.Series(
        100.0 + rng.standard_normal(500).cumsum(),
        name="close",
    )
    print(f"log_returns: {log_returns(prices).dropna().describe()}")
    print(f"rolling_zscore: {rolling_zscore(prices).dropna().describe()}")
    frac = fractional_differentiation(prices, d=0.4)
    print(f"frac_diff(d=0.4): {frac.dropna().describe()}")
