"""Feature engineering pipeline for regime-aware Bitcoin forecasting.

Generates stationary, scale-invariant features from the aligned
dataset. Every feature is a RELATIVE measure — no raw absolute
values are ever used as features.

Feature categories:
    1. Price structure (relative to moving averages)
    2. Volatility regime indicators
    3. Volume profile features
    4. Momentum oscillators (bounded/normalized)
    5. Market microstructure (funding, OI ratios)
    6. Sentiment features (FGI percentile rank)

CRITICAL RULE: All features must be computable from data available
BEFORE the target candle. The aligned dataset already enforces this
via merge_asof(backward) in Phase 1.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.stationarity import (
    fractional_differentiation,
    log_returns,
    percentile_rank,
    rolling_zscore,
)

logger = logging.getLogger(__name__)

EPSILON = 1e-8


class FeatureEngineer:
    """Generates stationary, scale-invariant features.

    All features are relative ratios, z-scores, or bounded
    oscillators. No raw absolute values are used.

    Args:
        input_path: Path to aligned_dataset.csv.
        output_path: Path to save the feature-enriched dataset.
    """

    def __init__(
        self,
        input_path: Path | None = None,
        output_path: Path | None = None,
    ) -> None:
        self.input_path = input_path or Path(
            "data/processed/aligned_dataset.csv"
        )
        self.output_path = output_path or Path(
            "data/processed/stationary_features.csv"
        )

    def load_aligned(self) -> pd.DataFrame:
        """Load the aligned dataset from Phase 1.

        Returns:
            DataFrame with UTC DatetimeIndex.
        """
        df = pd.read_csv(
            self.input_path,
            index_col="timestamp",
            parse_dates=True,
        )
        df.index = pd.to_datetime(df.index, utc=True)
        assert df.index.tz is not None, "Index must be UTC-aware"
        return df

    # ── Price structure features ─────────────────────────────────

    def price_structure_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Compute relative price position features.

        Features:
            - price_to_ema_{n}: close / EMA(n) — relative position
            - bollinger_pct: (close - BB_lower) / BB_width
            - high_low_range_pct: (high - low) / close

        All are scale-invariant ratios centered around 1.0.
        """
        close = df["close"]
        high = df["high"]
        low = df["low"]

        result = pd.DataFrame(index=df.index)

        # Relative price position vs EMAs
        for period in [21, 50, 200]:
            ema = close.ewm(span=period, adjust=False).mean()
            result[f"price_to_ema_{period}"] = close / (ema + EPSILON)

        # Bollinger Band percentage (bounded 0-1 under normal)
        sma_20 = close.rolling(20).mean()
        std_20 = close.rolling(20).std()
        bb_upper = sma_20 + 2 * std_20
        bb_lower = sma_20 - 2 * std_20
        bb_width = bb_upper - bb_lower
        result["bollinger_pct"] = (
            (close - bb_lower) / (bb_width + EPSILON)
        )

        # Intrabar range as percentage of close
        result["high_low_range_pct"] = (high - low) / (close + EPSILON)

        return result

    # ── Volatility features ──────────────────────────────────────

    def volatility_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Compute volatility regime indicators.

        Features:
            - log_return: ln(close_t / close_{t-1})
            - realized_vol_{n}: rolling std of log returns
            - vol_ratio: short-term vol / long-term vol
            - garman_klass_vol: intrabar volatility estimator
            - vol_zscore: z-score of current vol vs history
        """
        close = df["close"]
        high = df["high"]
        low = df["low"]
        open_price = df["open"]

        result = pd.DataFrame(index=df.index)

        # Log returns
        log_ret = log_returns(close)
        result["log_return"] = log_ret

        # Realized volatility at different horizons
        for period in [24, 72, 168]:
            rv = log_ret.rolling(period).std()
            result[f"realized_vol_{period}"] = rv

        # Volatility ratio: short/long regime shift detector
        result["vol_ratio"] = (
            result["realized_vol_24"]
            / (result["realized_vol_168"] + EPSILON)
        )

        # Garman-Klass volatility (more efficient than close-close)
        log_hl = np.log(high / (low + EPSILON))
        log_co = np.log(close / (open_price + EPSILON))
        gk = 0.5 * log_hl**2 - (2 * np.log(2) - 1) * log_co**2
        result["garman_klass_vol"] = gk.rolling(24).mean()

        # Vol z-score: is current vol unusual?
        result["vol_zscore"] = rolling_zscore(
            result["realized_vol_24"], window=168
        )

        return result

    # ── Volume features ──────────────────────────────────────────

    def volume_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Compute normalized volume features.

        Features:
            - volume_ratio_{n}: vol / rolling_mean(vol, n)
            - volume_zscore: z-score of volume
            - vwap_distance: (close - VWAP) / close
        """
        close = df["close"]
        volume = df["volume"]

        result = pd.DataFrame(index=df.index)

        # Volume relative to rolling average
        for period in [24, 168]:
            vol_ma = volume.rolling(period, min_periods=12).mean()
            result[f"volume_ratio_{period}"] = (
                volume / (vol_ma + EPSILON)
            )

        # Volume z-score
        result["volume_zscore"] = rolling_zscore(volume, window=168)

        # VWAP distance (relative)
        typical_price = (df["high"] + df["low"] + close) / 3
        cumvol = volume.rolling(24).sum()
        vwap = (
            (typical_price * volume).rolling(24).sum()
            / (cumvol + EPSILON)
        )
        result["vwap_distance"] = (close - vwap) / (close + EPSILON)

        return result

    # ── Momentum features ────────────────────────────────────────

    def momentum_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Compute bounded momentum oscillators.

        Features:
            - rsi_{n}: Relative Strength Index (0-100)
            - roc_{n}: Rate of Change (percentage)
            - macd_signal_dist: MACD histogram / close
        """
        close = df["close"]

        result = pd.DataFrame(index=df.index)

        # RSI (inherently bounded 0-100)
        for period in [14, 28]:
            delta = close.diff()
            gain = delta.clip(lower=0.0)
            loss = (-delta).clip(lower=0.0)
            avg_gain = gain.ewm(span=period, adjust=False).mean()
            avg_loss = loss.ewm(span=period, adjust=False).mean()
            rs = avg_gain / (avg_loss + EPSILON)
            result[f"rsi_{period}"] = 100 - (100 / (1 + rs))

        # Rate of Change (percentage, scale-invariant)
        for period in [12, 24, 72]:
            result[f"roc_{period}"] = close.pct_change(period)

        # MACD histogram normalized by price
        ema_12 = close.ewm(span=12, adjust=False).mean()
        ema_26 = close.ewm(span=26, adjust=False).mean()
        macd_line = ema_12 - ema_26
        signal_line = macd_line.ewm(span=9, adjust=False).mean()
        macd_hist = macd_line - signal_line
        result["macd_signal_dist"] = macd_hist / (close + EPSILON)

        return result

    # ── Microstructure features ──────────────────────────────────

    def microstructure_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Compute market microstructure features.

        Features:
            - funding_rate_zscore: z-score of funding rate
            - oi_change_pct: OI percentage change
            - oi_zscore: z-score of open interest
            - liq_ratio: long_liq / (total_liq + epsilon)
            - liq_imbalance_zscore: z-score of liq ratio
        """
        result = pd.DataFrame(index=df.index)

        # Funding rate z-score (already scale-invariant but
        # z-scoring captures regime context)
        if "funding_rate" in df.columns:
            result["funding_rate_zscore"] = rolling_zscore(
                df["funding_rate"], window=168
            )

        # Open interest — percentage change is scale-invariant
        if "open_interest" in df.columns:
            oi = df["open_interest"]
            result["oi_change_pct"] = oi.pct_change()
            result["oi_zscore"] = rolling_zscore(oi, window=168)

        # Liquidation imbalance ratio
        if all(
            c in df.columns
            for c in ["long_liquidations", "short_liquidations"]
        ):
            long_liq = df["long_liquidations"]
            short_liq = df["short_liquidations"]
            total_liq = long_liq + short_liq
            result["liq_ratio"] = long_liq / (total_liq + EPSILON)
            result["liq_imbalance_zscore"] = rolling_zscore(
                result["liq_ratio"], window=168
            )

        return result

    # ── Sentiment features ───────────────────────────────────────

    def sentiment_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Compute sentiment-derived features.

        Features:
            - fgi_zscore: z-score of Fear & Greed Index
            - fgi_percentile: rolling percentile rank of FGI
            - fgi_change: daily change in FGI value
        """
        result = pd.DataFrame(index=df.index)

        if "fear_greed_value" in df.columns:
            fgi = df["fear_greed_value"]
            result["fgi_zscore"] = rolling_zscore(fgi, window=168)
            result["fgi_percentile"] = percentile_rank(
                fgi, window=168
            )
            result["fgi_change"] = fgi.diff()

        return result

    # ── Pipeline orchestration ───────────────────────────────────

    def generate_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Run the full feature engineering pipeline.

        Args:
            df: Aligned dataset from Phase 1.

        Returns:
            DataFrame with all engineered features appended.
        """
        logger.info("Generating features from %d rows...", len(df))

        feature_groups = [
            ("price_structure", self.price_structure_features(df)),
            ("volatility", self.volatility_features(df)),
            ("volume", self.volume_features(df)),
            ("momentum", self.momentum_features(df)),
            ("microstructure", self.microstructure_features(df)),
            ("sentiment", self.sentiment_features(df)),
        ]

        # Concatenate all feature groups
        all_features = pd.concat(
            [group_df for _, group_df in feature_groups],
            axis=1,
        )

        # Replace infinities with NaN
        all_features = all_features.replace(
            [np.inf, -np.inf], np.nan
        )

        logger.info(
            "Generated %d features. NaN counts per feature:",
            len(all_features.columns),
        )
        for col in all_features.columns:
            n_null = int(all_features[col].isna().sum())
            if n_null > 0:
                logger.debug("  %s: %d NaNs", col, n_null)

        # Combine with original OHLCV
        result = pd.concat([df, all_features], axis=1)

        return result

    def run(self) -> pd.DataFrame:
        """Execute the full pipeline: load → engineer → save.

        Returns:
            Feature-enriched DataFrame.
        """
        df = self.load_aligned()
        result = self.generate_features(df)

        # Apply fractional differentiation to close price
        result["close_frac_diff"] = fractional_differentiation(
            df["close"], d=0.4
        )

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(self.output_path)
        logger.info(
            "Saved %d features to %s",
            len(result.columns), self.output_path,
        )
        return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    engineer = FeatureEngineer()
    result = engineer.run()
    print(f"Shape: {result.shape}")
    print(f"Feature columns: {list(result.columns)}")
    print(f"\nNull summary:\n{result.isnull().sum()}")
