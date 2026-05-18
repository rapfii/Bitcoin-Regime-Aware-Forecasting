"""Triple Barrier Method (TBM) labeling for financial ML.

Implements the TBM from Advances in Financial ML (de Prado, 2018).
Each observation gets a label based on which of three barriers
is hit first:
    - Upper barrier (take profit) → label +1
    - Lower barrier (stop loss)   → label -1
    - Vertical barrier (max hold) → label = sign of return at expiry

This avoids the fixed-horizon labeling bias and produces labels
that reflect actual trading outcomes.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

EPSILON = 1e-8


@dataclass
class BarrierConfig:
    """Configuration for triple barrier parameters.

    Attributes:
        profit_taking_multiplier: Upper barrier as multiple of
            daily volatility. E.g., 2.0 means TP = 2 * daily_vol.
        stop_loss_multiplier: Lower barrier as multiple of
            daily volatility. E.g., 2.0 means SL = 2 * daily_vol.
        max_holding_period: Maximum candles before vertical barrier
            forces a label (e.g., 24 for 1 day at 1H frequency).
        vol_lookback: Number of periods for volatility estimation.
    """

    profit_taking_multiplier: float = 2.0
    stop_loss_multiplier: float = 2.0
    max_holding_period: int = 24
    vol_lookback: int = 24


class TripleBarrierLabeler:
    """Labels time series events using Triple Barrier Method.

    For each event timestamp, defines upper/lower/vertical barriers
    and determines which is touched first. The resulting label
    encodes the trading outcome for that entry point.

    Args:
        config: BarrierConfig with barrier parameters.
    """

    def __init__(
        self,
        config: BarrierConfig | None = None,
    ) -> None:
        self.config = config or BarrierConfig()

    def estimate_daily_volatility(
        self,
        close: pd.Series,
        lookback: int | None = None,
    ) -> pd.Series:
        """Estimate rolling daily volatility from log returns.

        Args:
            close: Close price series.
            lookback: Rolling window for volatility estimation.

        Returns:
            Rolling standard deviation of log returns.
        """
        lb = lookback or self.config.vol_lookback
        log_ret = np.log(close / close.shift(1))
        return log_ret.rolling(lb, min_periods=max(1, lb // 2)).std()

    def apply_barriers(
        self,
        close: pd.Series,
        events: pd.DatetimeIndex | None = None,
        daily_vol: pd.Series | None = None,
    ) -> pd.DataFrame:
        """Apply triple barriers to each event timestamp.

        Args:
            close: Full close price series with DatetimeIndex.
            events: Timestamps where barriers are initiated.
                Defaults to all timestamps in close.
            daily_vol: Pre-computed daily volatility. If None,
                estimated from close.

        Returns:
            DataFrame with columns:
                - t_start: event timestamp
                - t_end: timestamp when a barrier was hit
                - ret: return at barrier touch
                - label: +1 (profit), -1 (loss), 0 (neutral)
                - barrier_type: 'upper', 'lower', or 'vertical'
        """
        if events is None:
            events = close.index

        if daily_vol is None:
            daily_vol = self.estimate_daily_volatility(close)

        cfg = self.config
        results: list[dict[str, object]] = []

        for t_start in events:
            if t_start not in close.index:
                continue

            vol = daily_vol.get(t_start, np.nan)
            if pd.isna(vol) or vol < EPSILON:
                continue

            upper = close[t_start] * (
                1 + cfg.profit_taking_multiplier * vol
            )
            lower = close[t_start] * (
                1 - cfg.stop_loss_multiplier * vol
            )

            # Get future prices within max holding period
            loc = close.index.get_loc(t_start)
            end_loc = min(
                loc + cfg.max_holding_period + 1, len(close)
            )
            future = close.iloc[loc + 1: end_loc]

            if len(future) == 0:
                continue

            # Find first barrier touch
            barrier_type = "vertical"
            t_end = future.index[-1]

            upper_touches = future[future >= upper]
            lower_touches = future[future <= lower]

            first_upper = (
                upper_touches.index[0]
                if len(upper_touches) > 0
                else pd.NaT
            )
            first_lower = (
                lower_touches.index[0]
                if len(lower_touches) > 0
                else pd.NaT
            )

            if pd.notna(first_upper) and pd.notna(first_lower):
                if first_upper <= first_lower:
                    t_end = first_upper
                    barrier_type = "upper"
                else:
                    t_end = first_lower
                    barrier_type = "lower"
            elif pd.notna(first_upper):
                t_end = first_upper
                barrier_type = "upper"
            elif pd.notna(first_lower):
                t_end = first_lower
                barrier_type = "lower"

            # Compute return
            ret = (close[t_end] - close[t_start]) / (
                close[t_start] + EPSILON
            )

            # Assign label
            if barrier_type == "upper":
                label = 1
            elif barrier_type == "lower":
                label = -1
            else:
                label = int(np.sign(ret)) if abs(ret) > EPSILON else 0

            results.append({
                "t_start": t_start,
                "t_end": t_end,
                "ret": ret,
                "label": label,
                "barrier_type": barrier_type,
            })

        df = pd.DataFrame(results)
        if len(df) > 0:
            df["t_start"] = pd.to_datetime(df["t_start"], utc=True)
            df["t_end"] = pd.to_datetime(df["t_end"], utc=True)

        logger.info(
            "TBM labeled %d events. Distribution: %s",
            len(df),
            dict(df["label"].value_counts()) if len(df) > 0 else {},
        )
        return df

    def get_sample_weights(
        self,
        labeled: pd.DataFrame,
    ) -> pd.Series:
        """Compute sample uniqueness weights to handle concurrency.

        Events with overlapping holding periods are less unique.
        This computes the average uniqueness of each sample
        based on the concurrency of events at each timestamp.

        Args:
            labeled: Output of apply_barriers().

        Returns:
            Series of weights indexed by t_start.
        """
        if len(labeled) == 0:
            return pd.Series(dtype=np.float64)

        # Build concurrency matrix
        t_starts = pd.to_datetime(labeled["t_start"])
        t_ends = pd.to_datetime(labeled["t_end"])

        # Count overlapping events at each point
        all_times = pd.DatetimeIndex(
            sorted(set(t_starts) | set(t_ends))
        )
        concurrency = pd.Series(0, index=all_times)

        for start, end in zip(t_starts, t_ends, strict=True):
            mask = (concurrency.index >= start) & (
                concurrency.index <= end
            )
            concurrency[mask] += 1

        # Average uniqueness per sample
        weights = []
        for start, end in zip(t_starts, t_ends, strict=True):
            mask = (concurrency.index >= start) & (
                concurrency.index <= end
            )
            overlap = concurrency[mask]
            avg_uniqueness = float(
                (1.0 / overlap).mean()
            ) if len(overlap) > 0 else 1.0
            weights.append(avg_uniqueness)

        return pd.Series(
            weights,
            index=t_starts,
            name="sample_weight",
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # Smoke test
    rng = np.random.default_rng(42)
    idx = pd.date_range("2024-01-01", periods=500, freq="h", tz="UTC")
    close = pd.Series(
        42000.0 + rng.standard_normal(500).cumsum() * 100,
        index=idx,
    )
    labeler = TripleBarrierLabeler()
    result = labeler.apply_barriers(close)
    print(f"Labeled {len(result)} events")
    print(f"Label distribution:\n{result['label'].value_counts()}")
    weights = labeler.get_sample_weights(result)
    print(f"Weight stats:\n{weights.describe()}")
