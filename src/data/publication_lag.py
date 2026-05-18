"""Publication lag handler for temporal leakage prevention.

Each data source has a different publication schedule and delay.
This module encodes those rules to ensure that features at time t
use only information available strictly before candle t closes.

Key rules:
    - OHLCV: candle data available after candle close (no extra lag)
    - Funding rates: settle every 8H at 00:00/08:00/16:00 UTC
    - Open interest: ~5-15 min reporting delay
    - Fear & Greed: published daily, represents sentiment up to
      previous midnight — must use merge_asof(direction='backward')
    - Liquidation data: near real-time, ~1 min delay

CRITICAL: Fear & Greed is NEVER aligned via shift(1). The daily
publication cadence with intraday OHLCV requires merge_asof with
direction='backward' to correctly assign the most recent known
value without leaking future sentiment data.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LagRule:
    """Defines the publication lag for a data source.

    Attributes:
        source_name: Identifier for the data source.
        lag_minutes: Conservative estimate of publication delay
            in minutes. Applied as a forward shift on the source
            timeline (making data available later than recorded).
        use_merge_asof: If True, alignment must use merge_asof
            with direction='backward' instead of simple shifting.
            Required for sources with different frequency than
            the master timeline (e.g., daily FGI → hourly OHLCV).
        description: Human-readable explanation of the lag logic.
    """

    source_name: str
    lag_minutes: int
    use_merge_asof: bool
    description: str


# ── Lag rule registry ────────────────────────────────────────────
LAG_RULES: dict[str, LagRule] = {
    "ohlcv": LagRule(
        source_name="ohlcv",
        lag_minutes=0,
        use_merge_asof=False,
        description=(
            "OHLCV candle is finalized at close time. "
            "Using open_time as index means the candle's data "
            "is only 'known' after the candle closes (1H later)."
        ),
    ),
    "funding_rates": LagRule(
        source_name="funding_rates",
        lag_minutes=0,
        use_merge_asof=True,
        description=(
            "Funding settles every 8H (00/08/16 UTC). Rate is "
            "determined and published at settlement. We use "
            "merge_asof(backward) to assign the most recent "
            "settled rate to each hourly candle."
        ),
    ),
    "open_interest": LagRule(
        source_name="open_interest",
        lag_minutes=15,
        use_merge_asof=True,
        description=(
            "Aggregate OI is reported with ~5-15 min delay. "
            "We add 15 min conservative lag and use merge_asof."
        ),
    ),
    "fear_greed": LagRule(
        source_name="fear_greed",
        lag_minutes=0,
        use_merge_asof=True,
        description=(
            "FGI publishes daily representing previous day's "
            "sentiment. merge_asof(backward) assigns the last "
            "known FGI value. NEVER use shift(1) for this — "
            "it is invalid for cross-frequency alignment."
        ),
    ),
    "liquidation_data": LagRule(
        source_name="liquidation_data",
        lag_minutes=1,
        use_merge_asof=True,
        description=(
            "Taker volume data has near-real-time availability "
            "with ~1 min reporting delay. merge_asof(backward) "
            "ensures we only use already-reported values."
        ),
    ),
}


class PublicationLagHandler:
    """Applies publication lag rules to prevent temporal leakage.

    For each data source, the handler:
    1. Applies a conservative time offset (lag_minutes) to shift
       the effective availability forward in time
    2. Marks whether merge_asof alignment is required

    This ensures that when feature X is computed for candle at
    time t, only data genuinely available before time t is used.
    """

    def __init__(
        self,
        lag_rules: dict[str, LagRule] | None = None,
    ) -> None:
        self.lag_rules = lag_rules or LAG_RULES

    def get_rule(self, source_name: str) -> LagRule:
        """Retrieve the lag rule for a given data source.

        Args:
            source_name: Key identifying the data source.

        Returns:
            The corresponding LagRule.

        Raises:
            KeyError: If no rule is defined for the source.
        """
        if source_name not in self.lag_rules:
            raise KeyError(
                f"No lag rule defined for source: {source_name}. "
                f"Available: {list(self.lag_rules.keys())}"
            )
        return self.lag_rules[source_name]

    def apply_lag(
        self,
        df: pd.DataFrame,
        source_name: str,
    ) -> pd.DataFrame:
        """Apply publication lag to a data source.

        Shifts the index forward by lag_minutes to simulate the
        delay between data generation and availability.

        Args:
            df: DataFrame with UTC DatetimeIndex.
            source_name: Key identifying the data source.

        Returns:
            DataFrame with adjusted timestamps. The original data
            is unchanged; only the index is shifted forward.
        """
        rule = self.get_rule(source_name)

        # Validate UTC index
        if not hasattr(df.index, "tz") or df.index.tz is None:
            raise ValueError(
                f"DataFrame for {source_name} must have a "
                "UTC-aware DatetimeIndex."
            )

        if rule.lag_minutes == 0:
            logger.debug(
                "No lag applied to %s (lag=0 min).", source_name
            )
            return df.copy()

        offset = pd.Timedelta(minutes=rule.lag_minutes)
        result = df.copy()
        result.index = result.index + offset
        logger.info(
            "Applied %d min lag to %s (%d rows).",
            rule.lag_minutes, source_name, len(result),
        )
        return result

    def requires_merge_asof(self, source_name: str) -> bool:
        """Check if a source requires merge_asof alignment.

        Args:
            source_name: Key identifying the data source.

        Returns:
            True if the source must be aligned via merge_asof
            with direction='backward'.
        """
        return self.get_rule(source_name).use_merge_asof

    def apply_all_lags(
        self,
        datasets: dict[str, pd.DataFrame],
    ) -> dict[str, pd.DataFrame]:
        """Apply lag rules to all provided datasets.

        Args:
            datasets: Mapping of source_name -> DataFrame.

        Returns:
            New dictionary with lag-adjusted DataFrames.
        """
        result: dict[str, pd.DataFrame] = {}
        for source_name, df in datasets.items():
            if source_name in self.lag_rules:
                result[source_name] = self.apply_lag(df, source_name)
            else:
                logger.warning(
                    "No lag rule for %s; passing through unchanged.",
                    source_name,
                )
                result[source_name] = df.copy()
        return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    handler = PublicationLagHandler()
    print("Publication Lag Rules:")
    print("-" * 60)
    for name, rule in handler.lag_rules.items():
        print(f"  {name}:")
        print(f"    lag={rule.lag_minutes} min, "
              f"merge_asof={rule.use_merge_asof}")
        print(f"    {rule.description}")
        print()
