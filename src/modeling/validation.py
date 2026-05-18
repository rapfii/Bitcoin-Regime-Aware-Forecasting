"""Purged and embargoed walk-forward cross-validation.

Implements time-series cross-validation that prevents data leakage
through:
    1. PURGING: Removes training samples whose labels overlap
       temporally with the test set
    2. EMBARGO: Adds a gap between train and test sets to prevent
       information seepage through autocorrelation

This is CRITICAL for financial ML where standard k-fold CV
leaks future information through overlapping label windows.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class WalkForwardConfig:
    """Walk-forward validation configuration.

    Attributes:
        n_splits: Number of walk-forward folds.
        train_min_size: Minimum training set size (candles).
        embargo_periods: Gap between train end and test start.
        purge_periods: Periods to purge from train end.
        expanding: If True, training window expands. If False,
            uses a fixed rolling window.
    """

    n_splits: int = 5
    train_min_size: int = 2000
    embargo_periods: int = 24
    purge_periods: int = 24
    expanding: bool = True


class PurgedWalkForwardCV:
    """Walk-forward CV with purging and embargo.

    Generates train/test splits that respect chronological
    ordering and prevent information leakage.

    Args:
        config: WalkForwardConfig parameters.
    """

    def __init__(
        self,
        config: WalkForwardConfig | None = None,
    ) -> None:
        self.config = config or WalkForwardConfig()

    def split(
        self,
        n_samples: int,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Generate walk-forward splits with purge and embargo.

        Args:
            n_samples: Total number of samples in the dataset.

        Returns:
            List of (train_indices, test_indices) tuples.
        """
        cfg = self.config
        total_gap = cfg.purge_periods + cfg.embargo_periods

        # Calculate test size per fold
        available = n_samples - cfg.train_min_size - total_gap
        if available <= 0:
            raise ValueError(
                f"Dataset too small ({n_samples}) for "
                f"train_min_size={cfg.train_min_size} with "
                f"purge={cfg.purge_periods} + "
                f"embargo={cfg.embargo_periods}."
            )

        test_size = max(1, available // cfg.n_splits)
        splits: list[tuple[np.ndarray, np.ndarray]] = []

        for fold in range(cfg.n_splits):
            test_start = (
                cfg.train_min_size + total_gap + fold * test_size
            )
            test_end = min(test_start + test_size, n_samples)

            if test_start >= n_samples:
                break

            # Training: everything before test, minus purge/embargo
            train_end = test_start - total_gap

            train_start = (
                0 if cfg.expanding
                else max(0, train_end - cfg.train_min_size)
            )

            if train_end <= train_start:
                continue

            train_idx = np.arange(train_start, train_end)
            test_idx = np.arange(test_start, test_end)

            splits.append((train_idx, test_idx))

            logger.info(
                "Fold %d: train=[%d:%d] (%d), "
                "purge+embargo=[%d:%d], test=[%d:%d] (%d)",
                fold,
                train_start, train_end, len(train_idx),
                train_end, test_start,
                test_start, test_end, len(test_idx),
            )

        return splits

    def split_with_dates(
        self,
        index: pd.DatetimeIndex,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Generate splits and log with actual dates.

        Args:
            index: DatetimeIndex of the dataset.

        Returns:
            Same as split() but with date logging.
        """
        splits = self.split(len(index))

        for fold, (train_idx, test_idx) in enumerate(splits):
            logger.info(
                "Fold %d dates: train=[%s to %s], "
                "test=[%s to %s]",
                fold,
                index[train_idx[0]], index[train_idx[-1]],
                index[test_idx[0]], index[test_idx[-1]],
            )

        return splits


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cv = PurgedWalkForwardCV()
    splits = cv.split(10000)
    print(f"Generated {len(splits)} folds")
    for i, (train, test) in enumerate(splits):
        print(f"  Fold {i}: train={len(train)}, test={len(test)}")
