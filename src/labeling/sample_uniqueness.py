"""Sample uniqueness weights for financial ML.

Implements sequential bootstrap-inspired uniqueness weighting.
Samples whose labels overlap with many other samples receive
lower weights — reducing their influence on model training
to prevent overfitting to clustered event periods.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.labeling.event_concurrency import (
    average_uniqueness,
    compute_concurrency,
)


def compute_sample_weights(
    labeled_events: pd.DataFrame,
    timestamps: pd.DatetimeIndex,
) -> pd.Series:
    """Compute sample weights based on event uniqueness.

    High-concurrency events → low weight.
    Unique events → weight near 1.0.

    Args:
        labeled_events: DataFrame with t_start, t_end columns.
        timestamps: Full timestamp index.

    Returns:
        Series of weights indexed by t_start.
    """
    if len(labeled_events) == 0:
        return pd.Series(dtype=np.float64)

    t_starts = pd.to_datetime(labeled_events["t_start"])
    t_ends = pd.to_datetime(labeled_events["t_end"])

    concurrency = compute_concurrency(
        t_starts, t_ends, timestamps
    )
    weights = average_uniqueness(
        t_starts, t_ends, concurrency
    )

    # Normalize to [0, 1]
    w_max = weights.max()
    if w_max > 0:
        weights = weights / w_max

    return weights


if __name__ == "__main__":
    idx = pd.date_range("2024-01-01", periods=100, freq="h", tz="UTC")
    events = pd.DataFrame({
        "t_start": idx[:20],
        "t_end": idx[5:25],
    })
    w = compute_sample_weights(events, idx)
    print(f"Sample weights:\n{w.describe()}")
