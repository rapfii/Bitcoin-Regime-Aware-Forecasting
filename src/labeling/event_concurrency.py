"""Event concurrency module for Triple Barrier Method.

Computes how many labeled events overlap at each timestamp.
Used to weight samples inversely proportional to their
concurrency — events occurring during high-concurrency
periods carry less information (less unique).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPSILON = 1e-8


def compute_concurrency(
    t_starts: pd.Series,
    t_ends: pd.Series,
    timestamps: pd.DatetimeIndex,
) -> pd.Series:
    """Count concurrent events at each timestamp.

    Args:
        t_starts: Event start timestamps.
        t_ends: Event end timestamps.
        timestamps: Full timestamp index.

    Returns:
        Series of concurrency counts at each timestamp.
    """
    concurrency = pd.Series(0, index=timestamps, dtype=np.int64)

    for start, end in zip(t_starts, t_ends, strict=True):
        mask = (concurrency.index >= start) & (
            concurrency.index <= end
        )
        concurrency[mask] += 1

    return concurrency


def average_uniqueness(
    t_starts: pd.Series,
    t_ends: pd.Series,
    concurrency: pd.Series,
) -> pd.Series:
    """Compute average uniqueness per event.

    Uniqueness at time t = 1 / concurrency[t].
    Average uniqueness of event = mean(1/c_t) over event span.

    Args:
        t_starts: Event start timestamps.
        t_ends: Event end timestamps.
        concurrency: Pre-computed concurrency series.

    Returns:
        Series of average uniqueness per event.
    """
    weights = []

    for start, end in zip(t_starts, t_ends, strict=True):
        mask = (concurrency.index >= start) & (
            concurrency.index <= end
        )
        overlap = concurrency[mask]
        avg_u = float(
            (1.0 / (overlap + EPSILON)).mean()
        ) if len(overlap) > 0 else 1.0
        weights.append(avg_u)

    return pd.Series(
        weights, index=t_starts, name="uniqueness"
    )


if __name__ == "__main__":
    idx = pd.date_range("2024-01-01", periods=50, freq="h", tz="UTC")
    starts = pd.Series(idx[:10])
    ends = pd.Series(idx[5:15])
    c = compute_concurrency(starts, ends, idx)
    u = average_uniqueness(starts, ends, c)
    print(f"Concurrency max: {c.max()}")
    print(f"Avg uniqueness:\n{u.describe()}")
