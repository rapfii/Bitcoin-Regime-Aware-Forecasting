"""Tests for labeling submodules: concurrency, uniqueness, pipeline."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.labeling.event_concurrency import (
    average_uniqueness,
    compute_concurrency,
)
from src.labeling.labeling_pipeline import LabelingPipeline
from src.labeling.sample_uniqueness import compute_sample_weights


@pytest.fixture
def event_index() -> pd.DatetimeIndex:
    """Hourly timestamp index."""
    return pd.date_range(
        "2024-01-01", periods=100, freq="h", tz="UTC"
    )


class TestConcurrency:
    def test_non_overlapping_events(
        self, event_index: pd.DatetimeIndex
    ) -> None:
        starts = pd.Series([event_index[0], event_index[50]])
        ends = pd.Series([event_index[5], event_index[55]])
        c = compute_concurrency(starts, ends, event_index)
        # No overlap → max concurrency = 1
        assert c.max() == 1

    def test_overlapping_events(
        self, event_index: pd.DatetimeIndex
    ) -> None:
        starts = pd.Series([event_index[0], event_index[3]])
        ends = pd.Series([event_index[10], event_index[8]])
        c = compute_concurrency(starts, ends, event_index)
        # Overlap in [3, 8] → concurrency = 2
        assert c[event_index[5]] == 2

    def test_empty_events(
        self, event_index: pd.DatetimeIndex
    ) -> None:
        starts = pd.Series([], dtype="datetime64[ns, UTC]")
        ends = pd.Series([], dtype="datetime64[ns, UTC]")
        c = compute_concurrency(starts, ends, event_index)
        assert (c == 0).all()


class TestAverageUniqueness:
    def test_unique_events_weight_one(
        self, event_index: pd.DatetimeIndex
    ) -> None:
        starts = pd.Series([event_index[0]])
        ends = pd.Series([event_index[5]])
        c = compute_concurrency(starts, ends, event_index)
        u = average_uniqueness(starts, ends, c)
        assert abs(u.iloc[0] - 1.0) < 0.01

    def test_overlapping_lower_uniqueness(
        self, event_index: pd.DatetimeIndex
    ) -> None:
        starts = pd.Series([event_index[0], event_index[3]])
        ends = pd.Series([event_index[10], event_index[8]])
        c = compute_concurrency(starts, ends, event_index)
        u = average_uniqueness(starts, ends, c)
        # Overlapping events should have uniqueness < 1
        assert (u < 1.0).all()


class TestSampleWeights:
    def test_normalized_to_one(
        self, event_index: pd.DatetimeIndex
    ) -> None:
        events = pd.DataFrame({
            "t_start": event_index[:10],
            "t_end": event_index[5:15],
        })
        w = compute_sample_weights(events, event_index)
        assert w.max() <= 1.0
        assert (w > 0).all()

    def test_empty_events(
        self, event_index: pd.DatetimeIndex
    ) -> None:
        empty = pd.DataFrame(
            columns=["t_start", "t_end"]
        )
        w = compute_sample_weights(empty, event_index)
        assert len(w) == 0


class TestLabelingPipeline:
    def test_full_pipeline(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(42)
        idx = pd.date_range(
            "2024-01-01", periods=200, freq="h", tz="UTC"
        )
        close = pd.Series(
            42000 + rng.standard_normal(200).cumsum() * 100,
            index=idx,
        )
        output_path = tmp_path / "tbm_events.csv"
        pipeline = LabelingPipeline(output_path=output_path)
        events, weights = pipeline.run(close)
        assert len(events) > 0
        assert len(weights) > 0
        assert output_path.exists()
        assert "label" in events.columns
