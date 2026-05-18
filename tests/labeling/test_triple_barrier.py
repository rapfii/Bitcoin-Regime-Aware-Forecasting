"""Tests for Triple Barrier Method labeler."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.labeling.triple_barrier import (
    BarrierConfig,
    TripleBarrierLabeler,
)


@pytest.fixture
def simple_close() -> pd.Series:
    """Simple uptrending close series."""
    idx = pd.date_range("2024-01-01", periods=100, freq="h", tz="UTC")
    return pd.Series(
        42000.0 + np.arange(100) * 10.0, index=idx
    )


@pytest.fixture
def volatile_close() -> pd.Series:
    """Volatile close series with clear up/down moves."""
    idx = pd.date_range("2024-01-01", periods=200, freq="h", tz="UTC")
    rng = np.random.default_rng(42)
    return pd.Series(
        42000.0 + rng.standard_normal(200).cumsum() * 200,
        index=idx,
    )


class TestBarrierConfig:
    def test_default_values(self) -> None:
        cfg = BarrierConfig()
        assert cfg.profit_taking_multiplier == 2.0
        assert cfg.stop_loss_multiplier == 2.0
        assert cfg.max_holding_period == 24

    def test_custom_values(self) -> None:
        cfg = BarrierConfig(
            profit_taking_multiplier=3.0,
            max_holding_period=48,
        )
        assert cfg.profit_taking_multiplier == 3.0
        assert cfg.max_holding_period == 48


class TestTripleBarrierLabeler:
    def test_output_columns(
        self, volatile_close: pd.Series
    ) -> None:
        labeler = TripleBarrierLabeler()
        result = labeler.apply_barriers(volatile_close)
        assert "t_start" in result.columns
        assert "t_end" in result.columns
        assert "ret" in result.columns
        assert "label" in result.columns
        assert "barrier_type" in result.columns

    def test_labels_are_valid(
        self, volatile_close: pd.Series
    ) -> None:
        labeler = TripleBarrierLabeler()
        result = labeler.apply_barriers(volatile_close)
        assert set(result["label"].unique()).issubset({-1, 0, 1})

    def test_barrier_types_valid(
        self, volatile_close: pd.Series
    ) -> None:
        labeler = TripleBarrierLabeler()
        result = labeler.apply_barriers(volatile_close)
        assert set(result["barrier_type"].unique()).issubset(
            {"upper", "lower", "vertical"}
        )

    def test_t_end_after_t_start(
        self, volatile_close: pd.Series
    ) -> None:
        labeler = TripleBarrierLabeler()
        result = labeler.apply_barriers(volatile_close)
        assert (result["t_end"] >= result["t_start"]).all()

    def test_max_holding_period_respected(
        self, volatile_close: pd.Series
    ) -> None:
        cfg = BarrierConfig(max_holding_period=12)
        labeler = TripleBarrierLabeler(config=cfg)
        result = labeler.apply_barriers(volatile_close)
        duration = (
            result["t_end"] - result["t_start"]
        ).dt.total_seconds() / 3600
        assert (duration <= 12).all()

    def test_custom_events_subset(
        self, volatile_close: pd.Series
    ) -> None:
        events = volatile_close.index[::10]  # Every 10th candle
        labeler = TripleBarrierLabeler()
        result = labeler.apply_barriers(
            volatile_close, events=events
        )
        assert len(result) <= len(events)

    def test_sample_weights(
        self, volatile_close: pd.Series
    ) -> None:
        labeler = TripleBarrierLabeler()
        labeled = labeler.apply_barriers(volatile_close)
        weights = labeler.get_sample_weights(labeled)
        assert len(weights) == len(labeled)
        assert (weights > 0).all()
        assert (weights <= 1).all()

    def test_empty_weights(self) -> None:
        labeler = TripleBarrierLabeler()
        empty_df = pd.DataFrame(
            columns=["t_start", "t_end", "ret", "label",
                      "barrier_type"]
        )
        weights = labeler.get_sample_weights(empty_df)
        assert len(weights) == 0

    def test_volatility_estimation(
        self, volatile_close: pd.Series
    ) -> None:
        labeler = TripleBarrierLabeler()
        vol = labeler.estimate_daily_volatility(volatile_close)
        valid = vol.dropna()
        assert len(valid) > 0
        assert (valid >= 0).all()
