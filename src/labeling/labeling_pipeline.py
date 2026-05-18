"""End-to-end labeling pipeline.

Orchestrates: TBM labeling → event concurrency → sample weights.
Produces the final labeled + weighted dataset ready for modeling.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.labeling.sample_uniqueness import compute_sample_weights
from src.labeling.triple_barrier import (
    BarrierConfig,
    TripleBarrierLabeler,
)

logger = logging.getLogger(__name__)


class LabelingPipeline:
    """Full labeling pipeline: TBM → concurrency → weights.

    Args:
        config: BarrierConfig for TBM parameters.
        output_path: Where to save labeled events CSV.
    """

    def __init__(
        self,
        config: BarrierConfig | None = None,
        output_path: Path | None = None,
    ) -> None:
        self.config = config or BarrierConfig()
        self.output_path = output_path or Path(
            "data/processed/tbm_events.csv"
        )
        self.labeler = TripleBarrierLabeler(config=self.config)

    def run(
        self,
        close: pd.Series,
        timestamps: pd.DatetimeIndex | None = None,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Execute the full labeling pipeline.

        Args:
            close: Close price series with DatetimeIndex.
            timestamps: Full timestamp index for concurrency.
                Defaults to close.index.

        Returns:
            Tuple of (labeled_events, sample_weights).
        """
        if timestamps is None:
            timestamps = close.index

        # Step 1: TBM labeling
        labeled = self.labeler.apply_barriers(close)
        logger.info(
            "TBM produced %d events. Labels: %s",
            len(labeled),
            dict(labeled["label"].value_counts())
            if len(labeled) > 0 else {},
        )

        # Step 2: Sample weights via concurrency
        weights = compute_sample_weights(labeled, timestamps)
        logger.info(
            "Sample weights: mean=%.3f, std=%.3f",
            weights.mean() if len(weights) > 0 else 0,
            weights.std() if len(weights) > 0 else 0,
        )

        # Step 3: Save
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        labeled.to_csv(self.output_path, index=False)
        logger.info("Saved labeled events to %s", self.output_path)

        return labeled, weights


if __name__ == "__main__":
    import numpy as np

    logging.basicConfig(level=logging.INFO)
    rng = np.random.default_rng(42)
    idx = pd.date_range("2024-01-01", periods=500, freq="h", tz="UTC")
    close = pd.Series(
        42000 + rng.standard_normal(500).cumsum() * 100,
        index=idx,
    )
    pipeline = LabelingPipeline(
        output_path=Path("data/processed/tbm_events.csv")
    )
    events, weights = pipeline.run(close)
    print(f"Events: {len(events)}, Weights: {len(weights)}")
