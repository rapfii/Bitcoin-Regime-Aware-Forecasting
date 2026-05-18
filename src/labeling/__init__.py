"""Labeling package for Bitcoin regime forecasting."""
from src.labeling.event_concurrency import (
    average_uniqueness,
    compute_concurrency,
)
from src.labeling.labeling_pipeline import LabelingPipeline
from src.labeling.sample_uniqueness import compute_sample_weights
from src.labeling.triple_barrier import (
    BarrierConfig,
    TripleBarrierLabeler,
)

__all__ = [
    "BarrierConfig",
    "LabelingPipeline",
    "TripleBarrierLabeler",
    "average_uniqueness",
    "compute_concurrency",
    "compute_sample_weights",
]
