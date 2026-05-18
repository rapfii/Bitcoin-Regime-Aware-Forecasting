"""Inference module for production predictions.

Loads trained models and generates predictions on new data.
Applies the full model chain: primary → calibration → meta-label.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.modeling.train_primary import PrimaryModel

logger = logging.getLogger(__name__)


class InferenceEngine:
    """Production inference engine.

    Loads a trained primary model and generates predictions.
    Can optionally apply meta-labeling filter.

    Args:
        model_dir: Directory containing saved model files.
    """

    def __init__(
        self,
        model_dir: Path | None = None,
    ) -> None:
        self.model_dir = model_dir or Path("models")
        self.primary = PrimaryModel(model_dir=self.model_dir)
        self._loaded = False

    def load_models(
        self,
        primary_name: str = "primary_model.pkl",
    ) -> None:
        """Load models from disk.

        Args:
            primary_name: Filename of primary model.
        """
        self.primary.load(primary_name)
        self._loaded = True
        logger.info("Loaded inference models from %s", self.model_dir)

    def predict(
        self,
        features: pd.DataFrame,
    ) -> pd.DataFrame:
        """Generate predictions for new features.

        Args:
            features: Feature DataFrame (same cols as training).

        Returns:
            DataFrame with prediction, probabilities per class.

        Raises:
            RuntimeError: If models not loaded.
        """
        if not self._loaded:
            raise RuntimeError(
                "Models not loaded. Call load_models() first."
            )

        # Drop NaN rows, keep track of valid indices
        valid_mask = ~features.isna().any(axis=1)
        valid_features = features[valid_mask]

        preds = self.primary.predict(valid_features)
        proba = self.primary.predict_proba(valid_features)

        result = pd.DataFrame(
            index=features.index,
            columns=["prediction", "confidence"],
        )
        result.loc[valid_mask, "prediction"] = preds
        result.loc[valid_mask, "confidence"] = proba.max(axis=1)

        # Add per-class probabilities
        classes = self.primary.model.classes_
        for i, cls in enumerate(classes):
            col_name = f"prob_{cls}"
            result[col_name] = np.nan
            result.loc[valid_mask, col_name] = proba[:, i]

        logger.info(
            "Generated %d predictions (%d valid, %d NaN).",
            len(features), valid_mask.sum(),
            (~valid_mask).sum(),
        )

        return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    model_path = Path("models")
    if (model_path / "primary_model.pkl").exists():
        engine = InferenceEngine()
        engine.load_models()
        rng = np.random.default_rng(42)
        x = pd.DataFrame(rng.standard_normal((10, 5)))
        result = engine.predict(x)
        print(f"Predictions:\n{result}")
    else:
        print("No model found. Train first.")
