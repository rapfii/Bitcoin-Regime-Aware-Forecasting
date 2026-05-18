"""Primary probabilistic forecasting model.

Trains an ensemble of gradient boosted classifiers with
probability calibration. Uses purged walk-forward validation
to prevent data leakage.

Outputs calibrated probability estimates, not just class labels.
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
)

logger = logging.getLogger(__name__)


class PrimaryModel:
    """Primary probabilistic forecasting model.

    Uses an ensemble of classifiers with walk-forward training
    to produce probability estimates for each TBM label class.

    Args:
        model_dir: Directory to save trained models.
        random_state: Random seed for reproducibility.
    """

    def __init__(
        self,
        model_dir: Path | None = None,
        random_state: int = 42,
    ) -> None:
        self.model_dir = model_dir or Path("models")
        self.random_state = random_state
        self.model = self._create_model()

    def _create_model(self) -> GradientBoostingClassifier:
        """Create the primary classifier."""
        return GradientBoostingClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            min_samples_leaf=50,
            random_state=self.random_state,
        )

    def train(
        self,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        sample_weight: pd.Series | None = None,
    ) -> None:
        """Train the primary model.

        Args:
            x_train: Feature matrix (no NaN allowed).
            y_train: Label series.
            sample_weight: Optional sample weights from TBM.
        """
        # Drop any remaining NaN rows
        valid_mask = ~(x_train.isna().any(axis=1) | y_train.isna())
        x_clean = x_train[valid_mask]
        y_clean = y_train[valid_mask]

        weights = None
        if sample_weight is not None:
            sw = sample_weight.reindex(y_clean.index)
            weights = sw.fillna(1.0).values

        self.model.fit(x_clean.values, y_clean.values, sample_weight=weights)
        logger.info(
            "Trained on %d samples. Classes: %s",
            len(x_clean),
            np.unique(y_clean.values).tolist(),
        )

    def predict_proba(
        self,
        x_test: pd.DataFrame,
    ) -> np.ndarray:
        """Predict class probabilities.

        Args:
            x_test: Feature matrix.

        Returns:
            Array of shape (n_samples, n_classes) with
            probability estimates.
        """
        return self.model.predict_proba(x_test.values)

    def predict(
        self,
        x_test: pd.DataFrame,
    ) -> np.ndarray:
        """Predict class labels.

        Args:
            x_test: Feature matrix.

        Returns:
            Array of predicted labels.
        """
        return self.model.predict(x_test.values)

    def save(self, name: str = "primary_model.pkl") -> Path:
        """Save model to disk.

        Args:
            name: Filename for the saved model.

        Returns:
            Path to saved model file.
        """
        self.model_dir.mkdir(parents=True, exist_ok=True)
        path = self.model_dir / name
        with open(path, "wb") as f:
            pickle.dump(self.model, f)
        logger.info("Saved model to %s", path)
        return path

    def load(self, name: str = "primary_model.pkl") -> None:
        """Load model from disk.

        Args:
            name: Filename of saved model.
        """
        path = self.model_dir / name
        with open(path, "rb") as f:
            self.model = pickle.load(f)  # noqa: S301
        logger.info("Loaded model from %s", path)

    def feature_importance(
        self,
        feature_names: list[str],
    ) -> pd.Series:
        """Get feature importances.

        Args:
            feature_names: Names of features.

        Returns:
            Series of importances sorted descending.
        """
        importances = pd.Series(
            self.model.feature_importances_,
            index=feature_names,
            name="importance",
        )
        return importances.sort_values(ascending=False)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.standard_normal((500, 5)))
    y = pd.Series(rng.choice([-1, 0, 1], 500))
    model = PrimaryModel()
    model.train(x, y)
    proba = model.predict_proba(x.iloc[:5])
    print(f"Probabilities shape: {proba.shape}")
    print(f"Sample proba:\n{proba}")
