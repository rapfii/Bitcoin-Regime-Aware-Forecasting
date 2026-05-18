"""Meta-labeling execution filter.

A secondary model that filters the primary model's predictions.
The primary model decides direction (long/short), the meta-labeler
decides whether to execute the trade (bet sizing).

This two-stage approach reduces false positives by:
1. Primary model predicts direction with high recall
2. Meta-model predicts whether primary is correct (precision filter)
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

logger = logging.getLogger(__name__)


class MetaLabeler:
    """Meta-labeling execution filter for trade decisions.

    The meta-model takes the primary model's prediction as an
    additional feature and predicts a binary outcome:
        1 = primary prediction is correct → execute trade
        0 = primary prediction is wrong → skip trade

    Args:
        random_state: Random seed.
        threshold: Minimum meta-probability to execute trade.
    """

    def __init__(
        self,
        random_state: int = 42,
        threshold: float = 0.5,
    ) -> None:
        self.random_state = random_state
        self.threshold = threshold
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=3,
            min_samples_leaf=50,
            random_state=random_state,
            n_jobs=-1,
        )

    def create_meta_labels(
        self,
        primary_predictions: np.ndarray,
        true_labels: np.ndarray,
    ) -> np.ndarray:
        """Create binary meta-labels.

        Args:
            primary_predictions: Primary model's predictions.
            true_labels: Actual TBM labels.

        Returns:
            Binary array: 1 where primary was correct, 0 otherwise.
        """
        return (primary_predictions == true_labels).astype(int)

    def train(
        self,
        x_train: pd.DataFrame,
        primary_pred: np.ndarray,
        true_labels: np.ndarray,
    ) -> None:
        """Train the meta-labeling model.

        Args:
            x_train: Feature matrix.
            primary_pred: Primary model's predictions.
            true_labels: Actual labels.
        """
        meta_labels = self.create_meta_labels(
            primary_pred, true_labels
        )

        # Add primary prediction as a feature
        x_meta = x_train.copy()
        x_meta["primary_pred"] = primary_pred

        valid_mask = ~x_meta.isna().any(axis=1)
        x_clean = x_meta[valid_mask]
        y_clean = meta_labels[valid_mask.values]

        self.model.fit(x_clean.values, y_clean)
        accuracy = (
            self.model.predict(x_clean.values) == y_clean
        ).mean()
        logger.info(
            "Meta-labeler trained on %d samples. "
            "In-sample accuracy: %.3f",
            len(x_clean), accuracy,
        )

    def predict_execution(
        self,
        x_test: pd.DataFrame,
        primary_pred: np.ndarray,
        thresholds: float | np.ndarray | pd.Series | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict whether to execute each trade.

        Args:
            x_test: Feature matrix.
            primary_pred: Primary model's predictions.
            thresholds: Single float or array-like of thresholds per sample.
                        If None, uses self.threshold.

        Returns:
            Tuple of (execute_mask, meta_probability).
        """
        x_meta = x_test.copy()
        x_meta["primary_pred"] = primary_pred

        meta_proba = self.model.predict_proba(x_meta.values)

        # Probability of primary being correct
        correct_proba = (
            meta_proba[:, 1]
            if meta_proba.shape[1] > 1
            else meta_proba[:, 0]
        )
        
        exec_threshold = self.threshold if thresholds is None else thresholds
        execute_mask = correct_proba >= exec_threshold

        return execute_mask, correct_proba

    def filter_signals(
        self,
        primary_pred: np.ndarray,
        execute_mask: np.ndarray,
    ) -> np.ndarray:
        """Apply execution filter to primary signals.

        Args:
            primary_pred: Primary model's directional predictions.
            execute_mask: Boolean mask from predict_execution.

        Returns:
            Filtered predictions (0 where not executed).
        """
        filtered = primary_pred.copy()
        filtered[~execute_mask] = 0
        return filtered


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.standard_normal((500, 5)))
    true = rng.choice([-1, 1], 500)
    primary = true.copy()
    # Add noise: 30% of predictions are wrong
    flip_mask = rng.random(500) < 0.3
    primary[flip_mask] = -primary[flip_mask]

    ml = MetaLabeler()
    ml.train(x, primary, true)
    execute, proba = ml.predict_execution(x.iloc[:10], primary[:10])
    print(f"Execute mask: {execute}")
    print(f"Meta proba: {proba.round(3)}")
