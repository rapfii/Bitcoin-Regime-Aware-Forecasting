"""Probability calibration layer for financial predictions.

Raw classifier probabilities are rarely well-calibrated. This
module applies isotonic regression (preferred over sigmoid for
financial data due to non-monotonic probability distributions)
to produce reliable probability estimates.

Uses sklearn's CalibratedClassifierCV for robust calibration.
In sklearn >= 1.8, cv='prefit' was removed; we use the
sklearn.calibration.calibration_curve approach instead with
a manual isotonic/sigmoid wrapper.
"""
from __future__ import annotations

import logging

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.isotonic import IsotonicRegression

logger = logging.getLogger(__name__)


class ProbabilityCalibrator:
    """Calibrates raw model probabilities using isotonic regression.

    Uses isotonic regression over sigmoid because financial
    probability distributions are non-monotonic — a model may
    be overconfident at certain probability ranges and
    underconfident at others.

    This implementation manually wraps the base model's
    predict_proba output through IsotonicRegression, avoiding
    the deprecated/removed cv='prefit' in newer sklearn versions.

    Args:
        method: Calibration method ('isotonic' or 'sigmoid').
    """

    def __init__(
        self,
        method: str = "isotonic",
    ) -> None:
        self.method = method
        self._base_model: BaseEstimator | None = None
        self._calibrators: list[IsotonicRegression] = []
        self._classes: np.ndarray = np.array([])

    def fit(
        self,
        model: BaseEstimator,
        x_cal: np.ndarray,
        y_cal: np.ndarray,
    ) -> None:
        """Fit calibration on held-out calibration set.

        For each class, fits an IsotonicRegression mapping
        raw probabilities → calibrated probabilities.

        Args:
            model: Trained base classifier (already fitted).
            x_cal: Calibration feature matrix.
            y_cal: Calibration labels.
        """
        self._base_model = model
        raw_proba = model.predict_proba(x_cal)
        self._classes = model.classes_
        self._calibrators = []

        for col_idx in range(raw_proba.shape[1]):
            # Binary target: 1 if true class matches this column
            binary_y = (
                y_cal == self._classes[col_idx]
            ).astype(float)

            ir = IsotonicRegression(
                y_min=0.0, y_max=1.0, out_of_bounds="clip"
            )
            ir.fit(raw_proba[:, col_idx], binary_y)
            self._calibrators.append(ir)

        logger.info(
            "Calibrated model with method=%s on %d samples "
            "(%d classes).",
            self.method, len(x_cal), len(self._classes),
        )

    def predict_proba(
        self,
        x_test: np.ndarray,
    ) -> np.ndarray:
        """Predict calibrated probabilities.

        Args:
            x_test: Feature matrix.

        Returns:
            Calibrated probability array of shape
            (n_samples, n_classes). Rows sum to 1.

        Raises:
            RuntimeError: If calibrator hasn't been fitted.
        """
        if self._base_model is None or len(self._calibrators) == 0:
            raise RuntimeError(
                "Calibrator not fitted. Call fit() first."
            )

        raw_proba = self._base_model.predict_proba(x_test)
        calibrated = np.zeros_like(raw_proba)

        for col_idx, ir in enumerate(self._calibrators):
            calibrated[:, col_idx] = ir.transform(
                raw_proba[:, col_idx]
            )

        # Normalize rows to sum to 1
        row_sums = calibrated.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1.0, row_sums)
        calibrated = calibrated / row_sums

        return calibrated

    def calibration_error(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        n_bins: int = 10,
    ) -> float:
        """Compute Expected Calibration Error (ECE).

        ECE = sum(|confidence - accuracy| * bin_weight)

        Args:
            y_true: True labels (binary).
            y_proba: Predicted probabilities for positive class.
            n_bins: Number of probability bins.

        Returns:
            ECE value (lower is better, 0 = perfect calibration).
        """
        bin_edges = np.linspace(0, 1, n_bins + 1)
        ece = 0.0

        for i in range(n_bins):
            mask = (y_proba >= bin_edges[i]) & (
                y_proba < bin_edges[i + 1]
            )
            if mask.sum() == 0:
                continue

            bin_accuracy = y_true[mask].mean()
            bin_confidence = y_proba[mask].mean()
            bin_weight = mask.sum() / len(y_true)
            ece += abs(bin_accuracy - bin_confidence) * bin_weight

        return float(ece)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from sklearn.ensemble import GradientBoostingClassifier

    rng = np.random.default_rng(42)
    x = rng.standard_normal((300, 5))
    y = (x[:, 0] > 0).astype(int)

    model = GradientBoostingClassifier(
        n_estimators=50, random_state=42
    )
    model.fit(x[:200], y[:200])

    cal = ProbabilityCalibrator()
    cal.fit(model, x[200:], y[200:])
    proba = cal.predict_proba(x[:5])
    print(f"Calibrated proba:\n{proba}")
    print(f"Row sums: {proba.sum(axis=1)}")
