"""Rolling Regime Detection using Gaussian HMM.

Fits Hidden Markov Models ONLY within walk-forward windows to
prevent leaking future regime information into historical data.

CRITICAL: Global HMM fit is FORBIDDEN. The model must be refit
on each training window independently. Regime states are sorted
by variance after every fit to ensure consistent state ordering.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

logger = logging.getLogger(__name__)


@dataclass
class RegimeConfig:
    """Configuration for regime detection.

    Attributes:
        n_regimes: Number of latent states (typically 3).
        features: Column names used for regime detection.
        random_state: Random seed for reproducibility.
        n_init: Number of GMM initializations.
    """

    n_regimes: int = 3
    features: list[str] | None = None
    random_state: int = 42
    n_init: int = 5


class RegimeDetector:
    """Leakage-free rolling regime detector using GMM.

    Uses Gaussian Mixture Models instead of HMM for simplicity
    and reliability. Fits ONLY on training data within each
    walk-forward window.

    States are always sorted by variance (ascending):
        State 0 = low volatility (calm)
        State 1 = medium volatility (transition)
        State 2 = high volatility (crisis)

    Args:
        config: RegimeConfig with detection parameters.
    """

    def __init__(
        self,
        config: RegimeConfig | None = None,
    ) -> None:
        self.config = config or RegimeConfig()
        if self.config.features is None:
            self.config.features = [
                "log_return",
                "realized_vol_24",
            ]

    def fit_and_predict(
        self,
        train_features: pd.DataFrame,
        predict_features: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit GMM on training data and predict on new data.

        After fitting, states are reordered by ascending variance
        to ensure consistent semantics across windows.

        Args:
            train_features: Training feature matrix.
            predict_features: Features to predict regimes for.

        Returns:
            Tuple of (predicted_regimes, state_variances).
        """
        cfg = self.config
        feature_cols = cfg.features or []

        # Prepare training data
        train_x = train_features[feature_cols].dropna().values
        if len(train_x) < cfg.n_regimes * 10:
            logger.warning(
                "Insufficient training data (%d rows) for %d regimes.",
                len(train_x), cfg.n_regimes,
            )
            return (
                np.full(len(predict_features), -1),
                np.zeros(cfg.n_regimes),
            )

        # Fit GMM
        gmm = GaussianMixture(
            n_components=cfg.n_regimes,
            covariance_type="full",
            n_init=cfg.n_init,
            random_state=cfg.random_state,
        )
        gmm.fit(train_x)

        # Sort states by variance (ascending)
        variances = np.array([
            gmm.covariances_[i][0, 0]
            for i in range(cfg.n_regimes)
        ])
        state_order = np.argsort(variances)
        mapping = {
            old: new for new, old in enumerate(state_order)
        }

        # Predict on new data
        pred_x = predict_features[feature_cols].values
        nan_mask = np.isnan(pred_x).any(axis=1)
        raw_predictions = np.full(len(pred_x), -1)

        valid_mask = ~nan_mask
        if valid_mask.sum() > 0:
            raw_preds = gmm.predict(pred_x[valid_mask])
            mapped_preds = np.array([
                mapping[p] for p in raw_preds
            ])
            raw_predictions[valid_mask] = mapped_preds

        sorted_variances = variances[state_order]
        return raw_predictions, sorted_variances

    def rolling_regime_detection(
        self,
        features: pd.DataFrame,
        train_indices: list[np.ndarray],
        test_indices: list[np.ndarray],
    ) -> pd.Series:
        """Apply regime detection across walk-forward windows.

        This is the ONLY correct way to use regime models. Each
        window gets its own fitted model — no global fit.

        Args:
            features: Full feature DataFrame.
            train_indices: List of training index arrays per fold.
            test_indices: List of test index arrays per fold.

        Returns:
            Series of regime labels for all test periods.
        """
        all_regimes = pd.Series(
            index=features.index, dtype=np.int64, data=-1
        )

        for fold_i, (train_idx, test_idx) in enumerate(
            zip(train_indices, test_indices, strict=True)
        ):
            train_data = features.iloc[train_idx]
            test_data = features.iloc[test_idx]

            predictions, variances = self.fit_and_predict(
                train_data, test_data
            )
            all_regimes.iloc[test_idx] = predictions

            logger.info(
                "Fold %d: trained on %d, predicted %d. "
                "Variances: %s",
                fold_i, len(train_idx), len(test_idx),
                variances.round(6).tolist(),
            )

        return all_regimes


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    rng = np.random.default_rng(42)
    n = 500
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    df = pd.DataFrame({
        "log_return": rng.standard_normal(n) * 0.01,
        "realized_vol_24": np.abs(rng.standard_normal(n)) * 0.02,
    }, index=idx)

    detector = RegimeDetector()
    train_idx = [np.arange(0, 400)]
    test_idx = [np.arange(400, 500)]
    regimes = detector.rolling_regime_detection(
        df, train_idx, test_idx
    )
    print(f"Regime distribution:\n{regimes.value_counts()}")
