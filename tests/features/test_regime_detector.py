"""Tests for rolling regime detector (GMM-based)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.regime_detector import RegimeConfig, RegimeDetector


@pytest.fixture
def feature_df() -> pd.DataFrame:
    """Feature DataFrame with log_return and realized_vol."""
    rng = np.random.default_rng(42)
    n = 600
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "log_return": rng.standard_normal(n) * 0.01,
            "realized_vol_24": np.abs(
                rng.standard_normal(n)
            ) * 0.02,
        },
        index=idx,
    )


class TestRegimeConfig:
    def test_defaults(self) -> None:
        cfg = RegimeConfig()
        assert cfg.n_regimes == 3
        assert cfg.random_state == 42

    def test_custom(self) -> None:
        cfg = RegimeConfig(n_regimes=2, random_state=123)
        assert cfg.n_regimes == 2
        assert cfg.random_state == 123


class TestRegimeDetector:
    def test_fit_and_predict_shape(
        self, feature_df: pd.DataFrame
    ) -> None:
        detector = RegimeDetector()
        train = feature_df.iloc[:400]
        test = feature_df.iloc[400:]
        preds, variances = detector.fit_and_predict(train, test)
        assert len(preds) == len(test)
        assert len(variances) == 3

    def test_states_sorted_by_variance(
        self, feature_df: pd.DataFrame
    ) -> None:
        detector = RegimeDetector()
        train = feature_df.iloc[:400]
        test = feature_df.iloc[400:]
        _, variances = detector.fit_and_predict(train, test)
        # Variances must be ascending (sorted)
        for i in range(1, len(variances)):
            assert variances[i] >= variances[i - 1]

    def test_predictions_valid_labels(
        self, feature_df: pd.DataFrame
    ) -> None:
        detector = RegimeDetector()
        train = feature_df.iloc[:400]
        test = feature_df.iloc[400:]
        preds, _ = detector.fit_and_predict(train, test)
        valid_labels = {0, 1, 2}
        assert set(preds).issubset(valid_labels)

    def test_insufficient_training_data(self) -> None:
        """With too few samples, returns -1 predictions."""
        detector = RegimeDetector()
        idx = pd.date_range(
            "2024-01-01", periods=5, freq="h", tz="UTC"
        )
        tiny = pd.DataFrame(
            {
                "log_return": [0.01] * 5,
                "realized_vol_24": [0.02] * 5,
            },
            index=idx,
        )
        preds, _ = detector.fit_and_predict(tiny, tiny)
        assert (preds == -1).all()

    def test_nan_handling(
        self, feature_df: pd.DataFrame
    ) -> None:
        """NaN rows in predict_features produce -1."""
        detector = RegimeDetector()
        train = feature_df.iloc[:400]
        test = feature_df.iloc[400:420].copy()
        test.iloc[0, 0] = np.nan
        preds, _ = detector.fit_and_predict(train, test)
        assert preds[0] == -1

    def test_rolling_regime_detection(
        self, feature_df: pd.DataFrame
    ) -> None:
        detector = RegimeDetector()
        train_indices = [np.arange(0, 400)]
        test_indices = [np.arange(400, 600)]
        regimes = detector.rolling_regime_detection(
            feature_df, train_indices, test_indices
        )
        assert len(regimes) == len(feature_df)
        # Test indices should have valid regime labels
        test_regimes = regimes.iloc[400:600]
        assert (test_regimes >= 0).all()

    def test_multi_fold_rolling(
        self, feature_df: pd.DataFrame
    ) -> None:
        detector = RegimeDetector()
        train_indices = [
            np.arange(0, 300),
            np.arange(0, 450),
        ]
        test_indices = [
            np.arange(300, 450),
            np.arange(450, 600),
        ]
        regimes = detector.rolling_regime_detection(
            feature_df, train_indices, test_indices
        )
        # All test periods should be labeled
        assert (regimes.iloc[300:600] >= 0).all()
        # Non-test period should remain -1
        assert (regimes.iloc[:300] == -1).all()

    def test_two_regime_config(
        self, feature_df: pd.DataFrame
    ) -> None:
        cfg = RegimeConfig(n_regimes=2)
        detector = RegimeDetector(config=cfg)
        train = feature_df.iloc[:400]
        test = feature_df.iloc[400:]
        preds, variances = detector.fit_and_predict(train, test)
        assert len(variances) == 2
        assert set(preds).issubset({0, 1})
