"""Tests for modeling: validation, primary model, calibration, meta-labeling."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.modeling.calibration import ProbabilityCalibrator
from src.modeling.meta_labeling import MetaLabeler
from src.modeling.train_primary import PrimaryModel
from src.modeling.validation import PurgedWalkForwardCV, WalkForwardConfig


class TestPurgedWalkForwardCV:
    def test_split_count(self) -> None:
        cv = PurgedWalkForwardCV(WalkForwardConfig(n_splits=5))
        splits = cv.split(10000)
        assert len(splits) == 5

    def test_no_overlap(self) -> None:
        cv = PurgedWalkForwardCV()
        splits = cv.split(10000)
        for train_idx, test_idx in splits:
            overlap = set(train_idx) & set(test_idx)
            assert len(overlap) == 0

    def test_train_before_test(self) -> None:
        cv = PurgedWalkForwardCV()
        splits = cv.split(10000)
        for train_idx, test_idx in splits:
            assert train_idx[-1] < test_idx[0]

    def test_embargo_gap(self) -> None:
        cfg = WalkForwardConfig(
            embargo_periods=24, purge_periods=24
        )
        cv = PurgedWalkForwardCV(cfg)
        splits = cv.split(10000)
        for train_idx, test_idx in splits:
            gap = test_idx[0] - train_idx[-1]
            assert gap >= 48  # purge + embargo

    def test_too_small_dataset_raises(self) -> None:
        cv = PurgedWalkForwardCV(
            WalkForwardConfig(train_min_size=5000)
        )
        with pytest.raises(ValueError, match="too small"):
            cv.split(100)

    def test_expanding_window(self) -> None:
        cfg = WalkForwardConfig(expanding=True, n_splits=3)
        cv = PurgedWalkForwardCV(cfg)
        splits = cv.split(10000)
        sizes = [len(t) for t, _ in splits]
        # Expanding: each train set should be larger or equal
        for i in range(1, len(sizes)):
            assert sizes[i] >= sizes[i - 1]


class TestPrimaryModel:
    def test_train_and_predict(self) -> None:
        rng = np.random.default_rng(42)
        x = pd.DataFrame(rng.standard_normal((200, 5)))
        y = pd.Series(rng.choice([-1, 0, 1], 200))

        model = PrimaryModel()
        model.train(x, y)
        proba = model.predict_proba(x.iloc[:5])
        assert proba.shape[0] == 5

    def test_predict_labels(self) -> None:
        rng = np.random.default_rng(42)
        x = pd.DataFrame(rng.standard_normal((200, 5)))
        y = pd.Series(rng.choice([-1, 1], 200))

        model = PrimaryModel()
        model.train(x, y)
        preds = model.predict(x.iloc[:10])
        assert len(preds) == 10

    def test_save_load(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(42)
        x = pd.DataFrame(rng.standard_normal((200, 5)))
        y = pd.Series(rng.choice([-1, 1], 200))

        model = PrimaryModel(model_dir=tmp_path)
        model.train(x, y)
        path = model.save()
        assert path.exists()

        model2 = PrimaryModel(model_dir=tmp_path)
        model2.load()
        preds = model2.predict(x.iloc[:5])
        assert len(preds) == 5

    def test_feature_importance(self) -> None:
        rng = np.random.default_rng(42)
        x = pd.DataFrame(
            rng.standard_normal((200, 3)),
            columns=["a", "b", "c"],
        )
        y = pd.Series(rng.choice([-1, 1], 200))

        model = PrimaryModel()
        model.train(x, y)
        imp = model.feature_importance(["a", "b", "c"])
        assert len(imp) == 3
        assert imp.sum() > 0


class TestProbabilityCalibrator:
    def test_calibrate_and_predict(self) -> None:
        from sklearn.ensemble import GradientBoostingClassifier

        rng = np.random.default_rng(42)
        x = rng.standard_normal((300, 5))
        y = (x[:, 0] > 0).astype(int)

        base = GradientBoostingClassifier(
            n_estimators=50, random_state=42
        )
        base.fit(x[:200], y[:200])

        cal = ProbabilityCalibrator()
        cal.fit(base, x[200:], y[200:])
        proba = cal.predict_proba(x[:5])
        assert proba.shape == (5, 2)
        # Calibrated proba rows must sum to ~1
        np.testing.assert_allclose(
            proba.sum(axis=1), 1.0, atol=1e-6
        )

    def test_unfitted_raises(self) -> None:
        cal = ProbabilityCalibrator()
        with pytest.raises(RuntimeError, match="not fitted"):
            cal.predict_proba(np.array([[1, 2, 3]]))

    def test_ece_perfect(self) -> None:
        cal = ProbabilityCalibrator()
        y_true = np.array([1, 1, 0, 0, 1])
        y_proba = np.array([0.9, 0.8, 0.1, 0.2, 0.7])
        ece = cal.calibration_error(y_true, y_proba)
        assert 0 <= ece <= 1


class TestMetaLabeler:
    def test_create_meta_labels(self) -> None:
        ml = MetaLabeler()
        primary = np.array([1, -1, 1, -1])
        true = np.array([1, 1, 1, -1])
        meta = ml.create_meta_labels(primary, true)
        assert list(meta) == [1, 0, 1, 1]

    def test_train_and_filter(self) -> None:
        rng = np.random.default_rng(42)
        x = pd.DataFrame(rng.standard_normal((500, 5)))
        true = rng.choice([-1, 1], 500)
        primary = true.copy()
        primary[rng.random(500) < 0.3] *= -1

        ml = MetaLabeler()
        ml.train(x, primary, true)
        execute, proba = ml.predict_execution(
            x.iloc[:10], primary[:10]
        )
        assert len(execute) == 10
        assert len(proba) == 10

    def test_filter_signals(self) -> None:
        ml = MetaLabeler()
        primary = np.array([1, -1, 1, -1, 0])
        execute = np.array([True, False, True, True, False])
        filtered = ml.filter_signals(primary, execute)
        assert list(filtered) == [1, 0, 1, -1, 0]
