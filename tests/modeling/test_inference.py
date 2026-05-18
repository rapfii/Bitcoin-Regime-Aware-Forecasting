"""Tests for inference engine."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.modeling.inference import InferenceEngine
from src.modeling.train_primary import PrimaryModel


class TestInferenceEngine:
    def test_unfitted_raises(self) -> None:
        engine = InferenceEngine()
        x = pd.DataFrame(np.zeros((5, 3)))
        with pytest.raises(RuntimeError, match="not loaded"):
            engine.predict(x)

    def test_load_and_predict(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(42)
        x = pd.DataFrame(rng.standard_normal((200, 5)))
        y = pd.Series(rng.choice([-1, 1], 200))

        model = PrimaryModel(model_dir=tmp_path)
        model.train(x, y)
        model.save()

        engine = InferenceEngine(model_dir=tmp_path)
        engine.load_models()
        result = engine.predict(x.iloc[:10])
        assert "prediction" in result.columns
        assert "confidence" in result.columns
        assert len(result) == 10

    def test_nan_handling(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(42)
        x = pd.DataFrame(rng.standard_normal((200, 5)))
        y = pd.Series(rng.choice([-1, 1], 200))

        model = PrimaryModel(model_dir=tmp_path)
        model.train(x, y)
        model.save()

        engine = InferenceEngine(model_dir=tmp_path)
        engine.load_models()

        x_test = x.iloc[:5].copy()
        x_test.iloc[0, 0] = np.nan
        result = engine.predict(x_test)
        # Row 0 should have NaN prediction
        assert pd.isna(result.iloc[0]["prediction"])
        # Row 1+ should have valid predictions
        assert pd.notna(result.iloc[1]["prediction"])
