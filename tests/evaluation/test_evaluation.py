"""Tests for model evaluator."""
from __future__ import annotations

import numpy as np

from src.evaluation.evaluation import ModelEvaluator


class TestClassificationMetrics:
    def test_perfect_predictions(self) -> None:
        y = np.array([1, -1, 0, 1, -1])
        evaluator = ModelEvaluator()
        metrics = evaluator.classification_metrics(y, y)
        assert metrics["accuracy"] == 1.0
        assert metrics["f1_weighted"] == 1.0

    def test_random_predictions(self) -> None:
        rng = np.random.default_rng(42)
        y_true = rng.choice([-1, 0, 1], 100)
        y_pred = rng.choice([-1, 0, 1], 100)
        evaluator = ModelEvaluator()
        metrics = evaluator.classification_metrics(y_true, y_pred)
        assert 0 <= metrics["accuracy"] <= 1
        assert 0 <= metrics["f1_weighted"] <= 1

    def test_with_probabilities(self) -> None:
        rng = np.random.default_rng(42)
        y_true = rng.choice([-1, 0, 1], 50)
        y_pred = y_true.copy()
        y_proba = rng.dirichlet([1, 1, 1], 50)
        evaluator = ModelEvaluator()
        metrics = evaluator.classification_metrics(
            y_true, y_pred, y_proba
        )
        assert "log_loss" in metrics


class TestRegimeConditionalMetrics:
    def test_per_regime_metrics(self) -> None:
        rng = np.random.default_rng(42)
        y_true = rng.choice([-1, 1], 100)
        y_pred = y_true.copy()
        regimes = np.array([0] * 50 + [1] * 30 + [2] * 20)

        evaluator = ModelEvaluator()
        result = evaluator.regime_conditional_metrics(
            y_true, y_pred, regimes
        )
        assert "regime_0" in result
        assert "regime_1" in result
        assert result["regime_0"]["accuracy"] == 1.0


class TestFinancialMetrics:
    def test_combined_report(self) -> None:
        evaluator = ModelEvaluator()
        backtest = {
            "total_return": 0.15,
            "sharpe_ratio": 1.5,
            "max_drawdown": -0.12,
        }
        report = evaluator.financial_metrics(backtest)
        assert "financial" in report
        assert report["financial"]["sharpe_ratio"] == 1.5

    def test_with_regime_analysis(self) -> None:
        evaluator = ModelEvaluator()
        backtest = {"total_return": 0.1}
        regime = {"regime_0": {"accuracy": 0.8, "n_samples": 50}}
        report = evaluator.financial_metrics(backtest, regime)
        assert "regime_analysis" in report
