"""Tests for vector backtester."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.vector_backtester import CostConfig, VectorBacktester


@staticmethod
def _make_test_data(
    n: int = 500,
) -> tuple[pd.Series, pd.Series]:
    """Create test signals and prices."""
    rng = np.random.default_rng(42)
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    close = pd.Series(
        42000.0 + rng.standard_normal(n).cumsum() * 100,
        index=idx,
    )
    signals = pd.Series(
        rng.choice([-1, 0, 1], n), index=idx
    )
    return signals, close


class TestVectorBacktester:
    def test_output_columns(self) -> None:
        signals, close = _make_test_data()
        bt = VectorBacktester()
        result = bt.run_backtest(signals, close)
        expected = {
            "close", "signal", "returns", "strategy_returns",
            "commission_costs", "slippage_costs", "funding_costs",
            "total_costs", "net_returns", "equity",
        }
        assert expected.issubset(set(result.columns))

    def test_equity_starts_at_initial_capital(self) -> None:
        signals, close = _make_test_data()
        cfg = CostConfig(initial_capital=50000.0)
        bt = VectorBacktester(config=cfg)
        result = bt.run_backtest(signals, close)
        # First equity value should be near initial capital
        assert abs(result["equity"].iloc[0] - 50000) < 5000

    def test_costs_non_negative(self) -> None:
        signals, close = _make_test_data()
        bt = VectorBacktester()
        result = bt.run_backtest(signals, close)
        assert (result["commission_costs"] >= 0).all()
        assert (result["slippage_costs"] >= 0).all()

    def test_zero_signal_no_returns(self) -> None:
        idx = pd.date_range(
            "2024-01-01", periods=50, freq="h", tz="UTC"
        )
        close = pd.Series(np.ones(50) * 100, index=idx)
        signals = pd.Series(np.zeros(50), index=idx)

        bt = VectorBacktester()
        result = bt.run_backtest(signals, close)
        assert (result["strategy_returns"] == 0).all()

    def test_with_funding_rate(self) -> None:
        signals, close = _make_test_data()
        rng = np.random.default_rng(42)
        funding = pd.Series(
            rng.uniform(-0.001, 0.001, len(signals)),
            index=signals.index,
        )
        bt = VectorBacktester()
        result = bt.run_backtest(signals, close, funding_rate=funding)
        assert "funding_costs" in result.columns


class TestComputeMetrics:
    def test_metrics_keys(self) -> None:
        signals, close = _make_test_data()
        bt = VectorBacktester()
        result = bt.run_backtest(signals, close)
        metrics = bt.compute_metrics(result)
        expected_keys = {
            "total_return", "annual_return", "sharpe_ratio",
            "max_drawdown", "calmar_ratio", "win_rate",
            "n_trades", "total_costs",
        }
        assert expected_keys == set(metrics.keys())

    def test_max_drawdown_negative(self) -> None:
        signals, close = _make_test_data()
        bt = VectorBacktester()
        result = bt.run_backtest(signals, close)
        metrics = bt.compute_metrics(result)
        assert metrics["max_drawdown"] <= 0

    def test_total_costs_positive(self) -> None:
        signals, close = _make_test_data()
        bt = VectorBacktester()
        result = bt.run_backtest(signals, close)
        metrics = bt.compute_metrics(result)
        assert metrics["total_costs"] >= 0
