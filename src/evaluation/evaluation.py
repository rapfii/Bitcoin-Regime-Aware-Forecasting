"""Regime-aware financial evaluation metrics and visualization."""
from __future__ import annotations

import logging

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Comprehensive model evaluation with regime analysis.

    Computes classification metrics, financial metrics, and
    regime-conditional performance analysis.
    """

    def classification_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray | None = None,
    ) -> dict[str, float]:
        """Compute classification performance metrics.

        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            y_proba: Predicted probabilities (optional).

        Returns:
            Dictionary of metrics.
        """
        metrics: dict[str, float] = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "f1_weighted": float(
                f1_score(y_true, y_pred, average="weighted",
                         zero_division=0)
            ),
            "precision_weighted": float(
                precision_score(y_true, y_pred, average="weighted",
                                zero_division=0)
            ),
            "recall_weighted": float(
                recall_score(y_true, y_pred, average="weighted",
                             zero_division=0)
            ),
        }

        if y_proba is not None:
            try:
                metrics["log_loss"] = float(
                    log_loss(y_true, y_proba, labels=[-1, 0, 1])
                )
            except ValueError:
                metrics["log_loss"] = float("nan")

        return metrics

    def regime_conditional_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        regimes: np.ndarray,
    ) -> dict[str, dict[str, float]]:
        """Compute metrics conditional on regime state.

        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            regimes: Regime state for each sample.

        Returns:
            Dict mapping regime -> metrics dict.
        """
        result: dict[str, dict[str, float]] = {}
        for regime in sorted(set(regimes)):
            mask = regimes == regime
            if mask.sum() < 2:
                continue
            result[f"regime_{regime}"] = {
                "accuracy": float(
                    accuracy_score(y_true[mask], y_pred[mask])
                ),
                "f1_weighted": float(
                    f1_score(
                        y_true[mask], y_pred[mask],
                        average="weighted", zero_division=0,
                    )
                ),
                "n_samples": int(mask.sum()),
            }
        return result

    def financial_metrics(
        self,
        backtest_metrics: dict[str, float],
        regime_metrics: dict[str, dict[str, float]] | None = None,
        net_returns: pd.Series | None = None,
        baseline_returns: pd.Series | None = None,
    ) -> dict[str, object]:
        """Aggregate financial and regime metrics, with statistical testing.

        Args:
            backtest_metrics: From VectorBacktester.compute_metrics.
            regime_metrics: From regime_conditional_metrics.
            net_returns: Series of net strategy returns (for significance testing).
            baseline_returns: Series of baseline returns (e.g., Buy & Hold).

        Returns:
            Combined evaluation report.
        """
        report: dict[str, object] = {
            "financial": backtest_metrics,
        }

        # Calculate significance if returns are provided
        if net_returns is not None and len(net_returns) > 0:
            ann_factor = np.sqrt(8760)
            
            # Sortino Ratio
            downside_returns = net_returns[net_returns < 0]
            downside_std = downside_returns.std() if len(downside_returns) > 0 else 1e-8
            sortino = (net_returns.mean() / downside_std) * ann_factor
            
            # Profit Factor & Expectancy
            winning_trades = net_returns[net_returns > 0]
            losing_trades = net_returns[net_returns < 0]
            gross_profit = winning_trades.sum()
            gross_loss = abs(losing_trades.sum())
            profit_factor = gross_profit / (gross_loss + 1e-8)
            expectancy = net_returns[net_returns != 0].mean() if len(net_returns[net_returns != 0]) > 0 else 0
            
            report["financial"]["sortino_ratio"] = float(sortino)
            report["financial"]["profit_factor"] = float(profit_factor)
            report["financial"]["expectancy"] = float(expectancy)

            # Bootstrapped Sharpe Confidence Interval
            np.random.seed(42)
            n_bootstraps = 1000
            sharpes = []
            ret_vals = net_returns.values
            for _ in range(n_bootstraps):
                sample = np.random.choice(ret_vals, size=len(ret_vals), replace=True)
                s_std = sample.std()
                if s_std > 0:
                    sharpes.append((sample.mean() / s_std) * ann_factor)
            
            if sharpes:
                report["financial"]["sharpe_95_ci_lower"] = float(np.percentile(sharpes, 2.5))
                report["financial"]["sharpe_95_ci_upper"] = float(np.percentile(sharpes, 97.5))

            # Alpha against Baseline (Mann-Whitney U or simple return diff)
            if baseline_returns is not None:
                common_idx = net_returns.index.intersection(baseline_returns.index)
                if len(common_idx) > 0:
                    strat_ret = net_returns.loc[common_idx]
                    base_ret = baseline_returns.loc[common_idx]
                    report["baseline_comparison"] = {
                        "strategy_total_return": float((1 + strat_ret).cumprod().iloc[-1] - 1),
                        "baseline_total_return": float((1 + base_ret).cumprod().iloc[-1] - 1),
                        "alpha_annualized": float((strat_ret.mean() - base_ret.mean()) * 8760)
                    }

        if regime_metrics:
            report["regime_analysis"] = regime_metrics
        return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    rng = np.random.default_rng(42)
    y_true = rng.choice([-1, 0, 1], 200)
    y_pred = y_true.copy()
    y_pred[rng.random(200) < 0.3] = rng.choice([-1, 0, 1], 200)[
        rng.random(200) < 0.3
    ]

    evaluator = ModelEvaluator()
    metrics = evaluator.classification_metrics(y_true, y_pred)
    print(f"Metrics: {metrics}")
