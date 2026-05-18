"""Transaction-cost-aware vector backtester.

Simulates portfolio performance with realistic cost modeling:
    - Trading commissions (maker/taker fees)
    - Slippage estimation
    - Funding costs for perpetual futures

All computed vectorially for speed — no event-by-event simulation.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

EPSILON = 1e-8


@dataclass
class CostConfig:
    """Transaction cost configuration.

    Attributes:
        commission_rate: Round-trip commission (e.g., 0.001 = 0.1%).
        slippage_rate: Estimated slippage per trade (e.g., 0.0005).
        funding_rate_col: Column name for funding rates.
        initial_capital: Starting capital in USD.
    """

    commission_rate: float = 0.001
    slippage_rate: float = 0.0005
    funding_rate_col: str = "funding_rate"
    initial_capital: float = 100000.0
    volatility_target: float | None = None
    drawdown_limit: float | None = 0.20  # Stop trading if DD exceeds 20%


class VectorBacktester:
    """Transaction-cost-aware vector backtester.

    Takes position signals and applies realistic cost modeling
    to produce a net equity curve.

    Args:
        config: CostConfig with cost parameters.
    """

    def __init__(
        self,
        config: CostConfig | None = None,
    ) -> None:
        self.config = config or CostConfig()

    def run_backtest(
        self,
        signals: pd.Series,
        close: pd.Series,
        funding_rate: pd.Series | None = None,
    ) -> pd.DataFrame:
        """Execute vectorized backtest.

        Args:
            signals: Position signals (-1, 0, +1) indexed by time.
            close: Close price series.
            funding_rate: Optional funding rate series.

        Returns:
            DataFrame with equity curve and metrics per bar.
        """
        cfg = self.config

        # Align signals and prices
        common_idx = signals.index.intersection(close.index)
        signals = signals.reindex(common_idx).fillna(0)
        close = close.reindex(common_idx)

        # Returns
        returns = close.pct_change().fillna(0)

        # Dynamic Position Sizing (Volatility Targeting or Fixed Fractional)
        # Default fixed fractional sizing (e.g. 100% of capital per trade if risk_target not set)
        position_size = pd.Series(1.0, index=common_idx)
        
        # Simple Volatility Targeting (if we wanted to scale inversely by recent volatility)
        if cfg.volatility_target is not None:
            # 24h rolling volatility
            rolling_vol = returns.rolling(24, min_periods=1).std() * np.sqrt(8760)
            # Scale position size inversely to volatility (cap at max leverage, e.g., 2.0)
            position_size = (cfg.volatility_target / (rolling_vol + EPSILON)).clip(upper=2.0)

        # Apply position sizing to signals
        sized_signals = signals * position_size

        # Position changes (for cost calculation)
        position_changes = sized_signals.diff().fillna(sized_signals.iloc[0])
        trades = position_changes.abs()

        # Strategy returns (before costs)
        strategy_returns = sized_signals.shift(1).fillna(0) * returns

        # Transaction costs
        commission_costs = trades * cfg.commission_rate
        slippage_costs = trades * cfg.slippage_rate

        # Funding costs (only when holding a position)
        funding_costs = pd.Series(0.0, index=common_idx)
        if funding_rate is not None:
            fr = funding_rate.reindex(common_idx).fillna(0)
            # Longs pay positive funding, shorts receive
            funding_costs = sized_signals.shift(1).fillna(0) * fr

        # Net returns
        total_costs = commission_costs + slippage_costs + funding_costs
        net_returns = strategy_returns - total_costs

        # Capital Preservation: Circuit Breaker
        equity = (1 + net_returns).cumprod() * cfg.initial_capital
        
        if cfg.drawdown_limit is not None:
            rolling_max = equity.cummax()
            drawdown = (equity - rolling_max) / (rolling_max + EPSILON)
            
            # Find first index where DD exceeds limit
            breach_mask = drawdown < -cfg.drawdown_limit
            if breach_mask.any():
                breach_idx = breach_mask.idxmax()
                logger.warning("Circuit breaker triggered at %s! Max DD limit (%.1f%%) breached.", breach_idx, cfg.drawdown_limit*100)
                
                # Zero out signals and recalculate equity
                signals.loc[breach_idx:] = 0
                sized_signals.loc[breach_idx:] = 0
                
                # Recalculate costs and net returns after circuit breaker
                position_changes = sized_signals.diff().fillna(sized_signals.iloc[0])
                trades = position_changes.abs()
                strategy_returns = sized_signals.shift(1).fillna(0) * returns
                
                commission_costs = trades * cfg.commission_rate
                slippage_costs = trades * cfg.slippage_rate
                funding_costs = pd.Series(0.0, index=common_idx)
                if funding_rate is not None:
                    fr = funding_rate.reindex(common_idx).fillna(0)
                    funding_costs = sized_signals.shift(1).fillna(0) * fr
                
                total_costs = commission_costs + slippage_costs + funding_costs
                net_returns = strategy_returns - total_costs
                equity = (1 + net_returns).cumprod() * cfg.initial_capital

        result = pd.DataFrame({
            "close": close,
            "signal": signals,
            "returns": returns,
            "strategy_returns": strategy_returns,
            "commission_costs": commission_costs,
            "slippage_costs": slippage_costs,
            "funding_costs": funding_costs,
            "total_costs": total_costs,
            "net_returns": net_returns,
            "equity": equity,
        }, index=common_idx)

        logger.info(
            "Backtest complete: %d bars, %d trades, "
            "final equity: $%.2f",
            len(result),
            int(trades.sum()),
            result["equity"].iloc[-1],
        )

        return result

    def compute_metrics(
        self,
        backtest_result: pd.DataFrame,
    ) -> dict[str, float]:
        """Compute key performance metrics.

        Args:
            backtest_result: Output of run_backtest().

        Returns:
            Dictionary of performance metrics.
        """
        net_ret = backtest_result["net_returns"]
        equity = backtest_result["equity"]

        # Annualization factor (hourly data → yearly)
        ann_factor = np.sqrt(8760)

        total_return = (
            equity.iloc[-1] / equity.iloc[0] - 1
        ) if len(equity) > 0 else 0.0

        sharpe = (
            net_ret.mean() / (net_ret.std() + EPSILON) * ann_factor
        )

        # Max drawdown
        rolling_max = equity.cummax()
        drawdown = (equity - rolling_max) / (rolling_max + EPSILON)
        max_drawdown = float(drawdown.min())

        # Calmar ratio
        years = len(equity) / 8760
        annual_return = (
            (1 + total_return) ** (1 / max(years, EPSILON)) - 1
        )
        calmar = (
            annual_return / (abs(max_drawdown) + EPSILON)
        )

        # Win rate
        trades = net_ret[net_ret != 0]
        win_rate = float(
            (trades > 0).sum() / (len(trades) + EPSILON)
        )

        # Total costs
        total_costs = float(
            backtest_result["total_costs"].sum()
        )

        n_trades = int(
            backtest_result["signal"].diff().fillna(0).abs().sum()
        )

        return {
            "total_return": total_return,
            "annual_return": annual_return,
            "sharpe_ratio": float(sharpe),
            "max_drawdown": max_drawdown,
            "calmar_ratio": float(calmar),
            "win_rate": win_rate,
            "n_trades": n_trades,
            "total_costs": total_costs,
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    rng = np.random.default_rng(42)
    n = 1000
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    close = pd.Series(
        42000 + rng.standard_normal(n).cumsum() * 100,
        index=idx,
    )
    signals = pd.Series(
        rng.choice([-1, 0, 1], n), index=idx
    )
    bt = VectorBacktester()
    result = bt.run_backtest(signals, close)
    metrics = bt.compute_metrics(result)
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
