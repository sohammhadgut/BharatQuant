"""
Strategy Backtesting Module for Indian Market Directional Predictions
Simulates quantitative trading signals vs Benchmark Buy-and-Hold.
"""

import os
import sys
from typing import Dict, Any
import numpy as np
import pandas as pd

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

try:
    from src.model_engine import MarketDirectionPredictorModel
except ImportError:
    from model_engine import MarketDirectionPredictorModel


class DirectionalStrategyBacktester:
    """
    Backtests an automated quantitative trading system guided by the
    ML Directional Ensemble predictions on historical Indian market data.
    """

    def __init__(
        self,
        transaction_cost_pct: float = 0.0005,  # 0.05% per trade (slippage + STT/brokerage)
        risk_free_rate_pct: float = 0.065       # 6.5% Indian RBI baseline risk-free rate
    ):
        self.tx_cost = transaction_cost_pct
        self.rf_rate = risk_free_rate_pct

    def run_backtest(
        self,
        features_df: pd.DataFrame,
        model_engine: MarketDirectionPredictorModel,
        confidence_threshold: float = 0.52
    ) -> Dict[str, Any]:
        """
        Executes a historical simulation using a supplied model with a causal
        1-day execution shift and transaction costs. Note: when passed a model
        fitted on the full window, the resulting curve reflects in-sample fit
        rather than strictly out-of-sample walk-forward trading performance.
        """
        feature_cols = model_engine.feature_names
        valid_df = features_df.dropna(subset=feature_cols).copy()

        if len(valid_df) < 50:
            raise ValueError("Insufficient data to backtest.")

        # Re-index features
        X_df = valid_df[feature_cols]
        X_imp = model_engine.imputer.transform(X_df)
        X_scaled = model_engine.scaler.transform(X_imp)

        # Get historical probability predictions from ANN
        model = getattr(model_engine, "ann_model", None) or getattr(model_engine, "ensemble", None)
        if model is None:
            raise ValueError("Provided model_engine has no trained model loaded.")
        probs = model.predict_proba(X_scaled)
        prob_bullish = probs[:, 1]

        # Long-only strategy: enter when bullish probability clears threshold, else stay in cash
        positions = np.where(prob_bullish >= confidence_threshold, 1.0, 0.0)

        valid_df["signal_bull_prob"] = prob_bullish
        valid_df["position"] = positions

        # Shift position by 1 day to execute at next open/close (strictly causal)
        valid_df["active_position"] = valid_df["position"].shift(1).fillna(0)

        # Calculate asset daily returns
        valid_df["asset_return"] = valid_df["Close"].pct_change().fillna(0)

        # Transaction costs on position changes
        position_changes = valid_df["active_position"].diff().abs().fillna(0)
        costs = position_changes * self.tx_cost

        # Strategy daily return
        valid_df["strategy_return"] = (valid_df["active_position"] * valid_df["asset_return"]) - costs

        # Cumulative returns
        valid_df["cum_benchmark"] = (1.0 + valid_df["asset_return"]).cumprod()
        valid_df["cum_strategy"] = (1.0 + valid_df["strategy_return"]).cumprod()

        # Performance Statistics
        n_days = len(valid_df)
        total_strategy_ret = (valid_df["cum_strategy"].iloc[-1] - 1.0) * 100.0
        total_bench_ret = (valid_df["cum_benchmark"].iloc[-1] - 1.0) * 100.0

        years = max(n_days / 252.0, 0.1)
        cagr_strat = ((valid_df["cum_strategy"].iloc[-1]) ** (1.0 / years) - 1.0) * 100.0
        cagr_bench = ((valid_df["cum_benchmark"].iloc[-1]) ** (1.0 / years) - 1.0) * 100.0

        strat_vol = valid_df["strategy_return"].std() * np.sqrt(252) * 100.0
        bench_vol = valid_df["asset_return"].std() * np.sqrt(252) * 100.0

        # Sharpe Ratio (daily excess return annualized)
        daily_rf = (1.0 + self.rf_rate) ** (1/252) - 1.0
        excess_daily_strat = valid_df["strategy_return"] - daily_rf
        sharpe_strat = (excess_daily_strat.mean() / (valid_df["strategy_return"].std() + 1e-9)) * np.sqrt(252)

        excess_daily_bench = valid_df["asset_return"] - daily_rf
        sharpe_bench = (excess_daily_bench.mean() / (valid_df["asset_return"].std() + 1e-9)) * np.sqrt(252)

        # Maximum Drawdown
        strat_peak = valid_df["cum_strategy"].cummax()
        strat_dd = (valid_df["cum_strategy"] - strat_peak) / strat_peak
        max_strat_dd = strat_dd.min() * 100.0

        bench_peak = valid_df["cum_benchmark"].cummax()
        bench_dd = (valid_df["cum_benchmark"] - bench_peak) / bench_peak
        max_bench_dd = bench_dd.min() * 100.0

        # Win Rate
        trade_days = valid_df[valid_df["active_position"] > 0]
        win_rate = (len(trade_days[trade_days["asset_return"] > 0]) / max(len(trade_days), 1)) * 100.0

        metrics = {
            "strategy_total_return_pct": round(total_strategy_ret, 2),
            "benchmark_total_return_pct": round(total_bench_ret, 2),
            "strategy_cagr_pct": round(cagr_strat, 2),
            "benchmark_cagr_pct": round(cagr_bench, 2),
            "strategy_volatility_pct": round(strat_vol, 2),
            "benchmark_volatility_pct": round(bench_vol, 2),
            "strategy_sharpe": round(sharpe_strat, 2),
            "benchmark_sharpe": round(sharpe_bench, 2),
            "strategy_max_drawdown_pct": round(max_strat_dd, 2),
            "benchmark_max_drawdown_pct": round(max_bench_dd, 2),
            "win_rate_pct": round(win_rate, 2),
            "trading_days": n_days,
            "exposure_pct": round((valid_df["active_position"] > 0).mean() * 100.0, 1)
        }

        return {
            "metrics": metrics,
            "simulation_df": valid_df[["Close", "active_position", "cum_benchmark", "cum_strategy"]]
        }


if __name__ == "__main__":
    from data_ingestion import IndianMarketDataLoader
    from factor_engine import IndianMarketFactorEngine
    from model_engine import MarketDirectionPredictorModel

    loader = IndianMarketDataLoader()
    target_df, macro_df = loader.fetch_comprehensive_dataset("^NSEI", period="2y")

    engine = IndianMarketFactorEngine()
    features = engine.calculate_factors(target_df, macro_df)
    feat_cols = engine.get_feature_column_names(features)

    model_engine = MarketDirectionPredictorModel()
    model_engine.load_model("^NSEI")

    backtester = DirectionalStrategyBacktester()
    res = backtester.run_backtest(features, model_engine)

    print("\n" + "="*50)
    print("BACKTEST STRATEGY REPORT (NIFTY 50)")
    print("="*50)
    for k, v in res["metrics"].items():
        print(f"  {k:30s}: {v}")
    print("="*50)
