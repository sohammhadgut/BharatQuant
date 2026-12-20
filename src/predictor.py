"""
Automated Prediction & Factor Attribution Engine for Indian Markets
Performs real-time directional inference at any point of time.
"""

import hashlib
import os
import sys
import logging
from typing import Dict, Any, List, Optional
import pandas as pd

# Add root folder to sys.path
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

try:
    from src.data_ingestion import IndianMarketDataLoader
    from src.factor_engine import IndianMarketFactorEngine
    from src.model_engine import MarketDirectionPredictorModel
except ImportError:
    from data_ingestion import IndianMarketDataLoader
    from factor_engine import IndianMarketFactorEngine
    from model_engine import MarketDirectionPredictorModel

logger = logging.getLogger(__name__)


class LiveIndianMarketPredictor:
    """
    High-level orchestrator that executes the full quant pipeline:
    Data Ingestion -> Multi-Factor Engineering -> Machine Learning Ensemble ->
    Direction Signal + Probabilities + Factor Attribution + Support/Resistance Levels.
    """

    def __init__(self, data_loader: Optional[IndianMarketDataLoader] = None):
        self.loader = data_loader or IndianMarketDataLoader()
        self.factor_engine = IndianMarketFactorEngine()
        self.model_engine = MarketDirectionPredictorModel()

    @staticmethod
    def _build_model_tag(
        ticker: str,
        selected_factors: Optional[List[str]],
        period: str,
        start_date: Optional[str],
        end_date: Optional[str]
    ) -> str:
        """Build a collision-free cache key from ticker, exact factor subset, and horizon."""
        if selected_factors:
            factor_key = ",".join(sorted(set(selected_factors)))
            factor_tag = hashlib.sha256(factor_key.encode("utf-8")).hexdigest()[:8]
        else:
            factor_tag = "all"
        horizon_tag = f"{start_date}_{end_date}" if start_date and end_date else period
        return f"{ticker}_{factor_tag}_{horizon_tag}"

    def get_or_train_model(
        self,
        ticker: str,
        selected_factors: Optional[List[str]] = None,
        period: str = "3y",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        force_retrain: bool = False,
        features_df: Optional[pd.DataFrame] = None
    ) -> MarketDirectionPredictorModel:
        """
        Loads cached model for ticker, or trains a fresh walk-forward ANN with the specified
        factor subset and date range. Optionally reuses precomputed features_df.
        """
        model_tag = self._build_model_tag(ticker, selected_factors, period, start_date, end_date)
        if not force_retrain and self.model_engine.load_model(model_tag):
            return self.model_engine

        logger.info(f"Training fresh quantitative ANN model for {ticker} (range: {start_date or period} to {end_date or 'latest'})...")
        if features_df is None:
            target_df, macro_df = self.loader.fetch_comprehensive_dataset(
                ticker, period=period, start_date=start_date, end_date=end_date, force_refresh=force_retrain
            )
            features_df = self.factor_engine.calculate_factors(target_df, macro_df)

        feat_cols = self.factor_engine.get_feature_column_names(features_df, custom_factors=selected_factors)

        if not feat_cols:
            raise ValueError("No valid features selected for training!")

        self.model_engine.train_and_validate(features_df, feat_cols)
        self.model_engine.save_model(model_tag)
        return self.model_engine

    def explain_factors(self, latest_row: pd.Series) -> Dict[str, List[Dict[str, Any]]]:
        """
        Synthesizes human-readable factor attribution explaining why
        the model is leaning Bullish or Bearish based on current market dynamics.
        """
        bullish_drivers = []
        bearish_drivers = []

        # 1. RSI Factor
        rsi = latest_row.get("rsi_14", float("nan"))
        if pd.notna(rsi):
            if rsi < 35:
                bullish_drivers.append({"factor": "RSI (14)", "value": f"{rsi:.1f}", "desc": "Oversold territory — potential bullish mean-reversion"})
            elif rsi > 65:
                bearish_drivers.append({"factor": "RSI (14)", "value": f"{rsi:.1f}", "desc": "Overbought territory — extended momentum risk"})

        # 2. MACD Factor
        macd_hist = latest_row.get("macd_hist", float("nan"))
        if pd.notna(macd_hist):
            if macd_hist > 0:
                bullish_drivers.append({"factor": "MACD Histogram", "value": "Positive", "desc": "Short-term momentum expanding above signal line"})
            else:
                bearish_drivers.append({"factor": "MACD Histogram", "value": "Negative", "desc": "Bearish momentum divergence below signal line"})

        # 3. EMA Trend (Price vs 50-day EMA)
        dist_50 = latest_row.get("dist_to_ema50", float("nan"))
        if pd.notna(dist_50):
            if dist_50 > 0:
                bullish_drivers.append({"factor": "EMA 50 Trend", "value": f"+{dist_50*100:.1f}%", "desc": "Trading above 50-day moving average (Intermediate Uptrend)"})
            else:
                bearish_drivers.append({"factor": "EMA 50 Trend", "value": f"{dist_50*100:.1f}%", "desc": "Trading below 50-day moving average (Intermediate Downtrend)"})

        # 4. India VIX / Volatility
        vix_lvl = latest_row.get("india_vix_level", float("nan"))
        vix_5d = latest_row.get("india_vix_5d_change", float("nan"))
        if pd.notna(vix_lvl) and pd.notna(vix_5d):
            if vix_5d < -0.05:
                bullish_drivers.append({"factor": "India VIX", "value": f"{vix_lvl:.2f} ({vix_5d*100:+.1f}%)", "desc": "Volatility compressing — supportive for equity rally"})
            elif vix_5d > 0.05:
                bearish_drivers.append({"factor": "India VIX", "value": f"{vix_lvl:.2f} ({vix_5d*100:+.1f}%)", "desc": "Fear gauge spiking — elevated hedging & drawdown risk"})

        # 5. USD / INR Currency
        usdinr_ret = latest_row.get("usdinr_1d_ret", float("nan"))
        if pd.notna(usdinr_ret):
            if usdinr_ret > 0.002:
                bearish_drivers.append({"factor": "USD/INR", "value": f"{usdinr_ret*100:+.2f}%", "desc": "Rupee depreciating — pressure on Foreign Institutional (FII) flows"})
            elif usdinr_ret < -0.002:
                bullish_drivers.append({"factor": "USD/INR", "value": f"{usdinr_ret*100:+.2f}%", "desc": "Rupee strengthening — supportive for foreign capital inflows"})

        # 6. Brent Crude Oil
        crude_ret = latest_row.get("crude_5d_ret", float("nan"))
        if pd.notna(crude_ret):
            if crude_ret > 0.03:
                bearish_drivers.append({"factor": "Crude Oil (5d)", "value": f"{crude_ret*100:+.1f}%", "desc": "Rising crude prices raise Indian import bill and inflation concern"})
            elif crude_ret < -0.03:
                bullish_drivers.append({"factor": "Crude Oil (5d)", "value": f"{crude_ret*100:+.1f}%", "desc": "Easing crude prices reduce trade deficit pressure for India"})

        # 7. Global S&P 500 overnight cues
        sp_ret = latest_row.get("sp500_overnight_ret", float("nan"))
        if pd.notna(sp_ret):
            if sp_ret > 0.005:
                bullish_drivers.append({"factor": "US S&P 500 Cues", "value": f"{sp_ret*100:+.2f}%", "desc": "Positive global risk appetite lead-lag spillover"})
            elif sp_ret < -0.005:
                bearish_drivers.append({"factor": "US S&P 500 Cues", "value": f"{sp_ret*100:+.2f}%", "desc": "Global selloff overnight creates opening headwinds"})

        return {
            "bullish_drivers": bullish_drivers,
            "bearish_drivers": bearish_drivers
        }

    def compute_key_levels(self, high: float, low: float, close: float, atr: float) -> Dict[str, float]:
        """
        Calculates Classic Floor Trader Pivot Points and ATR-based Volatility Bands.
        """
        pivot = (high + low + close) / 3.0
        r1 = (2.0 * pivot) - low
        s1 = (2.0 * pivot) - high
        r2 = pivot + (high - low)
        s2 = pivot - (high - low)

        return {
            "pivot": round(pivot, 2),
            "resistance_1": round(r1, 2),
            "resistance_2": round(r2, 2),
            "support_1": round(s1, 2),
            "support_2": round(s2, 2),
            "atr_stop_loss_dist": round(1.5 * atr, 2)
        }

    def predict_market_direction(
        self,
        ticker: str,
        selected_factors: Optional[List[str]] = None,
        period: str = "3y",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        confidence_threshold: float = 0.55,
        force_refresh: bool = False
    ) -> Dict[str, Any]:
        """
        Executes real-time end-to-end prediction for the specified Indian asset.
        Can be called at any point of time with custom factors and date ranges.
        """
        # 1. Fetch market data and aligned macro data
        target_df, macro_df = self.loader.fetch_comprehensive_dataset(
            ticker, period=period, start_date=start_date, end_date=end_date, force_refresh=force_refresh
        )

        if target_df.empty:
            raise ValueError(f"Unable to fetch market data for {ticker}")

        # 2. Get live real-time snapshot
        live_snapshot = self.loader.get_live_market_snapshot(ticker, force_refresh=force_refresh)

        # 3. Calculate factor matrix once and reuse it for training & inference
        features_df = self.factor_engine.calculate_factors(target_df, macro_df)
        latest_row = features_df.iloc[-1]

        # 4. Load or train model with selected factors and date range
        model = self.get_or_train_model(
            ticker=ticker,
            selected_factors=selected_factors,
            period=period,
            start_date=start_date,
            end_date=end_date,
            force_retrain=force_refresh,
            features_df=features_df
        )

        # 5. Run ML inference
        pred_dict = model.predict_latest(latest_row, confidence_threshold=confidence_threshold)

        # 6. Extract factor attribution explanation
        attribution = self.explain_factors(latest_row)

        # 7. Compute support, resistance, and risk bounds
        c_val = float(target_df["Close"].iloc[-1])
        h_val = float(target_df["High"].iloc[-1]) if "High" in target_df.columns else c_val
        l_val = float(target_df["Low"].iloc[-1]) if "Low" in target_df.columns else c_val
        atr_val = float(latest_row.get("atr_pct", 0.015) * c_val)

        levels = self.compute_key_levels(h_val, l_val, c_val, atr_val)

        # 8. Macro climate rating
        vix_lvl = float(latest_row.get("india_vix_level", 14.5))
        if vix_lvl < 13.0:
            regime = "Low Volatility Bullish Bias"
        elif vix_lvl <= 18.0:
            regime = "Normal Trading Regime"
        elif vix_lvl <= 24.0:
            regime = "Elevated Volatility Caution"
        else:
            regime = "Extreme Volatility / High Risk"

        return {
            "ticker": ticker,
            "timestamp": live_snapshot.get("timestamp"),
            "current_price": live_snapshot.get("current_price", c_val),
            "pct_change": live_snapshot.get("pct_change", 0.0),
            "signal": pred_dict["signal"],
            "confidence_pct": pred_dict["confidence_pct"],
            "prob_bullish": pred_dict["prob_bullish"],
            "prob_bearish": pred_dict["prob_bearish"],
            "market_regime": regime,
            "levels": levels,
            "attribution": attribution,
            "model_metrics": model.metrics,
            "macro_snapshot": live_snapshot.get("macro_snapshot", {})
        }


if __name__ == "__main__":
    predictor = LiveIndianMarketPredictor()
    prediction = predictor.predict_market_direction("^NSEI")

    print("\n" + "="*50)
    print(f"MARKET DIRECTION PREDICTION: {prediction['ticker']}")
    print("="*50)
    print(f"Timestamp:       {prediction['timestamp']}")
    print(f"Current Price:   INR {prediction['current_price']:,.2f} ({prediction['pct_change']:+.2f}%)")
    print(f"Direction:       {prediction['signal']} (Confidence: {prediction['confidence_pct']}%)")
    print(f"Bullish Prob:    {prediction['prob_bullish']}%  |  Bearish Prob: {prediction['prob_bearish']}%")
    print(f"Market Regime:   {prediction['market_regime']}")
    print(f"Key Levels:      Support 1: INR {prediction['levels']['support_1']:,.2f} | Resistance 1: INR {prediction['levels']['resistance_1']:,.2f}")
    print("\nKey Bullish Drivers:")
    for b in prediction["attribution"]["bullish_drivers"]:
        print(f"  + {b['factor']}: {b['desc']}")
    print("\nKey Bearish Drivers:")
    for b in prediction["attribution"]["bearish_drivers"]:
        print(f"  - {b['factor']}: {b['desc']}")
    print("="*50)
