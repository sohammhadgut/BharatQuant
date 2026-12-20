"""
Multi-Factor Quantitative Engine for Indian Stock Market
Computes Technical, Volatility, Macro, and Volume factor families.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Optional


class IndianMarketFactorEngine:
    """
    Computes a wide array of quantitative factors specifically tailored
    for Indian equities and indices, fusing price action with domestic volatility
    (India VIX) and global macro drivers (USD/INR, Crude, Gold, S&P 500).
    """

    @staticmethod
    def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
        """Relative Strength Index (RSI) using Wilder's exponential smoothing."""
        delta = series.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(alpha=1/period, adjust=False, min_periods=period).mean()
        avg_loss = loss.ewm(alpha=1/period, adjust=False, min_periods=period).mean()
        rs = avg_gain / (avg_loss + 1e-9)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        return rsi

    @staticmethod
    def compute_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """Average True Range (ATR)."""
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.ewm(alpha=1/period, adjust=False, min_periods=period).mean()
        return atr

    @staticmethod
    def compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Average Directional Index (ADX) & Directional Movement."""
        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm = np.where((plus_dm > minus_dm) & (plus_dm > 0), plus_dm, 0.0)
        minus_dm = np.where((minus_dm > plus_dm) & (minus_dm > 0), minus_dm, 0.0)

        plus_dm = pd.Series(plus_dm, index=high.index)
        minus_dm = pd.Series(minus_dm, index=high.index)

        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        tr_smooth = tr.ewm(alpha=1/period, adjust=False).mean()
        plus_di = 100 * (plus_dm.ewm(alpha=1/period, adjust=False).mean() / (tr_smooth + 1e-9))
        minus_di = 100 * (minus_dm.ewm(alpha=1/period, adjust=False).mean() / (tr_smooth + 1e-9))

        dx = 100 * ((plus_di - minus_di).abs() / ((plus_di + minus_di) + 1e-9))
        adx = dx.ewm(alpha=1/period, adjust=False).mean()
        return adx, plus_di, minus_di

    def calculate_factors(
        self,
        target_df: pd.DataFrame,
        macro_df: pd.DataFrame,
        target_horizon: int = 1,
        neutral_threshold: float = 0.0015
    ) -> pd.DataFrame:
        """
        Synthesize all factor families into a unified feature matrix.
        Includes future target calculation for training and validation.

        Parameters:
            target_df: OHLCV dataframe of the target Indian stock or index.
            macro_df: Aligned dataframe of macro drivers.
            target_horizon: Days ahead to predict (default: 1 day).
            neutral_threshold: Return threshold to distinguish clear direction from noise.
        """
        df = target_df.copy()
        c = df["Close"]
        h = df["High"] if "High" in df.columns else c
        l = df["Low"] if "Low" in df.columns else c
        o = df["Open"] if "Open" in df.columns else c
        v = df["Volume"] if "Volume" in df.columns else pd.Series(0, index=df.index)

        features = pd.DataFrame(index=df.index)

        # ==========================================
        # 1. Price Action & Momentum Factors
        # ==========================================
        features["rsi_14"] = self.compute_rsi(c, period=14)
        features["rsi_7"] = self.compute_rsi(c, period=7)

        # MACD (12, 26, 9)
        ema_12 = c.ewm(span=12, adjust=False).mean()
        ema_26 = c.ewm(span=26, adjust=False).mean()
        macd = ema_12 - ema_26
        macd_signal = macd.ewm(span=9, adjust=False).mean()
        features["macd"] = macd / (c + 1e-9)
        features["macd_signal"] = macd_signal / (c + 1e-9)
        features["macd_hist"] = (macd - macd_signal) / (c + 1e-9)

        # Moving Averages & Trend Crossings
        ema_9 = c.ewm(span=9, adjust=False).mean()
        ema_21 = c.ewm(span=21, adjust=False).mean()
        ema_50 = c.ewm(span=50, adjust=False).mean()
        ema_200 = c.ewm(span=200, adjust=False).mean()

        features["ema_9_21_ratio"] = (ema_9 - ema_21) / (c + 1e-9)
        features["ema_50_200_ratio"] = (ema_50 - ema_200) / (c + 1e-9)
        features["dist_to_ema50"] = (c - ema_50) / (ema_50 + 1e-9)
        features["dist_to_ema200"] = (c - ema_200) / (ema_200 + 1e-9)

        # Bollinger Bands (20, 2)
        sma_20 = c.rolling(window=20).mean()
        std_20 = c.rolling(window=20).std()
        bb_upper = sma_20 + (2.0 * std_20)
        bb_lower = sma_20 - (2.0 * std_20)
        features["bb_percent_b"] = (c - bb_lower) / ((bb_upper - bb_lower) + 1e-9)
        features["bb_bandwidth"] = (bb_upper - bb_lower) / (sma_20 + 1e-9)

        # Stochastic Oscillator (14, 3)
        low_14 = l.rolling(window=14).min()
        high_14 = h.rolling(window=14).max()
        stoch_k = 100.0 * ((c - low_14) / ((high_14 - low_14) + 1e-9))
        features["stoch_k"] = stoch_k
        features["stoch_d"] = stoch_k.rolling(window=3).mean()

        # Returns & Momentum (Multi-horizon)
        features["ret_1d"] = c.pct_change(1)
        features["ret_3d"] = c.pct_change(3)
        features["ret_5d"] = c.pct_change(5)
        features["ret_10d"] = c.pct_change(10)
        features["ret_20d"] = c.pct_change(20)

        # Trend Strength (ADX)
        adx, p_di, m_di = self.compute_adx(h, l, c, period=14)
        features["adx_14"] = adx
        features["di_diff"] = (p_di - m_di) / 100.0

        # Intraday Candle Anatomy (Day range and body position)
        day_range = (h - l).replace(0, 1e-9)
        features["candle_body_pos"] = (c - o) / day_range
        features["upper_shadow"] = (h - np.maximum(c, o)) / day_range
        features["lower_shadow"] = (np.minimum(c, o) - l) / day_range

        # ==========================================
        # 2. Volatility & Fear Factors
        # ==========================================
        atr_14 = self.compute_atr(h, l, c, period=14)
        features["atr_pct"] = atr_14 / (c + 1e-9)
        features["realized_vol_20"] = c.pct_change(1).rolling(20).std() * np.sqrt(252)

        # India VIX factors
        if "india_vix" in macro_df.columns:
            vix = macro_df["india_vix"]
            features["india_vix_level"] = vix
            features["india_vix_1d_change"] = vix.pct_change(1)
            features["india_vix_5d_change"] = vix.pct_change(5)
            features["vix_vs_sma20"] = (vix - vix.rolling(20).mean()) / (vix.rolling(20).std() + 1e-9)

        # ==========================================
        # 3. Macro & Cross-Asset Spillover Factors
        # ==========================================
        if "usd_inr" in macro_df.columns:
            inr = macro_df["usd_inr"]
            features["usdinr_1d_ret"] = inr.pct_change(1)
            features["usdinr_5d_ret"] = inr.pct_change(5)

        if "crude_oil" in macro_df.columns:
            crude = macro_df["crude_oil"]
            features["crude_1d_ret"] = crude.pct_change(1)
            features["crude_5d_ret"] = crude.pct_change(5)

        if "gold" in macro_df.columns:
            gold = macro_df["gold"]
            features["gold_1d_ret"] = gold.pct_change(1)
            features["gold_5d_ret"] = gold.pct_change(5)

        if "us_10y_yield" in macro_df.columns:
            us10y = macro_df["us_10y_yield"]
            features["us10y_1d_change"] = us10y.diff(1)

        if "sp500" in macro_df.columns:
            sp = macro_df["sp500"]
            # S&P 500 overnight cue (lagged by 1 day strictly to ensure zero lookahead)
            features["sp500_overnight_ret"] = sp.pct_change(1).shift(1)

        # Alpha relative to NIFTY 50 (if analyzing an individual stock)
        if "nifty_benchmark" in macro_df.columns:
            nifty_ret_5d = macro_df["nifty_benchmark"].pct_change(5)
            features["relative_alpha_5d"] = features["ret_5d"] - nifty_ret_5d

        # ==========================================
        # 4. Volume & Liquidity Flow Factors
        # ==========================================
        if v.sum() > 0:
            vol_sma20 = v.rolling(20).mean()
            features["volume_ratio_20"] = v / (vol_sma20 + 1e-9)

            # On-Balance Volume (OBV)
            obv_direction = np.sign(c.diff().fillna(0))
            obv = (obv_direction * v).cumsum()
            features["obv_slope_5d"] = (obv - obv.shift(5)) / (v.rolling(5).sum() + 1e-9)
        else:
            features["volume_ratio_20"] = 1.0
            features["obv_slope_5d"] = 0.0

        # ==========================================
        # 5. Statistical Distribution Factors
        # ==========================================
        features["rolling_skew_20"] = c.pct_change(1).rolling(20).skew()
        features["rolling_kurt_20"] = c.pct_change(1).rolling(20).kurt()

        # Distance from 52-week High (252 trading days)
        high_52w = c.rolling(window=252, min_periods=50).max()
        features["dist_from_52w_high"] = (c - high_52w) / (high_52w + 1e-9)

        # ==========================================
        # Target Generation (strictly forward looking)
        # ==========================================
        # Target: Forward return over `target_horizon` days
        fwd_return = c.shift(-target_horizon) / c - 1.0
        features["fwd_return"] = fwd_return

        # Directional Label:
        #  1: Bullish (return > +neutral_threshold)
        # -1: Bearish (return < -neutral_threshold)
        #  0: Neutral (choppy / flat within threshold)
        conditions = [
            (fwd_return > neutral_threshold),
            (fwd_return < -neutral_threshold)
        ]
        choices = [1, -1]
        features["direction_label"] = np.select(conditions, choices, default=0)

        # Binary label for standard probabilistic binary classification (1: Up/Flat, 0: Down)
        features["binary_label"] = np.where(fwd_return > 0, 1, 0)

        # Store raw price components for reference
        features["Close"] = c
        features["Open"] = o
        features["High"] = h
        features["Low"] = l
        features["Volume"] = v

        return features

    @staticmethod
    def get_factor_families() -> Dict[str, List[str]]:
        """
        Returns categorized factor families for user selection.
        """
        return {
            "Price Action & Momentum": [
                "rsi_14", "rsi_7", "macd", "macd_signal", "macd_hist",
                "ema_9_21_ratio", "ema_50_200_ratio", "dist_to_ema50", "dist_to_ema200",
                "bb_percent_b", "bb_bandwidth", "stoch_k", "stoch_d",
                "ret_1d", "ret_3d", "ret_5d", "ret_10d", "ret_20d",
                "adx_14", "di_diff"
            ],
            "Domestic Volatility & India VIX": [
                "india_vix_level", "india_vix_1d_change", "india_vix_5d_change", "vix_vs_sma20",
                "atr_pct", "realized_vol_20"
            ],
            "Macro & Cross-Asset Drivers": [
                "usdinr_1d_ret", "usdinr_5d_ret",
                "crude_1d_ret", "crude_5d_ret",
                "gold_1d_ret", "gold_5d_ret",
                "us10y_1d_change",
                "sp500_overnight_ret",
                "relative_alpha_5d"
            ],
            "Volume & Liquidity Flow": [
                "volume_ratio_20", "obv_slope_5d"
            ],
            "Statistical & Candlestick Anatomy": [
                "candle_body_pos", "upper_shadow", "lower_shadow",
                "rolling_skew_20", "rolling_kurt_20", "dist_from_52w_high"
            ]
        }

    def get_feature_column_names(
        self,
        factor_df: pd.DataFrame,
        selected_families: Optional[List[str]] = None,
        custom_factors: Optional[List[str]] = None
    ) -> List[str]:
        """
        Returns clean ML feature column names, optionally filtered by selected factor families or custom factors.
        """
        exclude = {
            "fwd_return", "direction_label", "binary_label",
            "Close", "Open", "High", "Low", "Volume"
        }
        all_cols = [col for col in factor_df.columns if col not in exclude]

        if custom_factors:
            return [c for c in custom_factors if c in all_cols]

        if selected_families:
            families = self.get_factor_families()
            allowed = set()
            for fam in selected_families:
                allowed.update(families.get(fam, []))
            return [c for c in all_cols if c in allowed]

        return all_cols


if __name__ == "__main__":
    from data_ingestion import IndianMarketDataLoader

    loader = IndianMarketDataLoader()
    target_df, macro_df = loader.fetch_comprehensive_dataset("^NSEI", period="1y")

    engine = IndianMarketFactorEngine()
    features = engine.calculate_factors(target_df, macro_df)
    feat_cols = engine.get_feature_column_names(features)

    print(f"Calculated {len(feat_cols)} quantitative factors:")
    print(feat_cols[:10], "... (and more)")
    print(f"Total Rows: {len(features)}, Clean Rows without NaN: {len(features.dropna())}")
