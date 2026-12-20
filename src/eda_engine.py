"""
Investigative Data Science & Quantitative Analytics Engine
Statistical analysis, correlation dynamics, risk metrics, factor regression, and seasonality.
"""

from typing import Dict, Any
import numpy as np
import pandas as pd
from scipy import stats


class InvestigativeDataScienceEngine:
    """
    Provides deep exploratory data science tools for quantitative market analysis:
    - Statistical distribution & fat-tail risk (Skewness, Kurtosis, VaR, CVaR)
    - Cross-asset correlation & rolling correlation regimes
    - Single-factor regression & Information Coefficient (IC) vs forward return
    - Calendar seasonality (Day-of-week, Month-of-year)
    """

    @staticmethod
    def compute_distribution_stats(returns: pd.Series) -> Dict[str, Any]:
        """
        Computes core statistical distribution properties and risk metrics.
        """
        clean_ret = returns.dropna()
        if len(clean_ret) < 20:
            return {}

        mean_ret = float(clean_ret.mean())
        std_ret = float(clean_ret.std())
        skewness = float(clean_ret.skew())
        kurt = float(clean_ret.kurtosis())  # Fisher excess kurtosis (Normal = 0)

        # Normality test (Jarque-Bera)
        jb_stat, jb_p_val = stats.jarque_bera(clean_ret)

        # Value at Risk (VaR) & Expected Shortfall (CVaR)
        var_95 = float(np.percentile(clean_ret, 5))
        var_99 = float(np.percentile(clean_ret, 1))
        cvar_95 = float(clean_ret[clean_ret <= var_95].mean())
        cvar_99 = float(clean_ret[clean_ret <= var_99].mean())

        # Annualized metrics
        ann_return = ((1.0 + mean_ret) ** 252 - 1.0) * 100.0
        ann_vol = std_ret * np.sqrt(252) * 100.0

        return {
            "mean_daily_return_pct": round(mean_ret * 100.0, 3),
            "annualized_return_pct": round(ann_return, 2),
            "annualized_volatility_pct": round(ann_vol, 2),
            "skewness": round(skewness, 3),
            "kurtosis": round(kurt, 3),
            "jarque_bera_stat": round(float(jb_stat), 2),
            "is_normal": bool(jb_p_val > 0.05),
            "var_95_pct": round(var_95 * 100.0, 2),
            "var_99_pct": round(var_99 * 100.0, 2),
            "cvar_95_pct": round(cvar_95 * 100.0, 2),
            "cvar_99_pct": round(cvar_99 * 100.0, 2),
            "count": len(clean_ret)
        }

    @staticmethod
    def compute_correlation_matrix(
        target_df: pd.DataFrame,
        macro_df: pd.DataFrame,
        target_label: str = "Target",
        method: str = "pearson"
    ) -> pd.DataFrame:
        """
        Computes pairwise correlation matrix between target stock returns and macro factors
        with clean readable labels.
        """
        combined = pd.DataFrame(index=target_df.index)
        combined[target_label] = target_df["Close"].pct_change()

        label_map = {
            "india_vix": "India VIX",
            "usd_inr": "USD/INR",
            "crude_oil": "Brent Crude",
            "gold": "Gold",
            "us_10y_yield": "US 10Y Yield",
            "sp500": "S&P 500",
            "nifty_benchmark": "NIFTY 50"
        }

        for col in macro_df.columns:
            clean_name = label_map.get(col, col.replace("_", " ").title())
            combined[clean_name] = macro_df[col].pct_change()

        clean_combined = combined.dropna()
        corr = clean_combined.corr(method=method).fillna(0.0)
        return corr.round(3)

    @staticmethod
    def compute_factor_rank_ic_table(features_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculates the Spearman Information Coefficient (Rank IC), OLS R^2,
        and statistical significance p-value across all quantitative factors.
        """
        if "fwd_return" not in features_df.columns:
            return pd.DataFrame()

        exclude = {"fwd_return", "direction_label", "binary_label", "Close", "Open", "High", "Low", "Volume"}
        factor_cols = [c for c in features_df.columns if c not in exclude]

        records = []
        for feat in factor_cols:
            sub = features_df[[feat, "fwd_return"]].dropna()
            if len(sub) < 30 or sub[feat].nunique() < 2 or sub["fwd_return"].nunique() < 2:
                continue
            r_val, p_val = stats.spearmanr(sub[feat], sub["fwd_return"])
            slope, intercept, r_lin, p_lin, _ = stats.linregress(sub[feat], sub["fwd_return"])
            records.append({
                "Factor": feat,
                "Information Coefficient (IC)": round(float(r_val), 4),
                "Linear R²": round(float(r_lin ** 2), 4),
                "Slope (β)": round(float(slope), 4),
                "p-value": round(float(p_val), 4),
                "Statistical Status": "Significant (p < 0.05)" if p_val < 0.05 else "Not Significant"
            })

        df = pd.DataFrame(records)
        if not df.empty:
            df["Abs_IC"] = df["Information Coefficient (IC)"].abs()
            df = df.sort_values(by="Abs_IC", ascending=False).drop(columns=["Abs_IC"]).reset_index(drop=True)
        return df

    @staticmethod
    def compute_rolling_correlation(
        series_a: pd.Series,
        series_b: pd.Series,
        window: int = 60
    ) -> pd.Series:
        """
        Computes rolling correlation between two time series to identify regime shifts.
        """
        ret_a = series_a.pct_change()
        ret_b = series_b.pct_change()
        return ret_a.rolling(window=window).corr(ret_b).dropna()

    @staticmethod
    def analyze_factor_predictability(
        features_df: pd.DataFrame,
        factor_name: str
    ) -> Dict[str, Any]:
        """
        Performs OLS linear regression and Spearman rank correlation (Information Coefficient)
        between a selected factor and the forward return to test predictive validity.
        """
        if factor_name not in features_df.columns or "fwd_return" not in features_df.columns:
            return {}

        subset = features_df[[factor_name, "fwd_return"]].dropna()
        if len(subset) < 30 or subset[factor_name].nunique() < 2 or subset["fwd_return"].nunique() < 2:
            return {}

        x = subset[factor_name].values
        y = subset["fwd_return"].values

        # Linear regression
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)

        # Spearman Rank Correlation (Information Coefficient)
        spearman_corr, spearman_p = stats.spearmanr(x, y)

        return {
            "factor_name": factor_name,
            "slope": round(float(slope), 5),
            "intercept": round(float(intercept), 5),
            "r_squared": round(float(r_value ** 2), 4),
            "p_value": round(float(p_value), 5),
            "information_coefficient": round(float(spearman_corr), 4),
            "spearman_p_value": round(float(spearman_p), 5),
            "is_statistically_significant": bool(p_value < 0.05),
            "x_values": x,
            "y_values": y,
            "dates": subset.index
        }

    @staticmethod
    def compute_seasonality_stats(returns: pd.Series) -> Dict[str, pd.DataFrame]:
        """
        Computes seasonality anomalies by Day of the Week and Month of the Year.
        """
        clean_ret = returns.dropna().copy()
        df = pd.DataFrame({"return": clean_ret})
        df["day_name"] = df.index.day_name()
        df["month_name"] = df.index.strftime("%b")
        df["month_num"] = df.index.month

        days_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
        day_stats = df.groupby("day_name")["return"].agg(
            Mean=lambda x: x.mean() * 100.0,
            WinRate=lambda x: (x > 0).mean() * 100.0,
            Std=lambda x: x.std() * 100.0,
            Count="count"
        ).reindex(days_order).dropna()

        months_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        month_stats = df.groupby(["month_num", "month_name"])["return"].agg(
            Mean=lambda x: x.mean() * 100.0,
            WinRate=lambda x: (x > 0).mean() * 100.0,
            Std=lambda x: x.std() * 100.0,
            Count="count"
        ).reset_index()

        month_stats = month_stats.sort_values("month_num").set_index("month_name")[["Mean", "WinRate", "Std", "Count"]]

        return {
            "day_of_week": day_stats.round(2),
            "month_of_year": month_stats.round(2)
        }
