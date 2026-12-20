"""
Automated Indian Market Direction Prediction Runner & Scheduler
Can be run on-demand or as an automated background daemon.
"""

import os
import sys
import time
import argparse
import logging
from datetime import datetime
import pandas as pd

root_dir = os.path.dirname(os.path.abspath(__file__))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.data_ingestion import INDIAN_TICKERS
from src.predictor import LiveIndianMarketPredictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("AutomatedRunner")

DEFAULT_LOG_PATH = os.path.join(root_dir, "predictions_log.csv")


def log_prediction_to_csv(pred: dict, csv_path: str = DEFAULT_LOG_PATH):
    """Appends prediction record to historical audit log."""
    row = {
        "timestamp": pred["timestamp"],
        "ticker": pred["ticker"],
        "current_price": pred["current_price"],
        "pct_change": pred["pct_change"],
        "signal": pred["signal"],
        "confidence_pct": pred["confidence_pct"],
        "prob_bullish": pred["prob_bullish"],
        "prob_bearish": pred["prob_bearish"],
        "market_regime": pred["market_regime"],
        "support_1": pred["levels"]["support_1"],
        "resistance_1": pred["levels"]["resistance_1"]
    }
    df = pd.DataFrame([row])
    if not os.path.exists(csv_path):
        df.to_csv(csv_path, index=False)
    else:
        df.to_csv(csv_path, mode="a", header=False, index=False)


def run_single_ticker_prediction(
    predictor: LiveIndianMarketPredictor,
    ticker: str,
    selected_factors: list = None,
    start_date: str = None,
    end_date: str = None,
    confidence_threshold: float = 0.55,
    display: bool = True
):
    """Executes prediction for a single ticker with custom factors and date range."""
    try:
        pred = predictor.predict_market_direction(
            ticker,
            selected_factors=selected_factors,
            start_date=start_date,
            end_date=end_date,
            confidence_threshold=confidence_threshold
        )
        log_prediction_to_csv(pred)

        if display:
            print("\n" + "=" * 65)
            print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] PREDICTION: {pred['ticker']}")
            print("=" * 65)
            print(f"Price:         INR {pred['current_price']:,.2f} ({pred['pct_change']:+.2f}%)")
            print(f"Direction:     [{pred['signal']}]  (Confidence: {pred['confidence_pct']}%)")
            print(f"Probabilities: Bullish {pred['prob_bullish']}% | Bearish {pred['prob_bearish']}%")
            print(f"Regime:        {pred['market_regime']}")
            print(f"Key Levels:    S1: INR {pred['levels']['support_1']:,.2f} | Pivot: INR {pred['levels']['pivot']:,.2f} | R1: INR {pred['levels']['resistance_1']:,.2f}")

            if pred["attribution"]["bullish_drivers"]:
                print("Key Bullish Factors:")
                for b in pred["attribution"]["bullish_drivers"][:3]:
                    print(f"  [+] {b['factor']}: {b['desc']}")

            if pred["attribution"]["bearish_drivers"]:
                print("Key Bearish Factors:")
                for b in pred["attribution"]["bearish_drivers"][:3]:
                    print(f"  [-] {b['factor']}: {b['desc']}")
            print("=" * 65)

        return pred
    except Exception as e:
        logger.error(f"Error predicting for {ticker}: {e}")
        return None


def run_watchlist_scan(
    predictor: LiveIndianMarketPredictor,
    selected_factors: list = None,
    start_date: str = None,
    end_date: str = None,
    confidence_threshold: float = 0.55
):
    """Scans all configured Indian benchmarks and top equities."""
    print("\n" + "#" * 65)
    print(f"RUNNING AUTOMATED WATCHLIST SCAN AT {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    if start_date and end_date:
        print(f"Training Range: {start_date} to {end_date}")
    print("#" * 65)

    results = []
    for _, ticker in INDIAN_TICKERS.items():
        res = run_single_ticker_prediction(
            predictor,
            ticker,
            selected_factors=selected_factors,
            start_date=start_date,
            end_date=end_date,
            confidence_threshold=confidence_threshold,
            display=True
        )
        if res:
            results.append(res)
        time.sleep(1)  # Gentle spacing for API rate limits

    print("\n" + "=" * 65)
    print(f"SCAN COMPLETE: Evaluated {len(results)} Indian tickers.")
    print("=" * 65)


def run_investigative_eda_report(predictor: LiveIndianMarketPredictor, ticker: str, start_date: str = None, end_date: str = None):
    """Executes and displays complete investigative data science report in terminal."""
    from src.eda_engine import InvestigativeDataScienceEngine
    eda_engine = InvestigativeDataScienceEngine()

    print("\n" + "#" * 70)
    print(f"INVESTIGATIVE DATA SCIENCE REPORT: {ticker}")
    if start_date and end_date:
        print(f"Observation Window: {start_date} to {end_date}")
    print("#" * 70)

    target_df, macro_df = predictor.loader.fetch_comprehensive_dataset(
        ticker, period="3y", start_date=start_date, end_date=end_date
    )
    features_df = predictor.factor_engine.calculate_factors(target_df, macro_df)
    returns = target_df["Close"].pct_change().dropna()

    # 1. Distribution Stats
    stats_dict = eda_engine.compute_distribution_stats(returns)
    print("\n--- 1. STATISTICAL DISTRIBUTION & RISK PROFILE ---")
    print(f"  • Sample Count:              {stats_dict.get('count', 0)} daily bars")
    print(f"  • Mean Daily Return:         {stats_dict.get('mean_daily_return_pct', 0):+.3f}%")
    print(f"  • Annualized Volatility:     {stats_dict.get('annualized_volatility_pct', 0):.2f}%")
    print(f"  • Skewness:                  {stats_dict.get('skewness', 0):+.3f}")
    print(f"  • Excess Kurtosis:           {stats_dict.get('kurtosis', 0):+.3f} (Fat Tails)")
    print(f"  • Value at Risk (VaR 95%):   {stats_dict.get('var_95_pct', 0):+.2f}%")
    print(f"  • Expected Shortfall (CVaR): {stats_dict.get('cvar_95_pct', 0):+.2f}%")
    print(f"  • Jarque-Bera Normality:     Stat={stats_dict.get('jarque_bera_stat', 0)} | Normal={stats_dict.get('is_normal')}")

    # 2. Correlation Matrix
    print("\n--- 2. CROSS-ASSET CORRELATION MATRIX (PEARSON) ---")
    corr_df = eda_engine.compute_correlation_matrix(target_df, macro_df, target_label=ticker)
    print(corr_df.to_string())

    # 3. Factor Information Coefficient Ranking
    print("\n--- 3. TOP 10 PREDICTOR FACTORS BY INFORMATION COEFFICIENT (IC) ---")
    ic_df = eda_engine.compute_factor_rank_ic_table(features_df)
    if not ic_df.empty:
        print(ic_df.head(10).to_string(index=False))

    # 4. Seasonality
    print("\n--- 4. CALENDAR SEASONALITY ANOMALIES ---")
    season = eda_engine.compute_seasonality_stats(returns)
    print("Day of Week:")
    print(season["day_of_week"].to_string())
    print("\nMonth of Year:")
    print(season["month_of_year"].to_string())
    print("=" * 70 + "\n")


def main():
    # Ensure UTF-8 output in Windows console if supported
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Automated Indian Market Direction Prediction Engine")
    parser.add_argument("--ticker", type=str, default="^NSEI", help="Target ticker (e.g., ^NSEI, RELIANCE.NS, TCS.NS)")
    parser.add_argument("--start-year", type=int, default=None, help="Start year for training data (e.g. 2021)")
    parser.add_argument("--end-year", type=int, default=None, help="End year for training data (e.g. 2026)")
    parser.add_argument("--confidence", type=float, default=55.0, help="Confidence threshold percentage (50-90)")
    parser.add_argument("--scan-all", action="store_true", help="Run scan across full Indian watchlist")
    parser.add_argument("--eda", action="store_true", help="Run full Investigative Data Science statistical report")
    parser.add_argument("--daemon", action="store_true", help="Run continuously as background daemon")
    parser.add_argument("--interval-min", type=int, default=15, help="Daemon polling interval in minutes")
    args = parser.parse_args()

    predictor = LiveIndianMarketPredictor()
    confidence_threshold = max(0.5, min(0.95, args.confidence / 100.0))

    start_date = f"{args.start_year}-01-01" if args.start_year else None
    end_date = f"{args.end_year}-12-31" if args.end_year else None

    if args.eda:
        run_investigative_eda_report(predictor, args.ticker, start_date=start_date, end_date=end_date)
    elif args.daemon:
        logger.info(f"Starting Automated Background Daemon (Interval: {args.interval_min} minutes)...")
        try:
            while True:
                try:
                    if args.scan_all:
                        run_watchlist_scan(
                            predictor, start_date=start_date, end_date=end_date,
                            confidence_threshold=confidence_threshold
                        )
                    else:
                        run_single_ticker_prediction(
                            predictor, args.ticker, start_date=start_date, end_date=end_date,
                            confidence_threshold=confidence_threshold
                        )
                except Exception as e:
                    logger.error(f"Error during daemon cycle: {e}")

                logger.info(f"Sleeping for {args.interval_min} minutes...")
                time.sleep(args.interval_min * 60)
        except KeyboardInterrupt:
            logger.info("Daemon stopped by user.")
    else:
        if args.scan_all:
            run_watchlist_scan(
                predictor, start_date=start_date, end_date=end_date,
                confidence_threshold=confidence_threshold
            )
        else:
            run_single_ticker_prediction(
                predictor, args.ticker, start_date=start_date, end_date=end_date,
                confidence_threshold=confidence_threshold
            )


if __name__ == "__main__":
    main()
