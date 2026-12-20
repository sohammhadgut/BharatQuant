# BharatQuant: Indian Market Direction Prediction Terminal

An automated quantitative finance and multi-factor machine learning system engineered to predict short-term market direction (**BULLISH**, **BEARISH**, or **NEUTRAL**) for Indian benchmark indices (NIFTY 50, Bank NIFTY, NIFTY IT) and NSE equities (Reliance, TCS, HDFC Bank, Infosys, ITC, ICICI Bank, SBI, L&T, Bharti Airtel, TMPV, or any custom `.NS` ticker).

---

## Architecture & Project Structure

```text
bharatquant/
├── .streamlit/
│   └── config.toml            # Custom dark quantitative terminal theme
├── src/
│   ├── data_ingestion.py      # yfinance fetcher for Indian equities & global macro drivers with caching
│   ├── factor_engine.py       # Multi-factor engine (43 technical, volatility, macro, volume, & stat factors)
│   ├── model_engine.py        # Feed-Forward ANN (MLP: 64-32) with leakage-free purged walk-forward CV
│   ├── predictor.py           # End-to-end inference pipeline, factor attribution, & pivot levels
│   ├── backtester.py          # Long-only strategy simulator with causal 1-day shift & transaction costs
│   └── eda_engine.py          # Statistical distribution, correlation, IC regression, & seasonality engine
├── app.py                     # Animated Streamlit dark-mode terminal (Plotly charts, marquee, KPI cards)
├── automated_runner.py        # CLI runner for single predictions, watchlist scans, EDA reports, & daemon mode
├── requirements.txt           # Python dependencies
├── data/                      # Local cached market data (gitignored)
└── models/                    # Persisted trained model pipelines (gitignored)
```

---

## Multi-Factor Engine (43 Factors)

The feature pipeline combines 5 factor families:

1. **Price Action & Momentum (20)**: RSI (14, 7), MACD / Signal / Histogram, EMA cross & distance ratios (9, 21, 50, 200), Bollinger Bands (%B, Bandwidth), Stochastic (%K, %D), multi-horizon returns (1d, 3d, 5d, 10d, 20d), ADX (14), and DI spread.
2. **Domestic Volatility & India VIX (6)**: India VIX level, 1d/5d change, z-score vs 20d SMA, ATR %, and 20d annualized realized volatility.
3. **Macro & Cross-Asset Drivers (9)**: USD/INR (`INR=X`), Brent Crude (`BZ=F`), Gold (`GC=F`), US 10Y Treasury Yield (`^TNX`), lagged S&P 500 overnight return (`^GSPC`), and 5-day relative alpha vs NIFTY 50.
4. **Volume & Liquidity Flow (2)**: Volume ratio vs 20d SMA and 5-day normalized On-Balance Volume slope.
5. **Statistical & Candlestick Anatomy (6)**: Candle body position, upper/lower shadows, 20d rolling skewness & kurtosis, and distance from 52-week high.

### Model Architecture
- **Estimator**: Scikit-learn `MLPClassifier` with hidden layers `(64, 32)`, ReLU activations, Adam optimizer, L2 regularization (`alpha=0.01`), and early stopping (`validation_fraction=0.15`).
- **Validation**: Purged 5-fold `TimeSeriesSplit(gap=1)` where median imputation and `StandardScaler` are fit strictly inside each training fold to prevent lookahead leakage.
- **Caching**: Model cache keys hash the exact sorted feature subset and training horizon to avoid cache collisions.

---

## Quick Start

### 1. Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Launch the Interactive Web Terminal
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser. Features include:
- Animated dark-mode quantitative terminal with live marquee ticker strip, pulsing status beacon, glassmorphic KPI cards, glowing signal banner, probability split bar, and support/resistance range marker.
- Interactive candlestick chart with EMA ribbons, Bollinger Bands, and volume bars.
- Data Science Lab: Pearson/Spearman correlation heatmaps, 60-day rolling correlations, return distribution vs fitted Gaussian (VaR/CVaR, Jarque-Bera test), factor Rank IC & OLS regression, and calendar seasonality.
- Strategy Backtest simulator (long-only with 1-day causal shift and 0.05% transaction cost) and Audit Logs viewer.

### 3. CLI Usage (`automated_runner.py`)
```bash
# Single prediction for NIFTY 50 or any NSE stock
python automated_runner.py --ticker ^NSEI
python automated_runner.py --ticker RELIANCE.NS --confidence 55

# Custom year range & EDA statistical report
python automated_runner.py --ticker TCS.NS --start-year 2021 --end-year 2026 --eda

# Scan the full Indian watchlist
python automated_runner.py --scan-all

# Run continuously as a background daemon (logs to predictions_log.csv)
python automated_runner.py --daemon --interval-min 15
```

---

## Disclaimer
This project is for educational and research purposes only. It does not constitute financial or investment advice.
