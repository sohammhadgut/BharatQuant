"""
Data Ingestion Module for Indian Stock Market & Multi-Asset Macro Drivers
Fetches historical and live market data using Quantitative Finance APIs (yfinance).
"""

import os
import time
import logging
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple
import pandas as pd
import numpy as np
import yfinance as yf

logger = logging.getLogger(__name__)

# Standard Indian Watchlist Mapping
INDIAN_TICKERS = {
    "NIFTY 50": "^NSEI",
    "BANK NIFTY": "^NSEBANK",
    "NIFTY IT": "^CNXIT",
    "Reliance Industries": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "Infosys": "INFY.NS",
    "ITC Ltd": "ITC.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "State Bank of India": "SBIN.NS",
    "Larsen & Toubro": "LT.NS",
    "Bharti Airtel": "BHARTIARTL.NS",
    # Tata Motors Limited changed its NSE symbol to TMPV after the 2025 demerger.
    "Tata Motors Passenger Vehicles": "TMPV.NS",
}

# Key Macro & Cross-Asset Drivers affecting the Indian Market
MACRO_DRIVERS = {
    "india_vix": "^INDIAVIX",     # Domestic Fear & Volatility Gauge
    "usd_inr": "INR=X",           # Currency Strength & FII Flow Indicator
    "crude_oil": "BZ=F",          # Brent Crude Oil (Major Indian Import / Inflation)
    "gold": "GC=F",               # Safe Haven / Global Risk Sentiment
    "us_10y_yield": "^TNX",       # Global Liquidity & US Treasury Yield
    "sp500": "^GSPC",             # Global Risk Appetite & Overnight Lead-Lag Cues
    "nifty_benchmark": "^NSEI"    # Benchmark for calculating stock Beta and Alpha
}


class IndianMarketDataLoader:
    """
    Handles robust downloading, alignment, cleaning, and caching
    of Indian stock data and its influential macroeconomic factors.
    """

    def __init__(self, cache_dir: str = "data"):
        project_root = Path(__file__).resolve().parent.parent
        requested_cache_dir = Path(cache_dir)
        if not requested_cache_dir.is_absolute():
            requested_cache_dir = project_root / requested_cache_dir

        self.cache_dir = requested_cache_dir
        self.cache_read_dirs = [requested_cache_dir]
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(prefix=".cache-write-check-", dir=self.cache_dir):
                pass
        except OSError:
            cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
            fallback_cache_dir = cache_root / "bharatquant" / "data"
            fallback_cache_dir.mkdir(parents=True, exist_ok=True)
            try:
                with tempfile.NamedTemporaryFile(
                    prefix=".cache-write-check-", dir=fallback_cache_dir
                ):
                    pass
            except OSError as exc:
                raise PermissionError(
                    f"Cannot write market-data caches to {requested_cache_dir} "
                    f"or fallback directory {fallback_cache_dir}."
                ) from exc

            self.cache_dir = fallback_cache_dir
            self.cache_read_dirs.insert(0, fallback_cache_dir)
            logger.info(
                "Market-data folder %s is read-only; caching downloads in %s",
                requested_cache_dir,
                fallback_cache_dir,
            )

    @staticmethod
    def sanitize_ticker(ticker: str) -> str:
        """Convert a Yahoo Finance ticker symbol into a filesystem-safe name."""
        return ticker.replace("^", "").replace("=", "_").replace(".", "_")

    @staticmethod
    def _flatten_columns(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        """
        Flatten MultiIndex columns returned by modern yfinance versions into standard single-level OHLCV.
        """
        if df.empty:
            return df

        if isinstance(df.columns, pd.MultiIndex):
            # Sometimes levels are (Price, Ticker) or (Ticker, Price)
            if ticker in df.columns.get_level_values(1):
                df = df.xs(ticker, axis=1, level=1)
            elif ticker in df.columns.get_level_values(0):
                df = df.xs(ticker, axis=1, level=0)
            else:
                # Fallback: drop highest level if only one ticker
                df.columns = df.columns.get_level_values(0)

        # Standardize column naming
        cols = {c: str(c).capitalize() for c in df.columns}
        df = df.rename(columns=cols)

        # Ensure standard OHLCV columns exist
        expected = ["Open", "High", "Low", "Close", "Volume"]
        for col in expected:
            if col not in df.columns and "Adj close" in df.columns and col == "Close":
                df["Close"] = df["Adj close"]

        return df

    def fetch_ticker_data(
        self,
        ticker: str,
        period: str = "3y",
        interval: str = "1d",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        force_refresh: bool = False
    ) -> pd.DataFrame:
        """
        Fetch OHLCV data for a single ticker with disk caching.
        Supports either a relative period (e.g. '3y') or specific start_date and end_date.
        """
        clean_name = self.sanitize_ticker(ticker)
        time_tag = f"{start_date}_{end_date}" if start_date and end_date else period
        cache_filename = f"{clean_name}_{time_tag}_{interval}.parquet"
        cache_file = str(self.cache_dir / cache_filename)

        stale_cache_path: Optional[Path] = None
        # Check cache validity (1 hour freshness for historical daily data)
        for read_dir in self.cache_read_dirs:
            candidate_cache = read_dir / cache_filename
            if not candidate_cache.exists():
                continue
            if stale_cache_path is None:
                stale_cache_path = candidate_cache
            if force_refresh:
                continue
            file_age_hours = (time.time() - candidate_cache.stat().st_mtime) / 3600.0
            if file_age_hours < 1.0:
                try:
                    df = pd.read_parquet(candidate_cache)
                    logger.debug(f"Loaded cached data for {ticker}")
                    return df
                except Exception as e:
                    logger.warning(f"Error reading cache for {ticker}: {e}. Refetching...")

        logger.info(f"Downloading market data for {ticker} (range={time_tag}, interval={interval})...")
        try:
            raw = pd.DataFrame()
            for attempt in range(3):
                if start_date and end_date:
                    raw = yf.download(
                        ticker, start=start_date, end=end_date, interval=interval,
                        progress=False, auto_adjust=False, threads=False
                    )
                else:
                    raw = yf.download(
                        ticker, period=period, interval=interval,
                        progress=False, auto_adjust=False, threads=False
                    )
                if not raw.empty:
                    break
                if attempt < 2:
                    delay = 0.5 * (2 ** attempt)
                    logger.warning(
                        "No data returned for %s (attempt %s/3); retrying in %.1fs",
                        ticker, attempt + 1, delay
                    )
                    time.sleep(delay)

            if raw.empty:
                if stale_cache_path is not None:
                    try:
                        logger.warning(
                            "No live data returned for %s; falling back to stale cache %s",
                            ticker, stale_cache_path
                        )
                        return pd.read_parquet(stale_cache_path)
                    except Exception as cache_err:
                        logger.warning("Failed to read stale cache for %s: %s", ticker, cache_err)
                logger.warning(f"No data returned for ticker {ticker} after 3 attempts")
                return pd.DataFrame()

            df = self._flatten_columns(raw, ticker)

            # Ensure DatetimeIndex is timezone-naive, unique, and sorted for seamless alignment
            if hasattr(df.index, "tz") and df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            df = df[~df.index.duplicated(keep="last")].sort_index()

            # Remove rows where all essential prices are NaN
            if "Close" in df.columns:
                df = df.dropna(subset=["Close"])

            # Cache persistence is optional: read-only project data folders must
            # not turn a successful market-data download into a failed fetch.
            try:
                df.to_parquet(cache_file)
            except Exception as parquet_error:
                csv_cache_file = cache_file.replace(".parquet", ".csv")
                try:
                    df.to_csv(csv_cache_file)
                except OSError as cache_error:
                    logger.warning(
                        "Could not cache %s at %s (parquet: %s; csv: %s); "
                        "continuing with fetched data",
                        ticker, cache_file, parquet_error, cache_error
                    )
                else:
                    logger.info("Cached %s as CSV at %s", ticker, csv_cache_file)

            return df
        except Exception as e:
            logger.error(f"Failed to fetch data for {ticker}: {e}")
            return pd.DataFrame()

    def fetch_macro_factors(
        self,
        period: str = "3y",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        force_refresh: bool = False
    ) -> pd.DataFrame:
        """
        Fetch all macro and cross-asset drivers affecting Indian markets.
        Aligns dates and forward-fills non-trading days between international exchanges.
        """
        macro_series = {}
        for factor_name, ticker in MACRO_DRIVERS.items():
            df = self.fetch_ticker_data(
                ticker, period=period, start_date=start_date, end_date=end_date, force_refresh=force_refresh
            )
            if not df.empty and "Close" in df.columns:
                macro_series[factor_name] = df["Close"]

        if not macro_series:
            logger.error("Failed to load any macro series!")
            return pd.DataFrame()

        macro_df = pd.DataFrame(macro_series)
        # Forward fill to handle foreign holidays (e.g., US market holiday when Indian market is open)
        macro_df = macro_df.ffill().bfill()
        return macro_df

    def fetch_comprehensive_dataset(
        self,
        target_ticker: str,
        period: str = "3y",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        force_refresh: bool = False
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Fetches target asset OHLCV and aligned macro factors dataset.
        Returns:
            (target_df, macro_df) aligned on matching trading dates.
        """
        target_df = self.fetch_ticker_data(
            target_ticker, period=period, start_date=start_date, end_date=end_date, force_refresh=force_refresh
        )
        if target_df.empty:
            raise ValueError(f"Could not retrieve market data for target symbol: {target_ticker}")

        macro_df = self.fetch_macro_factors(
            period=period, start_date=start_date, end_date=end_date, force_refresh=force_refresh
        )

        # Align macro dataset with target trading days
        aligned_macro = macro_df.reindex(target_df.index).ffill().bfill()

        return target_df, aligned_macro

    def get_live_market_snapshot(self, ticker: str, force_refresh: bool = False) -> Dict:
        """
        Fetch the latest live/recent price snapshot and key stats for UI display.
        """
        try:
            tk = yf.Ticker(ticker)
            fast_info = getattr(tk, "fast_info", None)

            price = None
            prev_close = None
            day_high = None
            day_low = None
            volume = None

            if fast_info is not None:
                try:
                    price = float(fast_info.last_price)
                    prev_close = float(fast_info.previous_close)
                    day_high = float(fast_info.day_high) if fast_info.day_high else price
                    day_low = float(fast_info.day_low) if fast_info.day_low else price
                    volume = int(fast_info.last_volume) if fast_info.last_volume else 0
                except Exception:
                    pass

            # Fallback to recent history if fast_info was incomplete
            if price is None or np.isnan(price):
                recent = self.fetch_ticker_data(ticker, period="5d", force_refresh=force_refresh)
                if not recent.empty:
                    price = float(recent["Close"].iloc[-1])
                    prev_close = float(recent["Close"].iloc[-2]) if len(recent) > 1 else price
                    day_high = float(recent["High"].iloc[-1])
                    day_low = float(recent["Low"].iloc[-1])
                    volume = int(recent["Volume"].iloc[-1]) if "Volume" in recent.columns else 0

            # Compute change and change %
            if price and prev_close:
                change = price - prev_close
                pct_change = (change / prev_close) * 100.0
            else:
                change = 0.0
                pct_change = 0.0

            # Also fetch snapshot of key macro factors
            macro_snapshot = {}
            for key, m_ticker in [("vix", "^INDIAVIX"), ("usdinr", "INR=X"), ("crude", "BZ=F"), ("sp500", "^GSPC")]:
                try:
                    m_df = self.fetch_ticker_data(m_ticker, period="5d", force_refresh=force_refresh)
                    if not m_df.empty:
                        last_c = float(m_df["Close"].iloc[-1])
                        prev_c = float(m_df["Close"].iloc[-2]) if len(m_df) > 1 else last_c
                        macro_snapshot[key] = {
                            "value": last_c,
                            "change_pct": ((last_c - prev_c) / prev_c) * 100.0 if prev_c else 0.0
                        }
                except Exception:
                    pass

            return {
                "ticker": ticker,
                "current_price": price or 0.0,
                "previous_close": prev_close or 0.0,
                "change": change,
                "pct_change": pct_change,
                "day_high": day_high or price or 0.0,
                "day_low": day_low or price or 0.0,
                "volume": volume or 0,
                "macro_snapshot": macro_snapshot,
                "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
            }
        except Exception as e:
            logger.error(f"Error fetching live snapshot for {ticker}: {e}")
            return {
                "ticker": ticker,
                "current_price": 0.0,
                "pct_change": 0.0,
                "macro_snapshot": {},
                "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
            }


if __name__ == "__main__":
    loader = IndianMarketDataLoader()
    target, macro = loader.fetch_comprehensive_dataset("^NSEI", period="1y")
    print(f"Target NIFTY 50 Rows: {len(target)}, Latest Close: {target['Close'].iloc[-1]:.2f}")
    print(f"Aligned Macro Factors: {list(macro.columns)}")
    snapshot = loader.get_live_market_snapshot("^NSEI")
    print("Live Snapshot:", snapshot)
