"""
Stock data collection module.
Fetches historical OHLCV data from Yahoo Finance and computes technical indicators.
"""
import os
import pandas as pd
import numpy as np
import yfinance as yf

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


def fetch_stock_data(ticker: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """Download historical stock data from Yahoo Finance."""
    ticker = ticker or config.TICKER
    start = start or config.START_DATE
    end = end or config.END_DATE

    cache_path = os.path.join(config.DATA_DIR, f"{ticker}_{start}_{end}.csv")

    if os.path.exists(cache_path):
        print(f"[INFO] Loading cached data for {ticker}")
        df = pd.read_csv(cache_path, index_col="Date", parse_dates=True)
    else:
        print(f"[INFO] Downloading {ticker} data from {start} to {end}")
        df = yf.download(ticker, start=start, end=end, progress=False)
        # Flatten multi-level columns if present
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.to_csv(cache_path)

    return df


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add technical indicators to the dataframe."""
    df = df.copy()

    # Simple Moving Average (20-day)
    df["SMA_20"] = df["Close"].rolling(window=20).mean()

    # Exponential Moving Average (12-day)
    df["EMA_12"] = df["Close"].ewm(span=12, adjust=False).mean()

    # RSI (14-day)
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))

    # MACD
    ema_12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema_26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema_12 - ema_26

    # Bollinger Bands (20-day)
    sma_20 = df["Close"].rolling(window=20).mean()
    std_20 = df["Close"].rolling(window=20).std()
    df["BB_Upper"] = sma_20 + (std_20 * 2)
    df["BB_Lower"] = sma_20 - (std_20 * 2)

    # Drop rows with NaN from indicator calculations
    df.dropna(inplace=True)

    return df


def get_stock_data(ticker: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """Full pipeline: fetch + add technical indicators."""
    df = fetch_stock_data(ticker, start, end)
    df = add_technical_indicators(df)
    return df


if __name__ == "__main__":
    df = get_stock_data()
    print(f"Shape: {df.shape}")
    print(df.tail())
