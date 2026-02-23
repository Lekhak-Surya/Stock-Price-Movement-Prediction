"""
News data collection module.
Provides financial news headlines for sentiment analysis.
Uses a bundled sample CSV so the project runs without any API keys.
"""
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


def generate_sample_news(ticker: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """
    Generate realistic sample financial news headlines for demonstration.
    In production, replace this with a real news API (e.g., NewsAPI, Alpha Vantage).
    """
    ticker = ticker or config.TICKER
    start = start or config.START_DATE
    end = end or config.END_DATE

    date_range = pd.date_range(start=start, end=end, freq="B")  # Business days

    # Curated headline templates with varying sentiment
    positive_headlines = [
        f"{ticker} beats earnings expectations, stock surges",
        f"Analysts upgrade {ticker} citing strong growth outlook",
        f"{ticker} announces record quarterly revenue",
        f"Wall Street bullish on {ticker} after product launch",
        f"{ticker} expands into new markets, investors optimistic",
        f"Strong demand drives {ticker} sales to all-time high",
        f"{ticker} raises dividend, signals confidence in cash flow",
        f"Institutional investors increase {ticker} holdings",
        f"{ticker} AI strategy impresses analysts",
        f"Market rally lifts {ticker} to 52-week high",
    ]

    negative_headlines = [
        f"{ticker} misses revenue forecast, shares decline",
        f"Analysts downgrade {ticker} on slowing growth concerns",
        f"{ticker} faces regulatory scrutiny over business practices",
        f"Supply chain disruptions weigh on {ticker} outlook",
        f"{ticker} announces layoffs amid cost-cutting measures",
        f"Competition intensifies, {ticker} market share at risk",
        f"{ticker} warns of weaker guidance for next quarter",
        f"Insider selling raises red flags for {ticker} investors",
        f"Macroeconomic headwinds pressure {ticker} stock",
        f"{ticker} product recall dampens investor sentiment",
    ]

    neutral_headlines = [
        f"{ticker} trading flat ahead of earnings report",
        f"Analysts maintain hold rating on {ticker}",
        f"{ticker} announces leadership changes in executive team",
        f"Market awaits Fed decision, {ticker} treads water",
        f"{ticker} files patent for new technology",
        f"Industry report shows mixed signals for {ticker} sector",
        f"{ticker} to present at upcoming investor conference",
        f"Options activity in {ticker} suggests cautious outlook",
    ]

    np.random.seed(42)
    records = []

    for date in date_range:
        # 1-3 headlines per day
        n_headlines = np.random.choice([1, 2, 3], p=[0.5, 0.35, 0.15])
        for _ in range(n_headlines):
            sentiment_type = np.random.choice(
                ["positive", "negative", "neutral"], p=[0.35, 0.30, 0.35]
            )
            if sentiment_type == "positive":
                headline = np.random.choice(positive_headlines)
            elif sentiment_type == "negative":
                headline = np.random.choice(negative_headlines)
            else:
                headline = np.random.choice(neutral_headlines)

            records.append({"date": date, "headline": headline, "source": "SampleNews"})

    df = pd.DataFrame(records)
    return df


def load_news_data(ticker: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """
    Load news headlines. Uses sample CSV if available, otherwise generates sample data.
    """
    if os.path.exists(config.SAMPLE_NEWS_CSV):
        print("[INFO] Loading news from sample CSV")
        df = pd.read_csv(config.SAMPLE_NEWS_CSV, parse_dates=["date"])
    else:
        print("[INFO] Generating sample news headlines")
        df = generate_sample_news(ticker, start, end)
        # Cache for future runs
        os.makedirs(os.path.dirname(config.SAMPLE_NEWS_CSV), exist_ok=True)
        df.to_csv(config.SAMPLE_NEWS_CSV, index=False)

    return df


if __name__ == "__main__":
    df = load_news_data()
    print(f"Total headlines: {len(df)}")
    print(df.head(10))
