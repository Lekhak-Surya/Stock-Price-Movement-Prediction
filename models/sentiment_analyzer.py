"""
Sentiment Analysis module.
Uses VADER (primary) and TextBlob (secondary) to score financial news headlines.
"""
import os
import pandas as pd
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


class SentimentAnalyzer:
    """Analyze sentiment of financial news headlines."""

    def __init__(self):
        self.vader = SentimentIntensityAnalyzer()

    def vader_score(self, text: str) -> dict:
        """Get VADER sentiment scores for a single text."""
        return self.vader.polarity_scores(text)

    def textblob_score(self, text: str) -> dict:
        """Get TextBlob sentiment scores for a single text."""
        blob = TextBlob(text)
        return {
            "tb_polarity": blob.sentiment.polarity,
            "tb_subjectivity": blob.sentiment.subjectivity,
        }

    def analyze_headlines(self, news_df: pd.DataFrame) -> pd.DataFrame:
        """
        Analyze sentiment for all headlines and aggregate by date.

        Args:
            news_df: DataFrame with 'date' and 'headline' columns

        Returns:
            DataFrame indexed by date with aggregated sentiment scores
        """
        df = news_df.copy()

        # VADER scores
        vader_scores = df["headline"].apply(lambda x: self.vader.polarity_scores(str(x)))
        df["vader_compound"] = vader_scores.apply(lambda x: x["compound"])
        df["vader_pos"] = vader_scores.apply(lambda x: x["pos"])
        df["vader_neg"] = vader_scores.apply(lambda x: x["neg"])
        df["vader_neu"] = vader_scores.apply(lambda x: x["neu"])

        # TextBlob scores
        tb_scores = df["headline"].apply(lambda x: TextBlob(str(x)).sentiment)
        df["tb_polarity"] = tb_scores.apply(lambda x: x.polarity)
        df["tb_subjectivity"] = tb_scores.apply(lambda x: x.subjectivity)

        # Ensure date column is datetime
        df["date"] = pd.to_datetime(df["date"])

        # Aggregate by date — daily average sentiment
        daily_sentiment = df.groupby(df["date"].dt.date).agg({
            "vader_compound": "mean",
            "vader_pos": "mean",
            "vader_neg": "mean",
            "vader_neu": "mean",
            "tb_polarity": "mean",
            "tb_subjectivity": "mean",
            "headline": "count",
        }).rename(columns={"headline": "news_count"})

        daily_sentiment.index = pd.to_datetime(daily_sentiment.index)
        daily_sentiment.index.name = "Date"

        # Primary sentiment feature: VADER compound score
        daily_sentiment["sentiment_score"] = daily_sentiment["vader_compound"]

        print(f"[INFO] Analyzed sentiment for {len(df)} headlines across {len(daily_sentiment)} days")
        return daily_sentiment


def get_sentiment_scores(news_df: pd.DataFrame) -> pd.DataFrame:
    """Convenience function to get daily sentiment scores."""
    analyzer = SentimentAnalyzer()
    return analyzer.analyze_headlines(news_df)


if __name__ == "__main__":
    from data.news_data import load_news_data
    news = load_news_data()
    sentiment = get_sentiment_scores(news)
    print(sentiment.head(10))
    print(f"\nSentiment stats:\n{sentiment['sentiment_score'].describe()}")
