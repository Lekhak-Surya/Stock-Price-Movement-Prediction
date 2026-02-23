"""
Feature Engineering module.
Merges stock data with sentiment, creates sequences for LSTM/GRU,
and handles normalization and train/test splitting.
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


def merge_stock_and_sentiment(stock_df: pd.DataFrame, sentiment_df: pd.DataFrame) -> pd.DataFrame:
    """Merge stock data with daily sentiment scores on date index."""
    merged = stock_df.join(sentiment_df[["sentiment_score"]], how="left")
    # Fill missing sentiment with 0 (neutral)
    merged["sentiment_score"] = merged["sentiment_score"].fillna(0)
    merged.dropna(inplace=True)
    return merged


def create_sequences(data: np.ndarray, target: np.ndarray, seq_length: int):
    """Create sliding window sequences for time series models."""
    X, y = [], []
    for i in range(seq_length, len(data)):
        X.append(data[i - seq_length:i])
        y.append(target[i])
    return np.array(X), np.array(y)


def prepare_data(stock_df: pd.DataFrame, sentiment_df: pd.DataFrame = None,
                 use_sentiment: bool = False):
    """
    Full data preparation pipeline.

    Returns:
        dict with keys: X_train, X_test, y_train, y_test,
                        scaler_X, scaler_y, dates_test, feature_names
    """
    # Merge if using sentiment
    if use_sentiment and sentiment_df is not None:
        df = merge_stock_and_sentiment(stock_df, sentiment_df)
        feature_cols = config.FEATURES + config.SENTIMENT_FEATURES
    else:
        df = stock_df.copy()
        feature_cols = config.FEATURES

    # Ensure all feature columns exist
    available_cols = [c for c in feature_cols if c in df.columns]
    if not available_cols:
        raise ValueError(f"No valid feature columns found. Available: {df.columns.tolist()}")

    # Split chronologically BEFORE scaling (no data leakage)
    split_idx = int(len(df) * config.TRAIN_TEST_SPLIT)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    # Scale features
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    train_features = scaler_X.fit_transform(train_df[available_cols])
    test_features = scaler_X.transform(test_df[available_cols])

    train_target = scaler_y.fit_transform(train_df[["Close"]])
    test_target = scaler_y.transform(test_df[["Close"]])

    # Create sequences
    X_train, y_train = create_sequences(train_features, train_target.flatten(), config.SEQUENCE_LENGTH)
    X_test, y_test = create_sequences(
        np.vstack([train_features[-config.SEQUENCE_LENGTH:], test_features]),
        np.concatenate([train_target[-config.SEQUENCE_LENGTH:].flatten(), test_target.flatten()]),
        config.SEQUENCE_LENGTH
    )

    # Dates for test period (aligned with sequences)
    dates_test = test_df.index[:len(y_test)]

    print(f"[INFO] Data prepared — Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"[INFO] Features: {available_cols}")
    print(f"[INFO] Using sentiment: {use_sentiment}")

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler_X": scaler_X,
        "scaler_y": scaler_y,
        "dates_test": dates_test,
        "feature_names": available_cols,
        "train_df": train_df,
        "test_df": test_df,
    }


def prepare_arima_data(stock_df: pd.DataFrame):
    """Prepare data specifically for ARIMA (univariate close prices)."""
    close = stock_df["Close"].values
    split_idx = int(len(close) * config.TRAIN_TEST_SPLIT)

    train = close[:split_idx]
    test = close[split_idx:]
    dates_test = stock_df.index[split_idx:]

    print(f"[INFO] ARIMA data — Train: {len(train)}, Test: {len(test)}")
    return train, test, dates_test
