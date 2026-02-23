"""
ARIMA Model for stock price prediction.
Uses Auto-ARIMA for optimal parameter selection.
"""
import os
import numpy as np
import pandas as pd
import warnings
from statsmodels.tsa.arima.model import ARIMA
from pmdarima import auto_arima

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

warnings.filterwarnings("ignore")


class ARIMAModel:
    """ARIMA model for univariate time series forecasting."""

    def __init__(self):
        self.model = None
        self.order = None

    def find_best_order(self, train_data: np.ndarray) -> tuple:
        """Use auto_arima to find optimal (p, d, q) parameters."""
        print("[INFO] Running Auto-ARIMA to find best parameters...")
        stepwise_model = auto_arima(
            train_data,
            start_p=1, start_q=1,
            max_p=config.ARIMA_MAX_P,
            max_d=config.ARIMA_MAX_D,
            max_q=config.ARIMA_MAX_Q,
            seasonal=False,
            trace=False,
            error_action="ignore",
            suppress_warnings=True,
            stepwise=True,
        )
        self.order = stepwise_model.order
        print(f"[INFO] Best ARIMA order: {self.order}")
        return self.order

    def train_and_predict(self, train_data: np.ndarray, test_data: np.ndarray) -> np.ndarray:
        """Train ARIMA and forecast the test period using walk-forward validation."""
        if self.order is None:
            self.find_best_order(train_data)

        predictions = []
        history = list(train_data)

        print(f"[INFO] ARIMA forecasting {len(test_data)} steps...")
        for i in range(len(test_data)):
            try:
                model = ARIMA(history, order=self.order)
                fitted = model.fit()
                yhat = fitted.forecast(steps=1)[0]
                predictions.append(yhat)
            except Exception:
                # Fallback: use last known value
                predictions.append(history[-1])

            history.append(test_data[i])

            if (i + 1) % 50 == 0:
                print(f"  ARIMA step {i + 1}/{len(test_data)}")

        return np.array(predictions)


def run_arima(train: np.ndarray, test: np.ndarray) -> np.ndarray:
    """Convenience function to run ARIMA prediction."""
    model = ARIMAModel()
    predictions = model.train_and_predict(train, test)
    return predictions
