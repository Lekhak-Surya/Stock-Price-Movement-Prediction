"""
GRU Model for stock price prediction.
Mirrors the LSTM architecture for fair comparison.
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
tf.get_logger().setLevel("ERROR")


class GRUModel:
    """GRU-based deep learning model for stock price prediction."""

    def __init__(self, input_shape: tuple, name: str = "GRU"):
        self.name = name
        self.model = self._build_model(input_shape)
        self.history = None

    def _build_model(self, input_shape: tuple) -> Sequential:
        """Build GRU architecture (mirrors LSTM for fair comparison)."""
        model = Sequential(name=self.name)

        model.add(Input(shape=input_shape))

        # First GRU layer
        model.add(GRU(
            units=config.GRU_UNITS[0],
            return_sequences=True,
        ))
        model.add(Dropout(config.DROPOUT_RATE))

        # Second GRU layer
        model.add(GRU(
            units=config.GRU_UNITS[1],
            return_sequences=False,
        ))
        model.add(Dropout(config.DROPOUT_RATE))

        # Dense output
        model.add(Dense(32, activation="relu"))
        model.add(Dense(1))

        optimizer = Adam(learning_rate=config.LEARNING_RATE)
        model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])

        return model

    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray = None, y_val: np.ndarray = None):
        """Train the GRU model."""
        callbacks = [
            EarlyStopping(
                monitor="val_loss" if X_val is not None else "loss",
                patience=config.EARLY_STOP_PATIENCE,
                restore_best_weights=True,
                verbose=1,
            ),
            ReduceLROnPlateau(
                monitor="val_loss" if X_val is not None else "loss",
                factor=config.LR_REDUCE_FACTOR,
                patience=config.LR_REDUCE_PATIENCE,
                verbose=1,
            ),
        ]

        validation_data = (X_val, y_val) if X_val is not None else None
        validation_split = 0.1 if validation_data is None else 0.0

        print(f"\n[INFO] Training {self.name}...")
        self.history = self.model.fit(
            X_train, y_train,
            epochs=config.EPOCHS,
            batch_size=config.BATCH_SIZE,
            validation_data=validation_data,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=1,
        )
        return self.history

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate predictions."""
        return self.model.predict(X, verbose=0).flatten()

    def summary(self):
        """Print model summary."""
        self.model.summary()


def run_gru(X_train, y_train, X_test, label="GRU"):
    """Convenience function to train and predict with GRU."""
    input_shape = (X_train.shape[1], X_train.shape[2])
    model = GRUModel(input_shape, name=label)
    history = model.train(X_train, y_train)
    predictions = model.predict(X_test)
    return predictions, history
