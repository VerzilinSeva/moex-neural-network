"""LSTM model definition and training utilities."""
from __future__ import annotations

from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout, LSTM
from tensorflow.keras.models import Sequential


def build_lstm_model(input_shape, lstm_units_1: int = 128, lstm_units_2: int = 64, dropout_rate: float = 0.2):
    """Build two-layer LSTM model for one-step close price prediction."""
    model = Sequential([
        LSTM(lstm_units_1, return_sequences=True, input_shape=input_shape),
        Dropout(dropout_rate),
        LSTM(lstm_units_2, return_sequences=False),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def train_model(model, X_train, y_train, X_test, y_test, epochs: int = 25, batch_size: int = 16):
    """Train LSTM model with validation and early stopping."""
    callback = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    return model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[callback],
        verbose=1,
    )
