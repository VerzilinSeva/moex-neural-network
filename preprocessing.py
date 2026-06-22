"""Preprocessing functions for LSTM input preparation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def prepare_dataset(
    df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    sequence_length: int = 30,
    train_size: float = 0.8,
):
    """Clean, scale and transform OHLCV data into LSTM sequences."""
    data = df.copy().dropna(subset=feature_columns + [target_column])
    data = data.sort_values("TRADEDATE").reset_index(drop=True)
    features = data[feature_columns].values.astype(float)
    target = data[[target_column]].values.astype(float)
    feature_scaler = MinMaxScaler(feature_range=(0, 1))
    target_scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_features = feature_scaler.fit_transform(features)
    scaled_target = target_scaler.fit_transform(target)
    X, y = [], []
    for i in range(sequence_length, len(data)):
        X.append(scaled_features[i - sequence_length:i])
        y.append(scaled_target[i, 0])
    X = np.array(X)
    y = np.array(y)
    split_index = int(len(X) * train_size)
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]
    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Train/test split failed. Increase the amount of historical data.")
    return X_train, X_test, y_train, y_test, feature_scaler, target_scaler, data


def inverse_target(values, target_scaler: MinMaxScaler):
    """Convert scaled target values back to original price scale."""
    arr = np.asarray(values).reshape(-1, 1)
    return target_scaler.inverse_transform(arr).ravel()
