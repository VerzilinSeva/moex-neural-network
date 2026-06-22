"""Forecasting and metrics module."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def calculate_metrics(y_true, y_pred) -> dict:
    """Calculate MAE, RMSE and MAPE."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    return {"MAE": round(float(mae), 4), "RMSE": round(float(rmse), 4), "MAPE": round(float(mape), 4)}


def forecast_future(model, last_sequence, horizon: int, feature_scaler, target_scaler, feature_count: int, close_index: int = 3):
    """Iterative multi-step forecast."""
    current_sequence = np.array(last_sequence, dtype=float).copy()
    predictions_scaled = []
    for _ in range(horizon):
        pred_scaled = model.predict(current_sequence.reshape(1, current_sequence.shape[0], feature_count), verbose=0)[0, 0]
        predictions_scaled.append(pred_scaled)
        next_row = current_sequence[-1].copy()
        next_row[close_index] = pred_scaled
        current_sequence = np.vstack([current_sequence[1:], next_row])
    return target_scaler.inverse_transform(np.array(predictions_scaled).reshape(-1, 1)).ravel()


def make_forecast_dates(last_date, horizon: int) -> pd.DatetimeIndex:
    """Generate business dates after the last known trading date."""
    return pd.bdate_range(pd.to_datetime(last_date) + pd.Timedelta(days=1), periods=horizon)
