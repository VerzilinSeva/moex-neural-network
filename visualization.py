"""Plotly visualizations for application."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


def plot_history_and_forecast(df: pd.DataFrame, forecast_dates, forecast_values, ticker: str):
    """Build interactive chart with historical close and forecast close prices."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["TRADEDATE"], y=df["CLOSE"], mode="lines", name="Фактическая цена закрытия"))
    fig.add_trace(go.Scatter(x=forecast_dates, y=forecast_values, mode="lines+markers", name="Прогноз LSTM"))
    fig.update_layout(
        title=f"Прогноз котировок MOEX для {ticker.upper()}",
        xaxis_title="Дата",
        yaxis_title="Цена закрытия, руб.",
        hovermode="x unified",
        legend_title="Данные",
    )
    return fig


def plot_loss(history):
    """Build training and validation loss chart."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=history.history["loss"], mode="lines", name="loss"))
    if "val_loss" in history.history:
        fig.add_trace(go.Scatter(y=history.history["val_loss"], mode="lines", name="val_loss"))
    fig.update_layout(
        title="Изменение функции потерь в процессе обучения",
        xaxis_title="Эпоха",
        yaxis_title="MSE",
        hovermode="x unified",
    )
    return fig


def plot_actual_vs_predicted(dates, actual, predicted, ticker: str):
    """Build chart comparing actual and predicted close prices on test sample."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=actual, mode="lines", name="Фактические значения"))
    fig.add_trace(go.Scatter(x=dates, y=predicted, mode="lines", name="Прогноз модели"))
    fig.update_layout(
        title=f"Сравнение фактических и прогнозируемых значений для {ticker.upper()}",
        xaxis_title="Дата",
        yaxis_title="Цена закрытия, руб.",
        hovermode="x unified",
    )
    return fig
