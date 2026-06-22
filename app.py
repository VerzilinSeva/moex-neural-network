"""Streamlit application for MOEX LSTM Predictor.
Run: streamlit run app.py
"""
from __future__ import annotations

import os
import numpy as np
import streamlit as st

from config import DEFAULT_TICKER, START_DATE, END_DATE, FEATURE_COLUMNS, TARGET_COLUMN, SEQUENCE_LENGTH, TRAIN_SIZE, EPOCHS, FORECAST_HORIZONS, MODEL_DIR
from data_loader import load_moex_history, save_raw_data
from model import build_lstm_model, train_model
from predictor import calculate_metrics, forecast_future, make_forecast_dates
from preprocessing import inverse_target, prepare_dataset
from visualization import plot_actual_vs_predicted, plot_history_and_forecast, plot_loss

st.set_page_config(page_title="MOEX LSTM Predictor", page_icon="📈", layout="wide")
st.title("Прогнозирование котировок MOEX на основе LSTM")
st.write("Приложение загружает исторические данные Московской биржи, обучает нейронную сеть LSTM и строит прогноз цены закрытия.")

with st.sidebar:
    st.header("Параметры")
    ticker = st.text_input("Тикер", value=DEFAULT_TICKER).upper().strip()
    start_date = st.date_input("Дата начала", value=np.datetime64(START_DATE).astype(object))
    end_date = st.date_input("Дата окончания", value=np.datetime64(END_DATE).astype(object))
    horizon_label = st.selectbox("Горизонт прогноза", list(FORECAST_HORIZONS.keys()), index=0)
    sequence_length = st.slider("Длина входной последовательности", 10, 90, SEQUENCE_LENGTH)
    epochs = st.slider("Количество эпох", 5, 100, EPOCHS)
    batch_size = st.selectbox("Размер batch", [8, 16, 32, 64], index=1)
    run_button = st.button("Построить прогноз", type="primary")

if run_button:
    try:
        horizon = FORECAST_HORIZONS[horizon_label]
        with st.spinner("Загрузка данных MOEX ISS..."):
            df = load_moex_history(ticker=ticker, start_date=str(start_date), end_date=str(end_date))
            save_raw_data(df, ticker)
        st.success(f"Загружено наблюдений: {len(df)}")
        st.dataframe(df.tail(10), use_container_width=True)
        with st.spinner("Подготовка данных..."):
            X_train, X_test, y_train, y_test, feature_scaler, target_scaler, prepared_df = prepare_dataset(
                df=df,
                feature_columns=FEATURE_COLUMNS,
                target_column=TARGET_COLUMN,
                sequence_length=sequence_length,
                train_size=TRAIN_SIZE,
            )
        with st.spinner("Обучение LSTM модели..."):
            lstm_model = build_lstm_model(input_shape=(X_train.shape[1], X_train.shape[2]))
            history = train_model(lstm_model, X_train, y_train, X_test, y_test, epochs=epochs, batch_size=batch_size)
        os.makedirs(MODEL_DIR, exist_ok=True)
        model_path = os.path.join(MODEL_DIR, f"{ticker}_lstm.keras")
        lstm_model.save(model_path)
        st.subheader("Обучение модели")
        st.plotly_chart(plot_loss(history), use_container_width=True)
        y_pred_scaled = lstm_model.predict(X_test, verbose=0).ravel()
        y_pred = inverse_target(y_pred_scaled, target_scaler)
        y_true = inverse_target(y_test, target_scaler)
        metrics = calculate_metrics(y_true, y_pred)
        col1, col2, col3 = st.columns(3)
        col1.metric("MAE", metrics["MAE"])
        col2.metric("RMSE", metrics["RMSE"])
        col3.metric("MAPE, %", metrics["MAPE"])
        test_dates = prepared_df["TRADEDATE"].iloc[-len(y_true):]
        st.plotly_chart(plot_actual_vs_predicted(test_dates, y_true, y_pred, ticker), use_container_width=True)
        last_sequence = np.concatenate([X_train, X_test], axis=0)[-1]
        forecast_values = forecast_future(
            model=lstm_model,
            last_sequence=last_sequence,
            horizon=horizon,
            feature_scaler=feature_scaler,
            target_scaler=target_scaler,
            feature_count=len(FEATURE_COLUMNS),
            close_index=FEATURE_COLUMNS.index("CLOSE"),
        )
        forecast_dates = make_forecast_dates(df["TRADEDATE"].iloc[-1], horizon)
        st.subheader("Прогноз")
        st.plotly_chart(plot_history_and_forecast(df, forecast_dates, forecast_values, ticker), use_container_width=True)
        st.write("Прогнозные значения:")
        st.table({"Дата": [d.strftime("%Y-%m-%d") for d in forecast_dates], "Прогноз CLOSE": [round(float(v), 2) for v in forecast_values]})
        st.info(f"Модель сохранена: {model_path}")
    except Exception as exc:
        st.error(f"Ошибка: {exc}")
else:
    st.info("Задайте параметры в боковой панели и нажмите «Построить прогноз».")
