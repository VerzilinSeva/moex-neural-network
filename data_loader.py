"""Data loading module for MOEX ISS."""
from __future__ import annotations

import os
import requests
import pandas as pd


def load_moex_history(
    ticker: str,
    start_date: str,
    end_date: str,
    engine: str = "stock",
    market: str = "shares",
    board: str = "TQBR",
) -> pd.DataFrame:
    """Load historical OHLCV candles from Moscow Exchange ISS API."""
    ticker = ticker.upper().strip()
    url = (
        f"https://iss.moex.com/iss/history/engines/{engine}/markets/{market}/"
        f"boards/{board}/securities/{ticker}.json"
    )
    rows = []
    start = 0
    while True:
        params = {"from": start_date, "till": end_date, "start": start, "iss.meta": "off"}
        response = requests.get(url, params=params, timeout=20)
        response.raise_for_status()
        payload = response.json()
        history = payload.get("history", {})
        columns = history.get("columns", [])
        data = history.get("data", [])
        if not data:
            break
        rows.extend(data)
        start += len(data)
        if len(data) < 100:
            break
    if not rows:
        raise ValueError(f"No MOEX data found for ticker {ticker}")
    df = pd.DataFrame(rows, columns=columns)
    required = ["TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE", "VOLUME"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns from MOEX response: {missing}")
    df = df[required].copy()
    df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"])
    for col in ["OPEN", "HIGH", "LOW", "CLOSE", "VOLUME"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=required)
    df = df.sort_values("TRADEDATE").drop_duplicates("TRADEDATE").reset_index(drop=True)
    if len(df) < 60:
        raise ValueError("Not enough observations for LSTM training. Increase the date range.")
    return df


def save_raw_data(df: pd.DataFrame, ticker: str, folder: str = "data/raw") -> str:
    """Save raw data to CSV."""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{ticker.upper()}_raw.csv")
    df.to_csv(path, index=False)
    return path
