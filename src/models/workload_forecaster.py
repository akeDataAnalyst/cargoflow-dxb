"""
Hourly Tonnage & Workload Forecaster (Prophet) for CargoFlow DXB
----------------------------------------------------------------
Trains a Prophet time-series forecasting model on historical hourly cargo tonnage
from the DuckDB warehouse, predicting future volume surges across DXB Freight Gates.
"""

import duckdb
import joblib
import numpy as np
import pandas as pd
from prophet import Prophet
from pathlib import Path
from src import config


def train_workload_forecaster() -> dict:
    """Trains and serializes the Prophet hourly tonnage forecaster."""
    print("[Workload Forecaster] Connecting to DuckDB warehouse...")
    db_path = config.MARTS_DIR / "cargoflow_dxb.duckdb"
    if not db_path.exists():
        raise FileNotFoundError(f"DuckDB warehouse not found at {db_path}. Run build_marts.py first!")

    con = duckdb.connect(str(db_path), read_only=True)
    query = """
        SELECT 
            hour_ts,
            SUM(workload_kg) as workload_kg
        FROM dw.fact_resource_shifts
        GROUP BY hour_ts
        ORDER BY hour_ts
    """
    df = con.execute(query).df()
    con.close()

    print(f"  - Loaded {len(df):,} hourly aggregate records from DuckDB.")

    df["hour_ts"] = pd.to_datetime(df["hour_ts"])
    prophet_df = df.rename(columns={"hour_ts": "ds", "workload_kg": "y"})

    # Train/Test split: Train on data up to Dec 2025, forecast remainder
    train_df = prophet_df[prophet_df["ds"] < "2025-12-01"]
    test_df = prophet_df[prophet_df["ds"] >= "2025-12-01"]

    print(f"  - Training Prophet model on {len(train_df):,} hours (up to Dec 2025)...")
    model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=True)
    model.fit(train_df)

    print("  - Generating future workload forecast...")
    future = model.make_future_dataframe(periods=len(test_df), freq="h")
    forecast = model.predict(future)

    # Save artifacts
    base_dir = config.DATA_DIR.parent
    pred_dir = base_dir / "data" / "04_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    forecast_path = pred_dir / "workload_forecast_results.parquet"
    forecast.to_parquet(forecast_path, index=False)

    model_dir = base_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "workload_forecaster.joblib"
    joblib.dump(model, model_path)

    print(f"[Workload Forecaster] Successfully saved model to {model_path}")
    print(f"[Workload Forecaster] Successfully saved forecast to {forecast_path}")

    return {
        "model": model,
        "forecast": forecast,
    }


if __name__ == "__main__":
    train_workload_forecaster()