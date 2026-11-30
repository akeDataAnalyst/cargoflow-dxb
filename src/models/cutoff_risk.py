"""
Flight Cut-Off Risk Classifier (LightGBM) for CargoFlow DXB
------------------------------------------------------------
Trains a gradient boosting model on historical Star Schema data (2023-2024 train,
2025 test) to predict missed flight cut-offs. Outputs trained models, evaluation
metrics, SHAP feature importance, and scored prediction artifacts.
"""

import duckdb
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import classification_report, roc_auc_score
from pathlib import Path
from src import config


def train_cutoff_risk_model(seed: int = config.RANDOM_SEED) -> dict:
    """Trains, evaluates, and serializes the LightGBM cut-off risk classifier."""
    print("[Cutoff Risk Model] Connecting to DuckDB warehouse...")
    db_path = config.MARTS_DIR / "cargoflow_dxb.duckdb"
    if not db_path.exists():
        raise FileNotFoundError(f"DuckDB warehouse not found at {db_path}. Run build_marts.py first!")

    con = duckdb.connect(str(db_path), read_only=True)
    query = """
        SELECT 
            awb_id,
            airline_code,
            terminal_id,
            commodity_code,
            route_code,
            forwarder_name,
            booking_ts,
            declared_gross_kg,
            volumetric_kg,
            booked_chargeable_kg,
            arrival_variance_mins,
            dock_turnaround_mins,
            total_hub_dwell_mins,
            vgm_gap_flag,
            missed_cutoff_flag
        FROM dw.fact_shipments
    """
    df = con.execute(query).df()
    con.close()

    print(f"  - Loaded {len(df):,} shipment records from DuckDB.")

    # Feature Engineering
    df["booking_ts"] = pd.to_datetime(df["booking_ts"])
    df["booking_hour"] = df["booking_ts"].dt.hour
    df["booking_dow"] = df["booking_ts"].dt.dayofweek
    df["booking_month"] = df["booking_ts"].dt.month
    df["is_night_booking"] = ((df["booking_hour"] >= 22) | (df["booking_hour"] <= 5)).astype(int)

    feature_cols = [
        "airline_code", "terminal_id", "commodity_code", "route_code",
        "declared_gross_kg", "booked_chargeable_kg", "arrival_variance_mins",
        "dock_turnaround_mins", "vgm_gap_flag", "booking_hour", 
        "booking_dow", "booking_month", "is_night_booking"
    ]
    target_col = "missed_cutoff_flag"

    # Convert categorical columns for LightGBM
    for col in ["airline_code", "terminal_id", "commodity_code", "route_code"]:
        df[col] = df[col].astype("category")

    df[target_col] = df[target_col].astype(int)

    # Time-based split: Train on 2023-2024, Test on 2025
    train_df = df[df["booking_ts"].dt.year < 2025]
    test_df = df[df["booking_ts"].dt.year == 2025].copy()

    X_train, y_train = train_df[feature_cols], train_df[target_col]
    X_test, y_test = test_df[feature_cols], test_df[target_col]

    print(f"  - Training Set (2023-2024): {len(X_train):,} rows | Pos Rate: {y_train.mean()*100:.2f}%")
    print(f"  - Testing Set (2025):       {len(X_test):,} rows | Pos Rate: {y_test.mean()*100:.2f}%")

    # Train LightGBM Classifier
    print("[Cutoff Risk Model] Training LightGBM classifier...")
    model = lgb.LGBMClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=6,
        class_weight="balanced",
        random_state=seed,
        verbose=-1
    )
    model.fit(X_train, y_train)

    # Evaluate
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_proba >= 0.5).astype(int)
    auc = roc_auc_score(y_test, y_pred_proba)

    print(f"\n--- MODEL EVALUATION RESULTS (2025 Test Set) ---")
    print(f"ROC-AUC Score: {auc:.4f}")
    print(classification_report(y_test, y_pred))

    # Assign predictions back to test_df BEFORE selecting columns
    test_df["predicted_cutoff_prob"] = y_pred_proba
    test_df["predicted_cutoff_flag"] = y_pred

    # Save Predictions Artifact
    base_dir = config.DATA_DIR.parent
    predictions_dir = base_dir / "data" / "04_predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    
    pred_path = predictions_dir / "test_cutoff_predictions.parquet"
    test_df[["awb_id", "booking_ts", "missed_cutoff_flag", "predicted_cutoff_prob", "predicted_cutoff_flag"]].to_parquet(pred_path, index=False)
    
    pred_path = predictions_dir / "test_cutoff_predictions.parquet"
    test_df[["awb_id", "booking_ts", "missed_cutoff_flag", "predicted_cutoff_prob", "predicted_cutoff_flag"]].to_parquet(pred_path, index=False)

    # Serialize Model
    model_dir = base_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "cutoff_risk_model.joblib"
    joblib.dump(model, model_path)

    print(f"[Cutoff Risk Model] Successfully saved model to {model_path}")
    print(f"[Cutoff Risk Model] Successfully saved scored predictions to {pred_path}")

    return {
        "model": model,
        "auc": auc,
        "test_df": test_df,
    }


if __name__ == "__main__":
    train_cutoff_risk_model()