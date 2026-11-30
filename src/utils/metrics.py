"""
Core Metric Calculation Utilities for CargoFlow DXB
---------------------------------------------------
Provides modular calculation functions for financial leakage, operational KPIs,
and machine learning performance evaluation.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support


def calculate_financial_leakage(df: pd.DataFrame) -> pd.DataFrame:
    """Computes unbilled VGM weight discrepancies and SLA penalty exposure."""
    df = df.copy()
    
    # VGM Gap: actual VGM exceeds declared gross by >5%
    if "actual_vgm_kg" in df.columns and "declared_gross_kg" in df.columns and "handling_rate_aed_per_kg" in df.columns:
        df["vgm_gap_flag"] = df["actual_vgm_kg"] > (df["declared_gross_kg"] * 1.05)
        df["unbilled_vgm_leakage_aed"] = np.where(
            df["vgm_gap_flag"],
            (df["actual_vgm_kg"] - df["declared_gross_kg"]) * df["handling_rate_aed_per_kg"],
            0.0
        )
    
    # SLA Penalty Exposure: AED 3.50 per chargeable kg on missed cut-offs
    if "missed_cutoff_flag" in df.columns and "booked_chargeable_kg" in df.columns:
        df["sla_penalty_exposure_aed"] = np.where(
            df["missed_cutoff_flag"] == 1,
            df["booked_chargeable_kg"] * 3.50,
            0.0
        )
        
    return df


def get_executive_summary_metrics(df: pd.DataFrame) -> dict:
    """Aggregates top-level executive KPIs from shipment records."""
    total_shipments = len(df)
    total_tonnage_kg = df["booked_chargeable_kg"].sum() if "booked_chargeable_kg" in df.columns else 0
    gross_revenue = (df["booked_chargeable_kg"] * df["handling_rate_aed_per_kg"]).sum() if "handling_rate_aed_per_kg" in df.columns else 0
    
    vgm_leakage = df["unbilled_vgm_leakage_aed"].sum() if "unbilled_vgm_leakage_aed" in df.columns else 0
    sla_penalties = df["sla_penalty_exposure_aed"].sum() if "sla_penalty_exposure_aed" in df.columns else 0
    total_exposure = vgm_leakage + sla_penalties
    
    missed_cutoffs = df["missed_cutoff_flag"].sum() if "missed_cutoff_flag" in df.columns else 0
    cutoff_risk_pct = (missed_cutoffs / total_shipments * 100) if total_shipments > 0 else 0.0

    return {
        "total_shipments": total_shipments,
        "total_tonnage_kg": total_tonnage_kg,
        "gross_revenue_aed": gross_revenue,
        "vgm_leakage_aed": vgm_leakage,
        "sla_penalties_aed": sla_penalties,
        "total_financial_exposure_aed": total_exposure,
        "missed_cutoffs_count": int(missed_cutoffs),
        "cutoff_risk_pct": cutoff_risk_pct
    }


def evaluate_classifier_performance(y_true: np.ndarray, y_pred_proba: np.ndarray, threshold: float = 0.5) -> dict:
    """Computes ROC-AUC, precision, recall, and F1-score for risk models."""
    y_pred = (y_pred_proba >= threshold).astype(int)
    auc = roc_auc_score(y_true, y_pred_proba)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)

    return {
        "roc_auc": auc,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }