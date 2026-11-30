"""
Prescriptive Capacity & Staffing Optimizer for CargoFlow DXB
--------------------------------------------------------------
Analyzes hourly workload and staffing from the DuckDB warehouse, applying
prescriptive optimization rules to minimize overtime costs (AED) and dock
congestion during DXB night-wave peaks.
"""

import duckdb
import pandas as pd
import numpy as np
from pathlib import Path
from src import config


def optimize_terminal_capacity() -> pd.DataFrame:
    """Runs prescriptive staffing optimization on DXB Freight Gate resource shifts."""
    print("[Capacity Optimizer] Connecting to DuckDB warehouse...")
    db_path = config.MARTS_DIR / "cargoflow_dxb.duckdb"
    if not db_path.exists():
        raise FileNotFoundError(f"DuckDB warehouse not found at {db_path}. Run build_marts.py first!")

    con = duckdb.connect(str(db_path), read_only=True)
    query = """
        SELECT 
            hour_ts,
            terminal_id,
            shift_code,
            active_shipments,
            workload_kg,
            scheduled_staff,
            available_regular_staff,
            required_staff,
            effective_staff,
            occupied_docks,
            dock_utilization_pct,
            overtime_hours,
            overtime_cost_aed
        FROM dw.fact_resource_shifts
        ORDER BY hour_ts
    """
    df = con.execute(query).df()
    con.close()

    print(f"  - Loaded {len(df):,} hourly shift records from DuckDB.")

    # Prescriptive Optimization Logic
    # Rule: When workload exceeds the terminal's median by 25%, pre-allocate 3 regular staff to prevent overtime bottlenecks
    df["median_workload"] = df.groupby("terminal_id")["workload_kg"].transform("median")
    df["optimized_effective_staff"] = np.where(
        df["workload_kg"] > df["median_workload"] * 1.25,
        df["effective_staff"] + 3,
        df["effective_staff"]
    )

    # Recalculate simulated overtime hours and costs (AED 180/hr overtime rate)
    df["sim_overtime_hours"] = np.maximum(df["required_staff"] - df["optimized_effective_staff"], 0)
    df["sim_overtime_cost_aed"] = df["sim_overtime_hours"] * 180.0

    baseline_ot_cost = df["overtime_cost_aed"].sum()
    optimized_ot_cost = df["sim_overtime_cost_aed"].sum()
    net_savings = baseline_ot_cost - optimized_ot_cost

    print(f"\n--- PRESCRIPTIVE CAPACITY OPTIMIZATION SUMMARY ---")
    print(f"Baseline Overtime Cost:   AED {baseline_ot_cost:,.2f}")
    print(f"Optimized Overtime Cost:  AED {optimized_ot_cost:,.2f}")
    print(f"Net AED Overtime Savings: AED {net_savings:,.2f} ({(net_savings/baseline_ot_cost)*100:.1f}% reduction)")

    # Save optimization results artifact
    base_dir = config.DATA_DIR.parent
    predictions_dir = base_dir / "data" / "04_predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    
    out_path = predictions_dir / "capacity_optimization_results.parquet"
    df.to_parquet(out_path, index=False)
    print(f"[Capacity Optimizer] Successfully saved optimization results to {out_path}")

    return df


if __name__ == "__main__":
    optimize_terminal_capacity()