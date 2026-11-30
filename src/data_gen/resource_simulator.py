"""
Synthetic Shift Workforce & Equipment Resource Simulator for CargoFlow DXB
--------------------------------------------------------------------------
Generates hourly staffing, overtime, forklift/GSE availability, and dock
utilization logs across DXB Freight Gates (2023-2025), aligned with actual
simulated shipment waves so capacity bottlenecks can be modeled accurately.
"""

import numpy as np
import pandas as pd
from src import config


def generate_resource_logs(seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    """Generates hourly shift workforce, overtime, and dock/GSE utilization logs."""
    rng = np.random.default_rng(seed + 100)

    events_path = config.RAW_DIR / "onecargo_events.parquet"
    calogi_path = config.RAW_DIR / "calogi_bookings.parquet"

    if not events_path.exists() or not calogi_path.exists():
        raise FileNotFoundError("Run hub_simulator.py first so shipment demand waves exist.")

    print("Building hourly shift workforce & equipment logs from 2023-2025 workload waves...")
    events = pd.read_parquet(events_path, columns=["awb_id", "stage_seq", "terminal_id", "stage_start_ts"])
    calogi = pd.read_parquet(calogi_path, columns=["awb_id", "booked_chargeable_kg"])

    # Measure active warehouse/build-up workload (Stages 2 to 6) per terminal & hour
    active_ops = events[events["stage_seq"].between(2, 6)].drop_duplicates(subset=["awb_id", "stage_seq"])
    active_ops = active_ops.merge(calogi, on="awb_id", how="left")
    active_ops["hour_ts"] = active_ops["stage_start_ts"].dt.floor("h")

    hourly_demand = (
        active_ops.groupby(["terminal_id", "hour_ts"], as_index=False)
        .agg(
            active_shipments=("awb_id", "count"),
            workload_kg=("booked_chargeable_kg", "sum"),
        )
    )

    # Create complete 24/7 hourly grid across all 4 DXB Freight Gates (2023-2025)
    full_hours = pd.date_range(
        start=f"{config.SIM_START_DATE} 00:00:00",
        end=f"{config.SIM_END_DATE} 23:00:00",
        freq="h",
    )

    grid = pd.MultiIndex.from_product(
        [list(config.TERMINALS.keys()), full_hours],
        names=["terminal_id", "hour_ts"],
    ).to_frame(index=False)

    df = grid.merge(hourly_demand, on=["terminal_id", "hour_ts"], how="left")
    df["active_shipments"] = df["active_shipments"].fillna(0).astype(int)
    df["workload_kg"] = df["workload_kg"].fillna(0.0).round(1)

    # Assign shift label
    hr = df["hour_ts"].dt.hour
    df["shift"] = np.where(
        (hr >= 6) & (hr < 14), "MORNING",
        np.where((hr >= 14) & (hr < 22), "AFTERNOON", "NIGHT_PEAK")
    )

    # Static roster baseline (intentionally under-rostered during NIGHT_PEAK waves to mirror real bottlenecks)
    base_staff_map = {
        "FG2_GEN": 34,
        "FG4_MULTI": 42,
        "FG5_EXPRESS": 28,
        "FG6_PHARMA": 20,
    }
    df["scheduled_staff"] = df["terminal_id"].map(base_staff_map)
    # Slight reduction on static night roster despite higher freighter waves
    df["scheduled_staff"] = np.where(
        df["shift"] == "NIGHT_PEAK",
        (df["scheduled_staff"] * 0.90).round().astype(int),
        df["scheduled_staff"],
    )

    # Unplanned absenteeism (~4%)
    absent_staff = rng.binomial(n=df["scheduled_staff"], p=0.04)
    df["available_regular_staff"] = np.maximum(df["scheduled_staff"] - absent_staff, 4)

    # Required staff based on standard productivity (~650 kg / worker-hour + 0.45 worker / shipment)
    required_staff = np.ceil((df["workload_kg"] / 650.0) + (df["active_shipments"] * 0.45)).astype(int)
    df["required_staff"] = np.maximum(required_staff, 4)

    # Overtime triggered whenever required_staff exceeds available_regular_staff
    staff_deficit = np.maximum(df["required_staff"] - df["available_regular_staff"], 0)
    # Overtime cap at 35% of regular roster; remaining deficit causes queue delays
    df["overtime_hours"] = np.minimum(staff_deficit, np.ceil(df["available_regular_staff"] * 0.35)).astype(int)
    df["effective_staff"] = df["available_regular_staff"] + df["overtime_hours"]

    # Equipment (Forklifts / GSE) & Dock Utilization
    total_docks = df["terminal_id"].map(lambda t: config.TERMINALS[t]["docks"])
    total_forklifts = df["terminal_id"].map(lambda t: config.TERMINALS[t]["forklifts"])

    df["total_docks"] = total_docks
    df["occupied_docks"] = np.minimum(
        total_docks,
        np.ceil(df["active_shipments"] * rng.uniform(0.55, 0.85, size=len(df))).astype(int)
    )
    df["dock_utilization_pct"] = ((df["occupied_docks"] / df["total_docks"]) * 100).round(1)

    df["total_forklifts"] = total_forklifts
    df["active_forklifts"] = np.minimum(
        total_forklifts,
        np.ceil(df["effective_staff"] * 0.48).astype(int)
    )

    # Hourly Labour & Equipment Cost (AED)
    df["regular_labour_cost_aed"] = (df["available_regular_staff"] * config.COST_PARAMS["regular_hourly_wage_aed"]).round(2)
    df["overtime_cost_aed"] = (df["overtime_hours"] * config.COST_PARAMS["overtime_hourly_wage_aed"]).round(2)
    df["equipment_cost_aed"] = (df["active_forklifts"] * config.COST_PARAMS["forklift_gse_hourly_cost_aed"]).round(2)

    out_path = config.RAW_DIR / "resource_shifts.parquet"
    df.to_parquet(out_path, index=False)
    print(f"Saved hourly resource logs: {out_path} ({len(df):,} rows)")
    return df


if __name__ == "__main__":
    generate_resource_logs()