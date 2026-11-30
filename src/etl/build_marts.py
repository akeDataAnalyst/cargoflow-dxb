"""
Star Schema ETL Mart Builder for CargoFlow DXB
----------------------------------------------
Transforms scrubbed staging feeds (data/02_staging/) into enterprise dimensional
models (4 Dimensions + 3 Facts), writing outputs to both Parquet files and
a local DuckDB analytical warehouse (data/03_marts/cargoflow_dxb.duckdb).
"""

import duckdb
import numpy as np
import pandas as pd
from src import config


def build_dimension_tables() -> dict:
    """Constructs the 4 static Star Schema dimension tables from src/config.py."""
    # 1. dim_terminals
    dim_terminals = pd.DataFrame([
        {
            "terminal_id": tid,
            "terminal_name": meta["name"],
            "dock_count": meta["docks"],
            "buildup_stations": meta["build_up_stations"],
            "forklift_fleet": meta["forklifts"],
            "specialization": meta["specialization"],
        }
        for tid, meta in config.TERMINALS.items()
    ])

    # 2. dim_airlines
    dim_airlines = pd.DataFrame([
        {
            "airline_code": a["code"],
            "awb_prefix": a["awb_prefix"],
            "airline_name": a["name"],
            "deal_type": a["deal_type"],
            "sla_cutoff_mins": a["sla_cutoff_mins"],
        }
        for a in config.AIRLINES
    ])

    # 3. dim_commodities
    dim_commodities = pd.DataFrame([
        {
            "commodity_code": ccode,
            "shc_code": meta["shc_code"],
            "priority_tier": meta["priority"],
            "base_dwell_multiplier": meta["base_dwell_multiplier"],
            "handling_rate_aed_kg": meta["handling_rate_aed_per_kg"],
        }
        for ccode, meta in config.COMMODITIES.items()
    ])

    # 4. dim_stages
    dim_stages = pd.DataFrame([
        {
            "stage_seq": s["stage_seq"],
            "stage_code": s["stage_code"],
            "iata_code": s["iata_code"],
            "stage_name": s["stage_name"],
            "source_system": s["source_system"],
            "target_dwell_mins": s["target_dwell_mins"],
        }
        for s in config.AWB_STAGES
    ])

    return {
        "dim_terminals": dim_terminals,
        "dim_airlines": dim_airlines,
        "dim_commodities": dim_commodities,
        "dim_stages": dim_stages,
    }


def build_fact_tables(calogi_df: pd.DataFrame, dock_df: pd.DataFrame, events_df: pd.DataFrame, resources_df: pd.DataFrame) -> dict:
    """Constructs fact_shipments, fact_shipment_milestones, and fact_resource_shifts."""

    # --- 1. Aggregate Shipment-Level Rollups from Milestone Events ---
    # Airside export handling dwell covers Stages 2 (Acceptance) through 7 (Aircraft Load)
    export_ops = events_df[events_df["stage_seq"].between(2, 7)]
    hub_rollups = (
        export_ops.groupby("awb_id", as_index=False)
        .agg(
            total_hub_dwell_mins=("actual_dwell_mins", "sum"),
            total_hub_queue_mins=("queue_mins", "sum"),
            completed_export_stages=("stage_seq", "count"),
        )
    )

    # Departure stage (Stage 8) holds the authoritative missed_cutoff_flag
    dep_flags = (
        events_df[events_df["stage_seq"] == 8][["awb_id", "missed_cutoff_flag"]]
        .drop_duplicates(subset=["awb_id"])
    )

    # --- 2. Build fact_shipments (1 row per AWB) ---
    fact_shipments = calogi_df.merge(
        dock_df[[
            "awb_id", "dock_door", "scheduled_arrival_ts", "actual_arrival_ts",
            "arrival_variance_mins", "dock_turnaround_mins", "actual_vgm_kg"
        ]],
        on="awb_id",
        how="left",
    ).merge(hub_rollups, on="awb_id", how="left").merge(dep_flags, on="awb_id", how="left")

    fact_shipments["missed_cutoff_flag"] = fact_shipments["missed_cutoff_flag"].fillna(False).astype(bool)
    fact_shipments["total_hub_dwell_mins"] = fact_shipments["total_hub_dwell_mins"].fillna(0.0).round(2)
    fact_shipments["total_hub_queue_mins"] = fact_shipments["total_hub_queue_mins"].fillna(0.0).round(2)

    # VGM Weight Discrepancy & Unbilled Revenue Leakage (AED)
    fact_shipments["actual_chargeable_kg"] = np.maximum(
        fact_shipments["actual_vgm_kg"].fillna(fact_shipments["declared_gross_kg"]),
        fact_shipments["volumetric_kg"],
    )
    fact_shipments["vgm_discrepancy_kg"] = (
        fact_shipments["actual_vgm_kg"] - fact_shipments["declared_gross_kg"]
    ).round(2)

    vgm_pct_gap = fact_shipments["vgm_discrepancy_kg"] / fact_shipments["declared_gross_kg"]
    fact_shipments["vgm_gap_flag"] = (vgm_pct_gap > config.COST_PARAMS["vgm_tolerance_pct"]).fillna(False)

    fact_shipments["booked_revenue_aed"] = (
        fact_shipments["booked_chargeable_kg"] * fact_shipments["handling_rate_aed_per_kg"]
    ).round(2)

    unbilled_kg = np.maximum(
        fact_shipments["actual_chargeable_kg"] - fact_shipments["booked_chargeable_kg"], 0.0
    )
    fact_shipments["unbilled_leakage_aed"] = np.where(
        fact_shipments["vgm_gap_flag"],
        (unbilled_kg * fact_shipments["handling_rate_aed_per_kg"]).round(2),
        0.00,
    )

    # SLA Missed Cut-Off Financial Penalty (AED)
    base_pen = config.COST_PARAMS["missed_cutoff_penalty_base_aed"]
    per_kg_pen = config.COST_PARAMS["missed_cutoff_penalty_per_kg_aed"]
    fact_shipments["sla_penalty_cost_aed"] = np.where(
        fact_shipments["missed_cutoff_flag"],
        (base_pen + fact_shipments["actual_chargeable_kg"] * per_kg_pen).round(2),
        0.00,
    )

    fact_shipments = fact_shipments.rename(columns={
        "commodity": "commodity_code",
        "scheduled_arrival_ts": "scheduled_truck_ts",
        "actual_arrival_ts": "actual_truck_ts",
    })

    # Reorder columns to match SQL Server Star Schema DDL
    ship_cols = [
        "awb_id", "airline_code", "terminal_id", "commodity_code", "route_code",
        "forwarder_name", "dock_door", "booking_ts", "scheduled_truck_ts",
        "actual_truck_ts", "cutoff_deadline_ts", "scheduled_dep_ts",
        "declared_gross_kg", "volumetric_kg", "actual_vgm_kg",
        "booked_chargeable_kg", "actual_chargeable_kg", "vgm_discrepancy_kg",
        "vgm_gap_flag", "booked_revenue_aed", "unbilled_leakage_aed",
        "arrival_variance_mins", "dock_turnaround_mins", "total_hub_dwell_mins",
        "total_hub_queue_mins", "missed_cutoff_flag", "sla_penalty_cost_aed"
    ]
    fact_shipments = fact_shipments[ship_cols]

    # --- 3. Build fact_shipment_milestones ---
    fact_milestones = events_df.copy()
    fact_milestones["dwell_variance_mins"] = (
        fact_milestones["actual_dwell_mins"] - fact_milestones["target_dwell_mins"]
    ).round(2)
    fact_milestones = fact_milestones.rename(columns={"shift": "shift_code"})
    fact_milestones.insert(0, "milestone_sk", np.arange(1, len(fact_milestones) + 1))

    mile_cols = [
        "milestone_sk", "awb_id", "stage_seq", "terminal_id", "shift_code",
        "stage_start_ts", "stage_end_ts", "target_dwell_mins",
        "actual_dwell_mins", "queue_mins", "dwell_variance_mins",
        "delay_reason_code", "missed_cutoff_flag"
    ]
    fact_milestones = fact_milestones[mile_cols]

    # --- 4. Build fact_resource_shifts ---
    fact_resources = resources_df.copy().rename(columns={"shift": "shift_code"})
    fact_resources.insert(0, "resource_sk", np.arange(1, len(fact_resources) + 1))

    res_cols = [
        "resource_sk", "terminal_id", "hour_ts", "shift_code",
        "active_shipments", "workload_kg", "scheduled_staff",
        "available_regular_staff", "required_staff", "overtime_hours",
        "effective_staff", "occupied_docks", "dock_utilization_pct",
        "active_forklifts", "regular_labour_cost_aed", "overtime_cost_aed",
        "equipment_cost_aed"
    ]
    fact_resources = fact_resources[res_cols]

    return {
        "fact_shipments": fact_shipments,
        "fact_shipment_milestones": fact_milestones,
        "fact_resource_shifts": fact_resources,
    }


def run_mart_pipeline() -> dict:
    """Executes the full Star Schema transformation and writes to Parquet + DuckDB."""
    print("[ETL Mart Builder] Loading scrubbed staging tables from data/02_staging/...")
    calogi_df = pd.read_parquet(config.STAGING_DIR / "staging_calogi.parquet")
    dock_df = pd.read_parquet(config.STAGING_DIR / "staging_dock.parquet")
    events_df = pd.read_parquet(config.STAGING_DIR / "staging_events.parquet")
    resources_df = pd.read_parquet(config.STAGING_DIR / "staging_resources.parquet")

    dims = build_dimension_tables()
    facts = build_fact_tables(calogi_df, dock_df, events_df, resources_df)
    all_tables = {**dims, **facts}

    # Save each Star Schema table to Parquet and register in DuckDB
    db_path = config.MARTS_DIR / "cargoflow_dxb.duckdb"
    if db_path.exists():
        db_path.unlink()

    con = duckdb.connect(str(db_path))
    con.execute("CREATE SCHEMA IF NOT EXISTS dw;")

    print(f"[ETL Mart Builder] Materializing {len(all_tables)} Star Schema tables to Parquet & DuckDB...")
    for table_name, df in all_tables.items():
        pq_path = config.MARTS_DIR / f"{table_name}.parquet"
        df.to_parquet(pq_path, index=False)
        con.register("temp_df", df)
        con.execute(f"CREATE TABLE dw.{table_name} AS SELECT * FROM temp_df;")
        con.unregister("temp_df")
        print(f"  - dw.{table_name:<26} -> {len(df):>8,} rows saved")

    con.close()

    # Print executive KPI snapshot from the newly built marts
    fs = facts["fact_shipments"]
    total_rev = fs["booked_revenue_aed"].sum()
    leakage = fs["unbilled_leakage_aed"].sum()
    sla_pen = fs["sla_penalty_cost_aed"].sum()
    miss_rate = fs["missed_cutoff_flag"].mean() * 100

    print("\n-- EXECUTIVE MART SNAPSHOT (2023-2025) --")
    print(f"  Total Shipments Modeled:     {len(fs):,}")
    print(f"  Booked Handling Revenue:     AED {total_rev:,.2f}")
    print(f"  Unbilled VGM Leakage:        AED {leakage:,.2f}")
    print(f"  Missed Cut-Off Rate:         {miss_rate:.2f}% (Penalty Exposure: AED {sla_pen:,.2f})")
    print(f"[ETL Mart Builder] Warehouse ready at {db_path}")

    return all_tables


if __name__ == "__main__":
    run_mart_pipeline()