"""
Data Quality Governance & Cleansing Pipeline for CargoFlow DXB
--------------------------------------------------------------
Reads raw multi-source operational feeds (Calogi, Dock_Mgmt, OneCargo),
executes automated validation checks, cleans duplicate scans and clock skews,
flags cross-system timestamp discrepancies, and saves scrubbed tables to data/02_staging/.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from src import config


def run_quality_pipeline(seed: int = config.RANDOM_SEED) -> dict:
    """Executes data-quality checks, cleaning, and staging transformation."""
    print("[ETL Quality Pipeline] Starting data validation and cleansing...")

    # 1. Load raw datasets
    calogi_path = config.RAW_DIR / "calogi_bookings.parquet"
    dock_path = config.RAW_DIR / "dock_appointments.parquet"
    events_path = config.RAW_DIR / "onecargo_events.parquet"
    resources_path = config.RAW_DIR / "resource_shifts.parquet"

    if not all(p.exists() for p in [calogi_path, dock_path, events_path, resources_path]):
        raise FileNotFoundError("Raw datasets missing! Run hub_simulator.py and resource_simulator.py first.")

    calogi_df = pd.read_parquet(calogi_path)
    dock_df = pd.read_parquet(dock_path)
    events_df = pd.read_parquet(events_path)
    resources_df = pd.read_parquet(resources_path)

    print(f"  - Loaded raw rows -> Calogi: {len(calogi_df):,}, Dock: {len(dock_df):,}, Events: {len(events_df):,}")

    # 2. Clean OneCargo Event Log (Anomalies & Duplicate Scans)
    initial_event_count = len(events_df)

    # A. Drop duplicate (awb_id, stage_seq) scan transmissions
    events_clean = events_df.drop_duplicates(subset=["awb_id", "stage_seq"], keep="first").copy()
    duplicates_dropped = initial_event_count - len(events_clean)

    # B. Fix clock-skew anomalies (where stage_end_ts < stage_start_ts)
    skew_mask = events_clean["stage_end_ts"] < events_clean["stage_start_ts"]
    clock_skews_fixed = skew_mask.sum()
    if clock_skews_fixed > 0:
        # Correct end time by re-adding target dwell duration
        events_clean.loc[skew_mask, "stage_end_ts"] = (
            events_clean.loc[skew_mask, "stage_start_ts"] + 
            pd.to_timedelta(events_clean.loc[skew_mask, "target_dwell_mins"], unit="m")
        )
        events_clean.loc[skew_mask, "actual_dwell_mins"] = events_clean.loc[skew_mask, "target_dwell_mins"]

    # C. Assert non-negative dwell & queue durations
    events_clean["actual_dwell_mins"] = np.maximum(events_clean["actual_dwell_mins"], 1.0)
    events_clean["queue_mins"] = np.maximum(events_clean["queue_mins"], 0.0)

    print(f"  [Cleansing Summary] Dropped {duplicates_dropped:,} duplicate scans; fixed {clock_skews_fixed:,} clock skews.")

    # 3. Validate Calogi & Dock Feeds
    # Assert temporal bounds (2023-2025)
    calogi_clean = calogi_df[
        (calogi_df["booking_ts"] >= pd.Timestamp(config.SIM_START_DATE)) &
        (calogi_df["booking_ts"] <= pd.Timestamp(config.SIM_END_DATE) + pd.Timedelta(days=1))
    ].copy()

    dock_clean = dock_df.copy()

    # 4. Cross-System Reconciliation Audit (OneCargo vs. Dock Management)
    # Check appointment arrival vs. Stage 2 acceptance start lag
    stage2_accept = events_clean[events_clean["stage_seq"] == 2][["awb_id", "stage_start_ts"]]
    reconciliation = dock_clean.merge(stage2_accept, on="awb_id", how="inner")
    reconciliation["system_lag_mins"] = (
        reconciliation["stage_start_ts"] - reconciliation["actual_arrival_ts"]
    ).dt.total_seconds() / 60.0

    exceeds_lag = (reconciliation["system_lag_mins"].abs() > config.MAX_ACCEPTABLE_SOURCE_LAG_MINS).sum()
    print(f"  [Reconciliation Audit] Checked {len(reconciliation):,} shipments across Dock & OneCargo. "
          f"Found {exceeds_lag:,} records exceeding {config.MAX_ACCEPTABLE_SOURCE_LAG_MINS}m timestamp lag threshold.")

    # 5. Save Scrubbed Staging Datasets to data/02_staging/
    staging_calogi = config.STAGING_DIR / "staging_calogi.parquet"
    staging_dock = config.STAGING_DIR / "staging_dock.parquet"
    staging_events = config.STAGING_DIR / "staging_events.parquet"
    staging_resources = config.STAGING_DIR / "staging_resources.parquet"

    calogi_clean.to_parquet(staging_calogi, index=False)
    dock_clean.to_parquet(staging_dock, index=False)
    events_clean.to_parquet(staging_events, index=False)
    resources_df.to_parquet(staging_resources, index=False)

    print(f"[ETL Quality Pipeline] Successfully validated and saved staging datasets to {config.STAGING_DIR}")

    return {
        "calogi": calogi_clean,
        "dock": dock_clean,
        "events": events_clean,
        "resources": resources_df,
        "duplicates_dropped": duplicates_dropped,
        "clock_skews_fixed": clock_skews_fixed,
    }


if __name__ == "__main__":
    run_quality_pipeline()