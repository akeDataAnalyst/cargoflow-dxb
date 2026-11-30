"""
Synthetic Hub Operations Simulator for CargoFlow DXB
----------------------------------------------------
Generates multi-source raw operational feeds (Calogi, OneCargo, Dock_Mgmt)
spanning 2023-2025 across dnata's DXB Freight Gates (FG2, FG4, FG5, FG6).
Includes diurnal flight waves, VGM weight gaps, cascading stage delays,
and realistic data-quality anomalies for downstream governance testing.
"""

import numpy as np
import pandas as pd
from faker import Faker
from src import config

fake = Faker()


def _assign_terminal(commodity: str, rng: np.random.Generator) -> str:
    """Routes cargo to the appropriate DXB Freight Gate based on commodity specialization."""
    if commodity == "PHARMA_COLD":
        return "FG6_PHARMA"
    if commodity == "ECOMMERCE":
        return "FG5_EXPRESS"
    if commodity == "PERISHABLES":
        return rng.choice(["FG6_PHARMA", "FG4_MULTI"], p=[0.65, 0.35])
    if commodity == "DANGEROUS_GOODS":
        return rng.choice(["FG2_GEN", "FG4_MULTI"], p=[0.40, 0.60])
    return rng.choice(["FG2_GEN", "FG4_MULTI"], p=[0.55, 0.45])


def _get_shift(hour: int) -> str:
    """Maps hour of day (0-23 GST) to DXB 24/7 operational shift."""
    if 6 <= hour < 14:
        return "MORNING"
    if 14 <= hour < 22:
        return "AFTERNOON"
    return "NIGHT_PEAK"


def generate_hub_datasets(n_shipments: int = config.DEFAULT_SHIPMENT_COUNT, seed: int = config.RANDOM_SEED) -> dict:
    """Generates raw Calogi, OneCargo, and Dock Management datasets."""
    rng = np.random.default_rng(seed)
    Faker.seed(seed)

    print(f"[1/4] Generating {n_shipments:,} Air Waybill (AWB) shipment headers ({config.SIM_START_DATE} to {config.SIM_END_DATE})...")

    # --- 1. Generate Booking Timestamps with Diurnal & Q4 Peak Seasonality ---
    start_ts = pd.Timestamp(config.SIM_START_DATE)
    end_ts = pd.Timestamp(config.SIM_END_DATE) + pd.Timedelta(hours=23, minutes=59)
    total_hours = int((end_ts - start_ts).total_seconds() // 3600)

    hour_grid = pd.date_range(start=start_ts, periods=total_hours, freq="h")
    # Weight night wave hours (20:00-04:00) and Q4 peak months (Oct-Dec) higher
    hour_weights = np.where((hour_grid.hour >= 20) | (hour_grid.hour <= 4), 1.65, 0.85)
    month_weights = np.where(hour_grid.month.isin([10, 11, 12]), 1.30, 1.00)
    combined_weights = (hour_weights * month_weights) / (hour_weights * month_weights).sum()

    sampled_hours = rng.choice(hour_grid, size=n_shipments, p=combined_weights)
    minute_offsets = pd.to_timedelta(rng.integers(0, 60, size=n_shipments), unit="m")
    booking_ts = pd.Series(sampled_hours) + minute_offsets

    # --- 2. Assign Airlines, Routes, Commodities & Freight Gates ---
    airline_codes = [a["code"] for a in config.AIRLINES]
    airline_probs = [a["volume_share"] for a in config.AIRLINES]
    airline_map = {a["code"]: a for a in config.AIRLINES}

    chosen_airlines = rng.choice(airline_codes, size=n_shipments, p=airline_probs)
    route_codes = [r["route_code"] for r in config.ROUTES]
    chosen_routes = rng.choice(route_codes, size=n_shipments)

    comm_keys = list(config.COMMODITIES.keys())
    comm_probs = [config.COMMODITIES[k]["share"] for k in comm_keys]
    chosen_commodities = rng.choice(comm_keys, size=n_shipments, p=comm_probs)

    terminals = [_assign_terminal(c, rng) for c in chosen_commodities]

    # Authentic 11-digit IATA AWB numbers: e.g., 141-84920143
    serials = rng.choice(range(1000000, 9999999), size=n_shipments, replace=False)
    check_digits = serials % 7
    awb_numbers = [
        f"{airline_map[ac]['awb_prefix']}-{ser}{chk}"
        for ac, ser, chk in zip(chosen_airlines, serials, check_digits)
    ]

    # Forwarder & Shipper metadata
    forwarders = [
        "DHL Global Forwarding", "Kuehne+Nagel Dubai", "DB Schenker", "DSV Air & Sea",
        "Expeditors Middle East", "Aramex Freight", "Agility Logistics", "Hellmann Worldwide"
    ]
    chosen_forwarders = rng.choice(forwarders, size=n_shipments)

    # --- 3. Weights, Volumetric Weight & VGM Discrepancy Simulation ---
    # Log-normal cargo weight distribution (typical air freight 45kg to 4,500kg)
    declared_gross_kg = np.round(np.clip(rng.lognormal(mean=5.6, sigma=1.05, size=n_shipments), 25, 8500), 1)
    volumetric_kg = np.round(declared_gross_kg * rng.uniform(0.85, 1.30, size=n_shipments), 1)

    # ~18% of shipments have under-declared weight (>5% VGM gap discovered at acceptance scale)
    has_vgm_gap = rng.random(size=n_shipments) < 0.18
    vgm_multiplier = np.where(
        has_vgm_gap,
        rng.uniform(1.06, 1.24, size=n_shipments),
        rng.uniform(0.985, 1.02, size=n_shipments),
    )
    actual_vgm_kg = np.round(declared_gross_kg * vgm_multiplier, 1)
    booked_chargeable_kg = np.maximum(declared_gross_kg, volumetric_kg)
    actual_chargeable_kg = np.maximum(actual_vgm_kg, volumetric_kg)

    handling_rates = np.array([config.COMMODITIES[c]["handling_rate_aed_per_kg"] for c in chosen_commodities])
    sla_cutoffs = np.array([airline_map[ac]["sla_cutoff_mins"] for ac in chosen_airlines])

    # Scheduled flight departure is 12 to 20 hours after booking confirmation
    lead_hours = rng.integers(12, 21, size=n_shipments)
    scheduled_dep_ts = booking_ts + pd.to_timedelta(lead_hours, unit="h")
    cutoff_deadline_ts = scheduled_dep_ts - pd.to_timedelta(sla_cutoffs, unit="m")

    # Build Calogi Bookings Table
    calogi_df = pd.DataFrame({
        "awb_id": awb_numbers,
        "booking_ts": booking_ts,
        "scheduled_dep_ts": scheduled_dep_ts,
        "cutoff_deadline_ts": cutoff_deadline_ts,
        "airline_code": chosen_airlines,
        "route_code": chosen_routes,
        "terminal_id": terminals,
        "commodity": chosen_commodities,
        "shc_code": [config.COMMODITIES[c]["shc_code"] for c in chosen_commodities],
        "priority": [config.COMMODITIES[c]["priority"] for c in chosen_commodities],
        "forwarder_name": chosen_forwarders,
        "declared_gross_kg": declared_gross_kg,
        "volumetric_kg": volumetric_kg,
        "booked_chargeable_kg": booked_chargeable_kg,
        "handling_rate_aed_per_kg": handling_rates,
    })

    # --- 4. Simulate Landside Truck Appointments (Dock_Mgmt Feed) ---
    print("[2/4] Simulating landside truck appointments & dock turnaround logs...")
    # Scheduled truck arrival ~9.5 to 12.5 hours before flight departure
    scheduled_truck_ts = scheduled_dep_ts - pd.to_timedelta(rng.integers(570, 750, size=n_shipments), unit="m")
    # 16% of forwarder trucks arrive late (>30 mins past appointment window)
    late_truck_flag = rng.random(size=n_shipments) < 0.16
    arrival_variance_mins = np.where(
        late_truck_flag,
        rng.integers(35, 130, size=n_shipments),
        rng.integers(-20, 28, size=n_shipments),
    )
    actual_truck_arrival_ts = scheduled_truck_ts + pd.to_timedelta(arrival_variance_mins, unit="m")

    dock_numbers = [
        f"{t.split('_')[0]}-D{rng.integers(1, config.TERMINALS[t]['docks'] + 1):02d}"
        for t in terminals
    ]
    # Gate-to-dock wait + unloading time (longer during NIGHT_PEAK or late truck arrivals)
    arr_hours = actual_truck_arrival_ts.dt.hour
    peak_penalty = np.where((arr_hours >= 21) | (arr_hours <= 4), 18, 0)
    dock_turnaround_mins = np.clip(
        rng.normal(loc=34, scale=12, size=n_shipments) + peak_penalty + np.where(late_truck_flag, 15, 0),
        15, 160
    ).round(1)

    dock_df = pd.DataFrame({
        "appointment_id": [f"APT-{i:07d}" for i in range(1, n_shipments + 1)],
        "awb_id": awb_numbers,
        "terminal_id": terminals,
        "dock_door": dock_numbers,
        "forwarder_name": chosen_forwarders,
        "scheduled_arrival_ts": scheduled_truck_ts,
        "actual_arrival_ts": actual_truck_arrival_ts,
        "arrival_variance_mins": arrival_variance_mins,
        "dock_turnaround_mins": dock_turnaround_mins,
        "actual_vgm_kg": actual_vgm_kg,
    })

    # --- 5. Simulate 12-Stage IATA Cargo iQ Event Logs (OneCargo Feed) ---
    print("[3/4] Generating 12-stage IATA Cargo iQ milestone events & delay attribution...")
    event_records = []

    # Pre-compute per-shipment baseline factors
    comm_mults = np.array([config.COMMODITIES[c]["base_dwell_multiplier"] for c in chosen_commodities])

    for i in range(n_shipments):
        awb = awb_numbers[i]
        term = terminals[i]
        comm = chosen_commodities[i]
        mult = comm_mults[i]
        late_truck = late_truck_flag[i]
        vgm_gap = has_vgm_gap[i]

        # Stage 1 starts at booking; Stage 2 aligns with landside truck arrival
        curr_ts = booking_ts.iloc[i]
        truck_ts = actual_truck_arrival_ts.iloc[i]
        dep_sched = scheduled_dep_ts.iloc[i]
        cutoff_ts = cutoff_deadline_ts.iloc[i]

        missed_cutoff = False
        actual_flight_dep = dep_sched

        for stage in config.AWB_STAGES:
            seq = stage["stage_seq"]
            scode = stage["stage_code"]
            iata = stage["iata_code"]
            target_mins = stage["target_dwell_mins"]

            if seq == 1:
                stage_start = curr_ts
            elif seq == 2:
                # Acceptance starts when truck arrives at dock
                stage_start = max(curr_ts, truck_ts)
            elif seq == 8:
                # Flight departure: if Stage 7 finished past cutoff, shipment rolls to next flight (+6h)
                if curr_ts > cutoff_ts:
                    missed_cutoff = True
                    actual_flight_dep = dep_sched + pd.Timedelta(hours=6)
                stage_start = max(curr_ts, actual_flight_dep - pd.Timedelta(minutes=15))
            elif seq == 9:
                # Inbound arrival after ~5.5 hr flight duration
                stage_start = actual_flight_dep + pd.Timedelta(hours=5, minutes=30)
            else:
                stage_start = curr_ts

            shift = _get_shift(stage_start.hour)
            shift_mult = 1.28 if shift == "NIGHT_PEAK" else (1.08 if shift == "AFTERNOON" else 0.92)

            # Sample realistic right-skewed dwell duration (Gamma distribution)
            expected_dwell = target_mins * mult * shift_mult
            actual_dwell = float(np.round(rng.gamma(shape=3.2, scale=expected_dwell / 3.2), 1))

            # Inject specific operational bottlenecks & delay reason codes
            delay_reason = None
            if seq == 2 and late_truck:
                actual_dwell += float(rng.integers(15, 45))
                delay_reason = "LATE_FORWARDER_TRUCK"
            elif seq == 2 and vgm_gap:
                actual_dwell += float(rng.integers(20, 50))
                delay_reason = "DOCK_CONGESTION"
            elif seq == 3 and shift == "NIGHT_PEAK" and rng.random() < 0.14:
                actual_dwell += float(rng.integers(35, 95))
                delay_reason = "SCREENING_QUEUE_BACKLOG"
            elif seq == 4 and comm == "DANGEROUS_GOODS" and rng.random() < 0.22:
                actual_dwell += float(rng.integers(60, 150))
                delay_reason = "DGR_DECLARATION_DISCREPANCY"
            elif seq == 4 and comm == "PHARMA_COLD" and rng.random() < 0.12:
                actual_dwell += float(rng.integers(40, 100))
                delay_reason = "CEIV_PHARMA_DOC_HOLD"
            elif seq == 5 and shift == "NIGHT_PEAK" and rng.random() < 0.16:
                actual_dwell += float(rng.integers(40, 110))
                delay_reason = "ULD_BUILDUP_MANPOWER_SHORTAGE"
            elif seq == 6 and rng.random() < 0.06:
                actual_dwell += float(rng.integers(25, 65))
                delay_reason = "FORKLIFT_GSE_UNAVAILABLE"
            elif seq == 11 and rng.random() < 0.11:
                actual_dwell += float(rng.integers(50, 180))
                delay_reason = "CUSTOMS_BAYAN_HOLD"

            # Queue wait is a fraction (35%-70%) of total stage dwell
            queue_mins = round(actual_dwell * float(rng.uniform(0.35, 0.70)), 1)
            stage_end = stage_start + pd.Timedelta(minutes=actual_dwell)

            event_records.append((
                awb, seq, scode, iata, stage["source_system"], term, shift,
                stage_start, stage_end, target_mins, actual_dwell, queue_mins,
                delay_reason, missed_cutoff
            ))
            curr_ts = stage_end

    events_df = pd.DataFrame(event_records, columns=[
        "awb_id", "stage_seq", "stage_code", "iata_code", "source_system",
        "terminal_id", "shift", "stage_start_ts", "stage_end_ts",
        "target_dwell_mins", "actual_dwell_mins", "queue_mins",
        "delay_reason_code", "missed_cutoff_flag"
    ])

    # --- 6. Inject Realistic Data-Quality Anomalies for Phase 3 Audit ---
    print("[4/4] Injecting cross-system data-quality anomalies & saving raw Parquet feeds...")
    n_events = len(events_df)

    # A. 1.8% missing milestone scans 
    keep_mask = rng.random(size=n_events) > 0.018
    events_dirty = events_df.loc[keep_mask].copy()

    # B. 1.2% duplicate scan transmissions
    dup_sample = events_dirty.sample(frac=0.012, random_state=seed)
    events_dirty = pd.concat([events_dirty, dup_sample], ignore_index=True)

    # C. 0.5% clock-skew anomalies (stage_end_ts earlier than stage_start_ts)
    skew_idx = events_dirty.sample(frac=0.005, random_state=seed + 1).index
    events_dirty.loc[skew_idx, "stage_end_ts"] = (
        events_dirty.loc[skew_idx, "stage_start_ts"] - pd.Timedelta(minutes=12)
    )

    # Save raw files to data/01_raw/
    calogi_path = config.RAW_DIR / "calogi_bookings.parquet"
    dock_path = config.RAW_DIR / "dock_appointments.parquet"
    events_path = config.RAW_DIR / "onecargo_events.parquet"

    calogi_df.to_parquet(calogi_path, index=False)
    dock_df.to_parquet(dock_path, index=False)
    events_dirty.to_parquet(events_path, index=False)

    print(f"Saved raw datasets:\n  - {calogi_path} ({len(calogi_df):,} rows)\n"
          f"  - {dock_path} ({len(dock_df):,} rows)\n  - {events_path} ({len(events_dirty):,} rows)")

    return {"calogi": calogi_df, "dock": dock_df, "events": events_dirty}


if __name__ == "__main__":
    generate_hub_datasets()