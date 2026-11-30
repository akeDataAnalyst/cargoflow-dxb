"""
Central Configuration for CargoFlow DXB
---------------------------------------
Single source of truth for paths, 2023-2025 simulation bounds,
actual dnata DXB Freight Gate topology, IATA Cargo iQ 12-stage AWB milestones,
SLA cut-off rules, VGM tolerances, and AED financial parameters.
"""

from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

# ------------------------------------------------
# 1. Directory Paths & Lakehouse Medallion Layers
# --------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "01_raw"
STAGING_DIR = DATA_DIR / "02_staging"
MARTS_DIR = DATA_DIR / "03_marts"
PREDICTIONS_DIR = DATA_DIR / "04_predictions"
SQL_DIR = ROOT_DIR / "sql"

for _dir in (RAW_DIR, STAGING_DIR, MARTS_DIR, PREDICTIONS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 2. Simulation Horizon & Reproducibility (Strictly 2023-2025)
# ---------------------------------------------------------------------------
RANDOM_SEED = int(os.getenv("RANDOM_SEED", 42))
SIM_START_DATE = "2023-01-01"
SIM_END_DATE = "2025-12-31"
DEFAULT_SHIPMENT_COUNT = int(os.getenv("SIM_SHIPMENT_COUNT", 60000))

# ---------------------------------------------------------------------------
# 3. Real dnata DXB Freight Gate & Facility Topology
# ---------------------------------------------------------------------------
# Reflects actual dnata Cargo operations across Dubai Cargo Village & DAFZA
TERMINALS = {
    "FG2_GEN": {
        "name": "DXB Freight Gate 2 (General & Consolidation)",
        "docks": 18,
        "build_up_stations": 24,
        "forklifts": 16,
        "specialization": "GENERAL",
    },
    "FG4_MULTI": {
        "name": "DXB Freight Gate 4 (Multi-Airline Hub)",
        "docks": 22,
        "build_up_stations": 28,
        "forklifts": 20,
        "specialization": "MIXED",
    },
    "FG5_EXPRESS": {
        "name": "DXB Freight Gate 5A/5B (Express & E-Commerce)",
        "docks": 14,
        "build_up_stations": 18,
        "forklifts": 12,
        "specialization": "EXPRESS",
    },
    "FG6_PHARMA": {
        "name": "DXB Freight Gate 6 / DFC (CEIV Pharma & Cool Chain)",
        "docks": 10,
        "build_up_stations": 12,
        "forklifts": 8,
        "specialization": "PHARMA_COLD",
    },
}

# 24/7 Airport Hub Shift Pattern (Dubai Gulf Standard Time - GST / UTC+4)
SHIFTS = {
    "MORNING": {"start_hour": 6, "end_hour": 14, "label": "Morning Shift (06:00-14:00)"},
    "AFTERNOON": {"start_hour": 14, "end_hour": 22, "label": "Afternoon Shift (14:00-22:00)"},
    "NIGHT_PEAK": {"start_hour": 22, "end_hour": 6, "label": "Night Wave Peak (22:00-06:00)"},
}

# ---------------------------------------------------------------------------
# 4. Partner Airlines Handled by dnata at DXB (with IATA Prefixes & SLAs)
# ---------------------------------------------------------------------------
# Note: dnata serves 230+ customer airlines at DXB/DWC (distinct from EK self-handling)
AIRLINES = [
    {"code": "FZ", "awb_prefix": "141", "name": "flydubai Cargo", "deal_type": "HUB_PARTNER", "sla_cutoff_mins": 150, "volume_share": 0.28},
    {"code": "LH", "awb_prefix": "020", "name": "Lufthansa Cargo", "deal_type": "BSA_TIER1", "sla_cutoff_mins": 210, "volume_share": 0.16},
    {"code": "BA", "awb_prefix": "125", "name": "IAG Cargo (British Airways)", "deal_type": "BSA_TIER1", "sla_cutoff_mins": 210, "volume_share": 0.15},
    {"code": "CX", "awb_prefix": "160", "name": "Cathay Cargo", "deal_type": "BSA_TIER1", "sla_cutoff_mins": 210, "volume_share": 0.14},
    {"code": "SQ", "awb_prefix": "618", "name": "Singapore Airlines Cargo", "deal_type": "BSA_TIER2", "sla_cutoff_mins": 210, "volume_share": 0.12},
    {"code": "TK", "awb_prefix": "235", "name": "Turkish Cargo", "deal_type": "INTERLINE_SLA", "sla_cutoff_mins": 180, "volume_share": 0.09},
    {"code": "ET", "awb_prefix": "071", "name": "Ethiopian Cargo", "deal_type": "ADHOC_CHARTER", "sla_cutoff_mins": 240, "volume_share": 0.06},
]

# Key Origin-Destination Corridors via DXB
ROUTES = [
    {"route_code": "DXB-LHR", "region": "EUROPE", "flight_type": "BELLY_WIDEBODY"},
    {"route_code": "DXB-FRA", "region": "EUROPE", "flight_type": "FREIGHTER"},
    {"route_code": "DXB-HKG", "region": "ASIA_PACIFIC", "flight_type": "FREIGHTER"},
    {"route_code": "DXB-SIN", "region": "ASIA_PACIFIC", "flight_type": "BELLY_WIDEBODY"},
    {"route_code": "DXB-BOM", "region": "SOUTH_ASIA", "flight_type": "BELLY_NARROWBODY"},
    {"route_code": "DXB-RUH", "region": "GCC_MENA", "flight_type": "BELLY_NARROWBODY"},
    {"route_code": "DXB-ADD", "region": "AFRICA", "flight_type": "FREIGHTER"},
]

# ---------------------------------------------------------------------------
# 5. IATA Special Handling Codes (SHC) & Commodity Tiers
# ---------------------------------------------------------------------------
COMMODITIES = {
    "GENERAL": {
        "shc_code": "GEN",
        "share": 0.46,
        "base_dwell_multiplier": 1.00,
        "handling_rate_aed_per_kg": 1.45,
        "priority": "STANDARD",
    },
    "ECOMMERCE": {
        "shc_code": "XPS",
        "share": 0.23,
        "base_dwell_multiplier": 0.80,
        "handling_rate_aed_per_kg": 2.10,
        "priority": "EXPRESS",
    },
    "PERISHABLES": {
        "shc_code": "PER",
        "share": 0.14,
        "base_dwell_multiplier": 0.75,
        "handling_rate_aed_per_kg": 2.65,
        "priority": "EXPRESS",
    },
    "PHARMA_COLD": {
        "shc_code": "PIL",
        "share": 0.10,
        "base_dwell_multiplier": 0.85,
        "handling_rate_aed_per_kg": 4.20,
        "priority": "CRITICAL",
    },
    "DANGEROUS_GOODS": {
        "shc_code": "DGR",
        "share": 0.07,
        "base_dwell_multiplier": 1.35,
        "handling_rate_aed_per_kg": 3.80,
        "priority": "CRITICAL",
    },
}

# ---------------------------------------------------------------------------
# 6. 12-Stage Air Waybill (AWB) Lifecycle (Aligned with IATA Cargo iQ)
# ---------------------------------------------------------------------------
AWB_STAGES = [
    {"stage_seq": 1, "stage_code": "BOOKING", "iata_code": "BKD", "stage_name": "Booking & Space Confirmed", "source_system": "Calogi", "target_dwell_mins": 30},
    {"stage_seq": 2, "stage_code": "ACCEPTANCE", "iata_code": "FOH", "stage_name": "Landside Dock Acceptance & VGM", "source_system": "Dock_Mgmt", "target_dwell_mins": 45},
    {"stage_seq": 3, "stage_code": "SCREENING", "iata_code": "CSD", "stage_name": "X-Ray / ETD Security Screening", "source_system": "OneCargo", "target_dwell_mins": 35},
    {"stage_seq": 4, "stage_code": "WAREHOUSE", "iata_code": "RCS", "stage_name": "Ready for Carriage & Racking", "source_system": "OneCargo", "target_dwell_mins": 85},
    {"stage_seq": 5, "stage_code": "BUILD_UP", "iata_code": "MAN", "stage_name": "ULD Pallet / Container Build-Up", "source_system": "OneCargo", "target_dwell_mins": 65},
    {"stage_seq": 6, "stage_code": "ULD_LOADING", "iata_code": "PRE", "stage_name": "ULD Weighing & Dolly Staging", "source_system": "OneCargo", "target_dwell_mins": 30},
    {"stage_seq": 7, "stage_code": "AIRCRAFT_LOAD", "iata_code": "LOD", "stage_name": "Ramp Transport & Aircraft Loading", "source_system": "OneCargo", "target_dwell_mins": 45},
    {"stage_seq": 8, "stage_code": "DEPARTURE", "iata_code": "DEP", "stage_name": "Flight Departure (Wheels Up)", "source_system": "OneCargo", "target_dwell_mins": 15},
    {"stage_seq": 9, "stage_code": "ARRIVAL", "iata_code": "ARR", "stage_name": "Inbound Flight Arrival", "source_system": "OneCargo", "target_dwell_mins": 30},
    {"stage_seq": 10, "stage_code": "BREAKDOWN", "iata_code": "RCF", "stage_name": "ULD Breakdown & Check-In", "source_system": "OneCargo", "target_dwell_mins": 60},
    {"stage_seq": 11, "stage_code": "CUSTOMS", "iata_code": "NFD", "stage_name": "Dubai Customs Clearance & Notify", "source_system": "Calogi", "target_dwell_mins": 70},
    {"stage_seq": 12, "stage_code": "DELIVERY", "iata_code": "DLV", "stage_name": "Final Consignee Door Delivery", "source_system": "Dock_Mgmt", "target_dwell_mins": 40},
]

# Standardized Root-Cause Exception Codes
DELAY_REASON_CODES = [
    "CUSTOMS_BAYAN_HOLD",
    "DGR_DECLARATION_DISCREPANCY",
    "SCREENING_QUEUE_BACKLOG",
    "ULD_BUILDUP_MANPOWER_SHORTAGE",
    "LATE_FORWARDER_TRUCK",
    "DOCK_CONGESTION",
    "CEIV_PHARMA_DOC_HOLD",
    "FORKLIFT_GSE_UNAVAILABLE",
]

# ---------------------------------------------------------------------------
# 7. Financial, SLA & Data-Quality Governance Parameters (AED)
# ---------------------------------------------------------------------------
COST_PARAMS = {
    "regular_hourly_wage_aed": 45.0,
    "overtime_hourly_wage_aed": 72.0,
    "forklift_gse_hourly_cost_aed": 58.0,
    "dock_operating_cost_per_hour_aed": 85.0,
    "missed_cutoff_penalty_base_aed": 1500.0,
    "missed_cutoff_penalty_per_kg_aed": 1.75,
    "cold_chain_excursion_claim_aed": 9500.0,
    "rework_handling_cost_per_awb_aed": 210.0,
    "vgm_tolerance_pct": 0.05,  # >5% actual vs booked weight triggers VGM re-rating
}

# Landside Dock & Data Quality Thresholds
TRUCK_APPOINTMENT_TOLERANCE_MINS = 30
MAX_ACCEPTABLE_SOURCE_LAG_MINS = 15  # Max lag allowed between Dock_Mgmt and OneCargo scans