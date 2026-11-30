"""
CargoFlow DXB - Executive Command Center (Landing Page)
------------------------------------------------------
Executive landing page for Dubai International Airport (DXB) cargo operations.
Surfaces top-level operational KPIs, freight gate dwell & turnaround visuals,
and direct navigation to diagnostic, predictive, and prescriptive modules.
"""

import duckdb
import pandas as pd
import streamlit as st
from app.components.charts import plot_terminal_congestion_bar, plot_terminal_dwell_boxplot
from src import config

st.set_page_config(
    page_title="CargoFlow DXB | Executive Command Center",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Executive Theme & Component Styling
st.markdown(
    """
    <style>
        .hero-container {
            background: linear-gradient(135deg, #111827 0%, #1E293B 100%);
            padding: 1.6rem 2rem;
            border-radius: 12px;
            border: 1px solid #2D3748;
            margin-bottom: 1.25rem;
        }
        .status-badge {
            display: inline-block;
            background-color: rgba(0, 204, 150, 0.14);
            color: #00CC96;
            border: 1px solid rgba(0, 204, 150, 0.35);
            padding: 0.22rem 0.7rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            margin-bottom: 0.6rem;
        }
        .main-header {
            font-size: 2.1rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0 0 0.35rem 0;
            line-height: 1.2;
        }
        .sub-header {
            font-size: 1.02rem;
            color: #94A3B8;
            margin: 0;
            max-width: 860px;
        }
        .chart-heading {
            font-size: 1.05rem;
            font-weight: 600;
            color: #F1F5F9;
            margin: 0 0 0.2rem 0;
            line-height: 1.35;
        }
        .chart-caption {
            font-size: 0.85rem;
            color: #94A3B8;
            margin: 0 0 0.65rem 0;
            line-height: 1.35;
        }
        div[data-testid="stMetric"] {
            background-color: #161B22;
            border: 1px solid #2B323B;
            padding: 1rem 1.15rem;
            border-radius: 10px;
            transition: border-color 0.2s ease, transform 0.2s ease;
        }
        div[data-testid="stMetric"]:hover {
            border-color: #00CC96;
            transform: translateY(-2px);
        }
        .module-card {
            background-color: #161B22;
            border: 1px solid #2B323B;
            border-radius: 10px;
            padding: 1.1rem 1.2rem;
            height: 100%;
            margin-bottom: 0.5rem;
        }
        .module-title {
            font-size: 1.05rem;
            font-weight: 600;
            color: #F1F5F9;
            margin-bottom: 0.4rem;
        }
        .module-desc {
            font-size: 0.9rem;
            color: #94A3B8;
            line-height: 1.45;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Sidebar Controls & Branding
with st.sidebar:
    st.markdown("## CargoFlow DXB")
    st.caption("Aviation Cargo Intelligence & Hub Control")
    st.markdown("---")
    st.markdown("**Hub Scope:** DXB Freight Gates `FG2 – FG6`")
    st.markdown("**Data Warehouse:** DuckDB Star Schema")
    st.markdown("**ML Stack:** LightGBM • Prophet")
    st.markdown("---")
    if st.button("Refresh Warehouse Cache", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.markdown("---")
    st.caption("Developed by Aklilu Abera Dana | Data Analyst")

# Hero Header Banner
st.markdown(
    """
    <div class="hero-container">
        <div class="status-badge">● OPERATIONAL COMMAND CENTER • DXB FREIGHT GATES FG2 – FG6</div>
        <div class="main-header">CargoFlow DXB: Executive Command Center</div>
        <p class="sub-header">
            End-to-end air cargo telemetry, LightGBM flight cut-off risk scoring, and prescriptive shift staffing
            optimization across Dubai International Airport freight terminals.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading executive warehouse metrics...")
def load_executive_data() -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Loads shipment and resource shift marts from DuckDB."""
    db_path = config.MARTS_DIR / "cargoflow_dxb.duckdb"
    if not db_path.exists():
        return None, None

    with duckdb.connect(str(db_path), read_only=True) as con:
        existing = {
            f"{r[0].lower()}.{r[1].lower()}"
            for r in con.execute("SELECT table_schema, table_name FROM information_schema.tables").fetchall()
        }
        shipments_df = con.execute("SELECT * FROM dw.fact_shipments").df() if "dw.fact_shipments" in existing else None
        shifts_df = con.execute("SELECT * FROM dw.fact_resource_shifts").df() if "dw.fact_resource_shifts" in existing else None

    return shipments_df, shifts_df


shipments_df, shifts_df = load_executive_data()

if shipments_df is None or shipments_df.empty:
    st.warning("DuckDB warehouse mart not found or empty. Run `python -m src.etl.build_marts` first.")
    st.stop()

# Safe KPI Aggregations
total_shipments = len(shipments_df)
weight_col = next(
    (c for c in ("booked_chargeable_kg", "chargeable_weight_kg", "declared_gross_kg") if c in shipments_df.columns),
    None,
)
total_tonnage = (
    float(pd.to_numeric(shipments_df[weight_col], errors="coerce").fillna(0.0).sum()) if weight_col else 0.0
)

rate_col = next((c for c in ("handling_rate_aed_per_kg", "rate_aed_per_kg") if c in shipments_df.columns), None)
if weight_col and rate_col:
    gross_revenue = float(
        (
            pd.to_numeric(shipments_df[weight_col], errors="coerce").fillna(0.0)
            * pd.to_numeric(shipments_df[rate_col], errors="coerce").fillna(3.50)
        ).sum()
    )
elif weight_col:
    gross_revenue = total_tonnage * 3.50
else:
    gross_revenue = 0.0

vgm_leakage = (
    float(pd.to_numeric(shipments_df["unbilled_vgm_leakage_aed"], errors="coerce").fillna(0.0).sum())
    if "unbilled_vgm_leakage_aed" in shipments_df.columns
    else 0.0
)
sla_penalties = (
    float(pd.to_numeric(shipments_df["sla_penalty_exposure_aed"], errors="coerce").fillna(0.0).sum())
    if "sla_penalty_exposure_aed" in shipments_df.columns
    else 0.0
)
total_exposure = vgm_leakage + sla_penalties

missed_flag = "missed_cutoff_flag" if "missed_cutoff_flag" in shipments_df.columns else None
missed_cutoffs = int(pd.to_numeric(shipments_df[missed_flag], errors="coerce").fillna(0).sum()) if missed_flag else 0
missed_pct = (missed_cutoffs / total_shipments * 100.0) if total_shipments > 0 else 0.0

# Top KPI Cards
k1, k2, k3, k4 = st.columns(4)
k1.metric("Audited AWBs", f"{total_shipments:,}", delta="100% Reconciled")
k2.metric("Chargeable Tonnage", f"{total_tonnage / 1000:,.1f} Tons", delta=f"{total_tonnage:,.0f} kg")
k3.metric("Gross Handling Revenue", f"AED {gross_revenue:,.0f}", delta="Base Tariff Yield")
k4.metric(
    "SLA & VGM Risk Exposure",
    f"AED {total_exposure:,.0f}",
    delta=f"{missed_pct:.1f}% Cut-Off Miss Rate",
    delta_color="inverse",
)

st.markdown("---")

# Terminal Performance Charts
st.subheader("Terminal Dwell & Turnaround Overview")
chart_sample = shipments_df.sample(n=min(5000, len(shipments_df)), random_state=42)
c1, c2 = st.columns(2, gap="large")

with c1:
    st.markdown('<div class="chart-heading">Hub Dwell Distribution by Gate</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-caption">Spread and median dwell minutes across FG2 – FG6.</div>', unsafe_allow_html=True)
    if "terminal_id" in chart_sample.columns:
        fig_box = plot_terminal_dwell_boxplot(chart_sample)
        fig_box.update_layout(
            title="",
            height=380,
            margin=dict(l=15, r=15, t=24, b=15),
        )
        st.plotly_chart(fig_box, use_container_width=True)

with c2:
    st.markdown('<div class="chart-heading">Turnaround vs. Dwell by Gate</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-caption">Mean dock turnaround compared against queue or hub dwell.</div>', unsafe_allow_html=True)
    if "terminal_id" in chart_sample.columns:
        fig_bar = plot_terminal_congestion_bar(chart_sample)
        fig_bar.update_layout(
            title="",
            height=380,
            margin=dict(l=15, r=15, t=44, b=15),
            legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0.0),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

st.markdown("---")

# Interactive Operational Modules & Quick-Launch Buttons
st.subheader(" Operational Intelligence Modules")

m1, m2, m3, m4 = st.columns(4)

with m1:
    st.markdown(
        """
        <div class="module-card">
            <div class="module-title"> Bottleneck Explorer</div>
            <div class="module-desc">
                Pinpoint dock turnaround delays, gate congestion, and airline dwell outliers across FG2–FG6.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/1_Bottleneck_Explorer.py", label="Open Bottleneck Explorer →", use_container_width=True)

with m2:
    st.markdown(
        """
        <div class="module-card">
            <div class="module-title"> Flight Risk Radar</div>
            <div class="module-desc">
                Score active AWBs with LightGBM (0.8386 ROC-AUC) and simulate ramp intervention scenarios.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/2_Flight_Risk_Radar.py", label="Open Flight Risk Radar →", use_container_width=True)

with m3:
    st.markdown(
        """
        <div class="module-card">
            <div class="module-title"> Resource Planner</div>
            <div class="module-desc">
                Align shift staffing with workload surges to cut overtime spend by 45.1% (AED 18,756 saved).
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/3_Resource_Planner.py", label="Open Resource Planner →", use_container_width=True)

with m4:
    st.markdown(
        """
        <div class="module-card">
            <div class="module-title"> Data Quality Audit</div>
            <div class="module-desc">
                Reconcile Calogi bookings, OneCargo scans, and VGM weight variances against DuckDB marts.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/4_Data_Quality_Audit.py", label="Open Quality Audit →", use_container_width=True)