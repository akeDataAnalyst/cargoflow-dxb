"""
CargoFlow DXB - Freight Gate Bottleneck Explorer
------------------------------------------------
Interactive analysis of DXB Freight Gate dwell times, dock turnaround efficiency,
and airline delay bottlenecks across FG2 – FG6.
"""

import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st
from src import config

st.set_page_config(page_title="Bottleneck Explorer | CargoFlow DXB", page_icon=" ", layout="wide")

st.sidebar.markdown("# CargoFlow DXB")
st.sidebar.markdown("---")
st.sidebar.caption("Developed by Aklilu Abera Dana | Data Analyst")

st.title(" Freight Gate Bottleneck & Dwell Explorer")
st.caption("Dwell times, dock turnaround, and airline delays across DXB Freight Gates (FG2 – FG6).")
st.markdown("---")


@st.cache_data(show_spinner="Loading shipment data...")
def load_shipment_data() -> pd.DataFrame | None:
    """Loads relevant shipment columns from the DuckDB star schema."""
    db_path = config.MARTS_DIR / "cargoflow_dxb.duckdb"
    if not db_path.exists():
        return None

    desired = [
        "awb_id",
        "airline_code",
        "terminal_id",
        "priority",
        "commodity",
        "total_hub_dwell_mins",
        "dock_turnaround_mins",
        "total_queue_mins",
        "missed_cutoff_flag",
    ]
    with duckdb.connect(str(db_path), read_only=True) as con:
        cols = {row[1] for row in con.execute("PRAGMA table_info('dw.fact_shipments')").fetchall()}
        selected = [c for c in desired if c in cols] or ["*"]
        return con.execute(f"SELECT {', '.join(selected)} FROM dw.fact_shipments").df()


df = load_shipment_data()
if df is None or df.empty:
    st.warning("Warehouse data not found. Run `python -m src.etl.build_marts` first.")
    st.stop()

terminals = sorted(df["terminal_id"].dropna().unique().tolist()) if "terminal_id" in df.columns else []
selected_terminals = st.sidebar.multiselect("Freight Gates", options=terminals, default=terminals)

priority_col = "priority" if "priority" in df.columns else None
selected_priorities = []
if priority_col:
    priorities = sorted(df[priority_col].dropna().unique().tolist())
    selected_priorities = st.sidebar.multiselect("Priority Level", options=priorities, default=priorities)

filtered = df.copy()
if "terminal_id" in filtered.columns:
    filtered = filtered[filtered["terminal_id"].isin(selected_terminals)]
if priority_col and selected_priorities:
    filtered = filtered[filtered[priority_col].isin(selected_priorities)]

if filtered.empty:
    st.info("No shipments match the selected filters.")
    st.stop()

num_cols = filtered.select_dtypes(include=["float", "int"]).columns.tolist()
dwell_col = "total_hub_dwell_mins" if "total_hub_dwell_mins" in filtered.columns else num_cols[0]
dock_col = "dock_turnaround_mins" if "dock_turnaround_mins" in filtered.columns else dwell_col
queue_col = "total_queue_mins" if "total_queue_mins" in filtered.columns else dwell_col
airline_col = "airline_code" if "airline_code" in filtered.columns else None
missed_col = "missed_cutoff_flag" if "missed_cutoff_flag" in filtered.columns else None

missed_count = int(filtered[missed_col].sum()) if missed_col else 0
missed_pct = (missed_count / len(filtered)) * 100

k1, k2, k3, k4 = st.columns(4)
k1.metric("Shipments", f"{len(filtered):,}")
k2.metric("Avg Hub Dwell", f"{filtered[dwell_col].mean():.1f} min")
k3.metric("Avg Dock Turnaround", f"{filtered[dock_col].mean():.1f} min")
k4.metric("Missed Cut-Offs", f"{missed_count:,} ({missed_pct:.1f}%)", delta_color="inverse")

st.markdown("---")

c1, c2 = st.columns(2)

with c1:
    sample_df = filtered.sample(n=min(3000, len(filtered)), random_state=42)
    fig_scatter = px.scatter(
        sample_df,
        x=dwell_col,
        y=dock_col,
        color="terminal_id" if "terminal_id" in sample_df.columns else None,
        symbol=priority_col,
        opacity=0.65,
        render_mode="webgl",
        title=f"Hub Dwell vs. Dock Turnaround (n={len(sample_df):,})",
        template="plotly_dark",
        labels={dwell_col: "Hub Dwell (min)", dock_col: "Dock Turnaround (min)"},
    )
    fig_scatter.update_layout(margin=dict(l=15, r=15, t=40, b=15))
    st.plotly_chart(fig_scatter, use_container_width=True)

with c2:
    if airline_col:
        top_airlines = (
            filtered.groupby(airline_col, as_index=False)[queue_col]
            .mean()
            .nlargest(10, queue_col)
        )
        fig_bar = px.bar(
            top_airlines,
            x=airline_col,
            y=queue_col,
            color=queue_col,
            title="Top 10 Airlines by Mean Delay (min)",
            template="plotly_dark",
            labels={airline_col: "Airline", queue_col: "Mean Delay (min)"},
        )
        fig_bar.update_layout(margin=dict(l=15, r=15, t=40, b=15), coloraxis_showscale=False)
        st.plotly_chart(fig_bar, use_container_width=True)

with st.expander("Top 20 Highest-Dwell Shipments", expanded=False):
    table_cols = [
        c for c in ["awb_id", airline_col, "terminal_id", priority_col, "commodity", dwell_col, dock_col, missed_col]
        if c and c in filtered.columns
    ]
    st.dataframe(filtered.nlargest(20, dwell_col)[table_cols], use_container_width=True, hide_index=True)