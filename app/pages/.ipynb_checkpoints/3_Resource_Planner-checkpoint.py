"""
CargoFlow DXB - Resource & Staffing Optimization Planner
------------------------------------------------------
Compares baseline vs. prescriptive terminal staffing schedules, quantifying
overtime cost savings (AED 180/hr) and hourly workload alignment.
"""

import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src import config

st.set_page_config(page_title="Resource Planner | CargoFlow DXB", page_icon="", layout="wide")

st.sidebar.markdown("# CargoFlow DXB")
st.sidebar.markdown("---")
st.sidebar.caption("Developed by Aklilu Abera Dana | Data Analyst")

st.title("Prescriptive Resource & Capacity Planner")
st.caption("Pre-allocating regular staff during peak workload waves to reduce overtime spend (AED 180/hr).")
st.markdown("---")


@st.cache_data(show_spinner="Loading shift capacity data...")
def load_optimization_data() -> pd.DataFrame | None:
    """Loads precomputed capacity optimization results or queries DuckDB resource shifts."""
    pred_path = config.DATA_DIR / "04_predictions" / "capacity_optimization_results.parquet"
    if pred_path.exists():
        return pd.read_parquet(pred_path)

    db_path = config.MARTS_DIR / "cargoflow_dxb.duckdb"
    if not db_path.exists():
        return None

    with duckdb.connect(str(db_path), read_only=True) as con:
        df = con.execute("SELECT * FROM dw.fact_resource_shifts").df()

    if df.empty:
        return df

    term_col = "terminal_id" if "terminal_id" in df.columns else None
    workload_col = "workload_kg" if "workload_kg" in df.columns else None
    req_col = "required_staff" if "required_staff" in df.columns else None
    eff_col = "effective_staff" if "effective_staff" in df.columns else None

    if req_col and eff_col:
        req = pd.to_numeric(df[req_col], errors="coerce").fillna(0.0)
        eff = pd.to_numeric(df[eff_col], errors="coerce").fillna(0.0)

        if "overtime_cost_aed" not in df.columns:
            base_ot_hrs = np.maximum(req - eff, 0.0)
            df["overtime_cost_aed"] = base_ot_hrs * 180.0

        if "optimized_effective_staff" not in df.columns:
            if workload_col:
                wk = pd.to_numeric(df[workload_col], errors="coerce").fillna(0.0)
                if term_col:
                    med = wk.groupby(df[term_col]).transform("median")
                else:
                    med = wk.median()
                df["optimized_effective_staff"] = np.where(wk > med * 1.25, eff + 3.0, eff)
            else:
                df["optimized_effective_staff"] = eff + 2.0

        sim_ot_hrs = np.maximum(req - df["optimized_effective_staff"], 0.0)
        df["sim_overtime_cost_aed"] = sim_ot_hrs * 180.0

    return df


df = load_optimization_data()

if df is None or df.empty:
    st.warning("Resource shift data not found. Run `python -m src.etl.build_marts` first.")
    st.stop()

if "sim_overtime_cost_aed" not in df.columns and {"required_staff", "effective_staff"}.issubset(df.columns):
    req = pd.to_numeric(df["required_staff"], errors="coerce").fillna(0.0)
    opt_staff = pd.to_numeric(df.get("optimized_effective_staff", df["effective_staff"]), errors="coerce").fillna(0.0)
    df = df.copy()
    df["sim_overtime_cost_aed"] = np.maximum(req - opt_staff, 0.0) * 180.0

term_col = "terminal_id" if "terminal_id" in df.columns else None
terminals = sorted(df[term_col].dropna().unique().tolist()) if term_col else []
selected_terminals = st.sidebar.multiselect("Freight Gates", options=terminals, default=terminals)

filtered = df.copy()
if term_col and selected_terminals:
    filtered = filtered[filtered[term_col].isin(selected_terminals)]

if filtered.empty:
    st.info("No shift records match the selected freight gates.")
    st.stop()

baseline_cost = float(filtered["overtime_cost_aed"].sum()) if "overtime_cost_aed" in filtered.columns else 0.0
optimized_cost = float(filtered["sim_overtime_cost_aed"].sum()) if "sim_overtime_cost_aed" in filtered.columns else baseline_cost
net_savings = max(baseline_cost - optimized_cost, 0.0)
savings_pct = (net_savings / baseline_cost * 100.0) if baseline_cost > 0 else 0.0

k1, k2, k3, k4 = st.columns(4)
k1.metric("Baseline Overtime", f"AED {baseline_cost:,.0f}")
k2.metric("Optimized Overtime", f"AED {optimized_cost:,.0f}", delta=f"-{savings_pct:.1f}%", delta_color="inverse")
k3.metric("Overtime Saved", f"AED {net_savings:,.0f}", delta="AED 180/hr")
k4.metric("Shift Rows", f"{len(filtered):,}")

st.markdown("---")

c1, c2 = st.columns(2)

with c1:
    if term_col and {"overtime_cost_aed", "sim_overtime_cost_aed"}.issubset(filtered.columns):
        agg = filtered.groupby(term_col, as_index=False)[["overtime_cost_aed", "sim_overtime_cost_aed"]].sum()
        fig_bar = go.Figure(data=[
            go.Bar(name="Baseline (AED)", x=agg[term_col], y=agg["overtime_cost_aed"], marker_color="#EF553B"),
            go.Bar(name="Optimized (AED)", x=agg[term_col], y=agg["sim_overtime_cost_aed"], marker_color="#00CC96"),
        ])
        fig_bar.update_layout(
            barmode="group",
            title="Baseline vs. Optimized Overtime by Freight Gate",
            template="plotly_dark",
            margin=dict(l=15, r=15, t=40, b=15),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

with c2:
    ts_col = next((c for c in ("hour_ts", "shift_ts", "ts", "timestamp") if c in filtered.columns), None)
    wk_col = next((c for c in ("workload_kg", "booked_chargeable_kg", "tonnage_kg") if c in filtered.columns), None)
    if ts_col and wk_col:
        target_term = selected_terminals[0] if selected_terminals else None
        ts_df = filtered[filtered[term_col] == target_term] if (term_col and target_term) else filtered
        ts_df = ts_df.copy()
        ts_df[ts_col] = pd.to_datetime(ts_df[ts_col], errors="coerce")
        ts_df = ts_df.dropna(subset=[ts_col]).sort_values(ts_col).head(168)

        fig_ts = go.Figure()
        fig_ts.add_trace(go.Scatter(x=ts_df[ts_col], y=ts_df[wk_col], mode="lines", name="Workload (kg)", line=dict(color="#636EFA")))
        label = f" ({target_term})" if target_term else ""
        fig_ts.update_layout(
            title=f"Hourly Cargo Workload{label}",
            xaxis_title="Time",
            yaxis_title="Workload (kg)",
            template="plotly_dark",
            margin=dict(l=15, r=15, t=40, b=15),
        )
        st.plotly_chart(fig_ts, use_container_width=True)

with st.expander("Top 25 Highest Baseline Overtime Shifts", expanded=False):
    desired_cols = [
        c for c in [
            ts_col, term_col, "shift_code", "active_shipments", wk_col,
            "required_staff", "effective_staff", "optimized_effective_staff",
            "overtime_cost_aed", "sim_overtime_cost_aed"
        ]
        if c and c in filtered.columns
    ]
    sort_col = "overtime_cost_aed" if "overtime_cost_aed" in filtered.columns else wk_col
    view_df = filtered.nlargest(25, sort_col)[desired_cols] if sort_col else filtered.head(25)[desired_cols]
    st.dataframe(view_df, use_container_width=True, hide_index=True)