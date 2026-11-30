"""
CargoFlow DXB - Predictive Flight Cut-Off Risk Radar
----------------------------------------------------
Scores shipments with the LightGBM cut-off risk model, highlights high-risk AWBs,
and provides a single-shipment risk simulator.
"""

import duckdb
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from app.components.charts import plot_risk_probability_distribution
from src import config

st.set_page_config(page_title="Flight Risk Radar | CargoFlow DXB", page_icon=" ", layout="wide")

st.sidebar.markdown("# CargoFlow DXB")
st.sidebar.markdown("---")
st.sidebar.caption("Developed by Aklilu Abera Dana | Data Analyst")

st.title("Predictive Flight Cut-Off Risk Radar")
st.caption("LightGBM cut-off risk scoring (0.8386 ROC-AUC) for early ramp intervention.")
st.markdown("---")


@st.cache_resource
def load_risk_model():
    """Loads the trained LightGBM cut-off risk model from models/."""
    models_dir = config.DATA_DIR.parent / "models"
    for filename in ("cutoff_risk_model.joblib", "cutoff_risk_classifier.joblib"):
        model_path = models_dir / filename
        if model_path.exists():
            return joblib.load(model_path)
    return None


@st.cache_data(show_spinner="Loading shipment risk scores...")
def load_scored_shipments() -> pd.DataFrame | None:
    """Loads prediction parquet or falls back to DuckDB fact_shipments."""
    pred_path = config.DATA_DIR / "04_predictions" / "cutoff_risk_predictions.parquet"
    if pred_path.exists():
        return pd.read_parquet(pred_path)

    db_path = config.MARTS_DIR / "cargoflow_dxb.duckdb"
    if not db_path.exists():
        return None

    with duckdb.connect(str(db_path), read_only=True) as con:
        return con.execute("SELECT * FROM dw.fact_shipments").df()


def get_expected_features(clf) -> list[str]:
    """Returns exact feature names and ordering expected by the LightGBM model."""
    names = getattr(clf, "feature_name_", None)
    if not names and hasattr(clf, "booster_"):
        names = clf.booster_.feature_name()
    return list(names) if names else []


def prepare_model_matrix(source_df: pd.DataFrame, expected_cols: list[str]) -> pd.DataFrame:
    """Builds a DataFrame matching the exact 13 training features in order."""
    x_df = pd.DataFrame(index=source_df.index)
    for col in expected_cols:
        if col in source_df.columns:
            series = source_df[col]
            if series.dtype == "object" or str(series.dtype) == "category":
                x_df[col] = series.fillna("UNKNOWN").astype("category")
            else:
                x_df[col] = pd.to_numeric(series, errors="coerce").fillna(0.0)
        else:
            x_df[col] = 0.0
    return x_df


model = load_risk_model()
df = load_scored_shipments()

if df is None or df.empty:
    st.warning("Shipment data not found. Run `python -m src.etl.build_marts` and `python -m src.models.cutoff_risk` first.")
    st.stop()

expected_features = get_expected_features(model) if model is not None else []

if "predicted_cutoff_prob" not in df.columns:
    if model is not None and expected_features:
        x_data = prepare_model_matrix(df, expected_features)
        df = df.copy()
        df["predicted_cutoff_prob"] = model.predict_proba(x_data)[:, 1]
    else:
        st.error("Missing `predicted_cutoff_prob` and `models/cutoff_risk_model.joblib`. Run `python -m src.models.cutoff_risk`.")
        st.stop()

risk_threshold = st.sidebar.slider("Alert Threshold", min_value=0.10, max_value=0.95, value=0.65, step=0.05)

terminals = sorted(df["terminal_id"].dropna().unique().tolist()) if "terminal_id" in df.columns else []
selected_terminals = st.sidebar.multiselect("Freight Gates", options=terminals, default=terminals)

filtered = df.copy()
if "terminal_id" in filtered.columns:
    filtered = filtered[filtered["terminal_id"].isin(selected_terminals)]

if filtered.empty:
    st.info("No shipments match the selected freight gates.")
    st.stop()

filtered["high_risk_alert"] = filtered["predicted_cutoff_prob"] >= risk_threshold
at_risk = filtered[filtered["high_risk_alert"]]

weight_col = "booked_chargeable_kg" if "booked_chargeable_kg" in filtered.columns else None
flagged_kg = at_risk[weight_col].sum() if weight_col else 0.0
sla_exposure = flagged_kg * 3.50

k1, k2, k3, k4 = st.columns(4)
k1.metric("Monitored AWBs", f"{len(filtered):,}")
k2.metric("High-Risk Alerts", f"{len(at_risk):,}", delta=f"{len(at_risk) / len(filtered) * 100:.1f}%", delta_color="inverse")
k3.metric("Mean Risk", f"{filtered['predicted_cutoff_prob'].mean() * 100:.1f}%")
k4.metric("SLA Exposure Flagged", f"AED {sla_exposure:,.0f}")

st.markdown("---")

c1, c2 = st.columns(2)

with c1:
    hist_sample = filtered.sample(n=min(5000, len(filtered)), random_state=42)
    st.plotly_chart(plot_risk_probability_distribution(hist_sample), use_container_width=True)

with c2:
    if "terminal_id" in filtered.columns:
        term_summary = (
            filtered.groupby("terminal_id", as_index=False)
            .agg(alerts=("high_risk_alert", "sum"), mean_risk=("predicted_cutoff_prob", "mean"))
        )
        fig_term = px.bar(
            term_summary,
            x="terminal_id",
            y="alerts",
            color="mean_risk",
            color_continuous_scale="Reds",
            title="High-Risk Alerts by Freight Gate",
            labels={"terminal_id": "Freight Gate", "alerts": "Alerts", "mean_risk": "Mean Risk"},
            template="plotly_dark",
        )
        fig_term.update_layout(margin=dict(l=15, r=15, t=40, b=15))
        st.plotly_chart(fig_term, use_container_width=True)

with st.expander(f"Top 25 High-Risk Shipments (Risk >= {risk_threshold:.0%})", expanded=False):
    cols = [
        c for c in [
            "awb_id", "airline_code", "terminal_id", "priority", "commodity",
            weight_col, "dock_turnaround_mins", "total_queue_mins", "predicted_cutoff_prob"
        ]
        if c and c in at_risk.columns
    ]
    st.dataframe(at_risk.nlargest(25, "predicted_cutoff_prob")[cols], use_container_width=True, hide_index=True)

st.markdown("---")
st.subheader("Single-Shipment Risk Simulator")

s1, s2, s3, s4 = st.columns(4)
with s1:
    sim_term = st.selectbox("Freight Gate", options=terminals or ["FG2"])
    sim_prio = st.selectbox("Priority", options=sorted(df["priority"].dropna().unique().tolist()) if "priority" in df.columns else ["Standard"])
with s2:
    sim_kg = st.number_input("Chargeable Weight (kg)", min_value=50.0, max_value=25000.0, value=1200.0, step=100.0)
    sim_arr_var = st.slider("Arrival Variance (min)", min_value=-30, max_value=180, value=25)
with s3:
    sim_dock = st.slider("Dock Turnaround (min)", min_value=15, max_value=240, value=65)
    sim_queue = st.slider("Queue Dwell (min)", min_value=0, max_value=300, value=45)
with s4:
    row = filtered.iloc[[0]].copy()
    if "terminal_id" in row.columns:
        row["terminal_id"] = sim_term
    if "priority" in row.columns:
        row["priority"] = sim_prio
    if weight_col:
        row[weight_col] = sim_kg
    if "arrival_variance_mins" in row.columns:
        row["arrival_variance_mins"] = sim_arr_var
    if "dock_turnaround_mins" in row.columns:
        row["dock_turnaround_mins"] = sim_dock
    if "total_queue_mins" in row.columns:
        row["total_queue_mins"] = sim_queue

    if model is not None and expected_features:
        x_sim = prepare_model_matrix(row, expected_features)
        sim_prob = float(model.predict_proba(x_sim)[0, 1])
    else:
        sim_prob = min(0.99, max(0.02, (sim_arr_var + sim_dock + sim_queue) / 450.0))

    st.metric("Simulated Risk", f"{sim_prob:.1%}")
    if sim_prob >= risk_threshold:
        st.error("Expedite to fast-track build")
    else:
        st.success("Standard flow")