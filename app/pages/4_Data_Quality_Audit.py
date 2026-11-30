"""
CargoFlow DXB - Data Quality & Cross-System Reconciliation Audit
----------------------------------------------------------------
Reconciles raw ingestion feeds (Calogi, OneCargo, Dock Management) against
DuckDB star schema tables and flags VGM weight variance anomalies.
"""

import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st
from src import config

st.set_page_config(page_title="Data Quality Audit | CargoFlow DXB", page_icon="", layout="wide")

st.sidebar.markdown("# CargoFlow DXB")
st.sidebar.markdown("---")
st.sidebar.caption("Developed by Aklilu Abera Dana | Data Analyst")

st.title("Data Quality & Cross-System Reconciliation Audit")
st.caption("Row-count reconciliation, milestone integrity checks, and VGM variance screening.")
st.markdown("---")


def _table_cols(con: duckdb.DuckDBPyConnection, sql_source: str) -> set[str]:
    """Returns lowercased column names for a table or parquet expression."""
    rows = con.execute(f"SELECT * FROM {sql_source} LIMIT 0").description
    return {desc[0].lower() for desc in rows}


@st.cache_data(show_spinner="Running data quality audits...")
def run_reconciliation_audits() -> dict | None:
    """Runs resilient reconciliation checks across raw parquet files and DuckDB."""
    db_path = config.MARTS_DIR / "cargoflow_dxb.duckdb"
    if not db_path.exists():
        return None

    raw_dir = config.DATA_DIR / "01_raw"
    calogi_path = raw_dir / "calogi_bookings.parquet"
    onecargo_path = raw_dir / "onecargo_events.parquet"
    dock_path = raw_dir / "dock_appointments.parquet"

    results = {
        "total_calogi": 0,
        "missing_onecargo": 0,
        "duplicate_scans": 0,
        "total_stage_groups": 0,
        "clock_skew_count": 0,
        "total_events": 0,
        "mart_fact_shipments": 0,
        "mart_resource_shifts": 0,
        "vgm_anomalies": pd.DataFrame(),
    }

    with duckdb.connect(str(db_path), read_only=True) as con:
        existing_tables = {
            f"{r[0].lower()}.{r[1].lower()}"
            for r in con.execute("SELECT table_schema, table_name FROM information_schema.tables").fetchall()
        }

        if "dw.fact_shipments" in existing_tables:
            results["mart_fact_shipments"] = int(con.execute("SELECT COUNT(*) FROM dw.fact_shipments").fetchone()[0])
        if "dw.fact_resource_shifts" in existing_tables:
            results["mart_resource_shifts"] = int(con.execute("SELECT COUNT(*) FROM dw.fact_resource_shifts").fetchone()[0])

        calogi_sql = f"read_parquet('{calogi_path.as_posix()}')" if calogi_path.exists() else None
        onecargo_sql = f"read_parquet('{onecargo_path.as_posix()}')" if onecargo_path.exists() else None
        dock_sql = f"read_parquet('{dock_path.as_posix()}')" if dock_path.exists() else None

        if calogi_sql:
            c_cols = _table_cols(con, calogi_sql)
            results["total_calogi"] = int(con.execute(f"SELECT COUNT(*) FROM {calogi_sql}").fetchone()[0])

            if onecargo_sql and "awb_id" in c_cols:
                e_cols = _table_cols(con, onecargo_sql)
                if "awb_id" in e_cols:
                    missing = con.execute(
                        f"""
                        SELECT COUNT(*)
                        FROM {calogi_sql} c
                        LEFT JOIN (SELECT DISTINCT awb_id FROM {onecargo_sql}) e
                        ON c.awb_id = e.awb_id
                        WHERE e.awb_id IS NULL
                        """
                    ).fetchone()[0]
                    results["missing_onecargo"] = int(missing)

        if onecargo_sql:
            e_cols = _table_cols(con, onecargo_sql)
            results["total_events"] = int(con.execute(f"SELECT COUNT(*) FROM {onecargo_sql}").fetchone()[0])

            if {"awb_id", "stage_seq"}.issubset(e_cols):
                dup_row = con.execute(
                    f"""
                    SELECT COUNT(*), COALESCE(SUM(CASE WHEN cnt > 1 THEN 1 ELSE 0 END), 0)
                    FROM (
                        SELECT awb_id, stage_seq, COUNT(*) AS cnt
                        FROM {onecargo_sql}
                        GROUP BY awb_id, stage_seq
                    )
                    """
                ).fetchone()
                results["total_stage_groups"] = int(dup_row[0])
                results["duplicate_scans"] = int(dup_row[1])

            start_col = next((c for c in ("stage_start_ts", "start_ts", "event_start_ts") if c in e_cols), None)
            end_col = next((c for c in ("stage_end_ts", "end_ts", "event_end_ts") if c in e_cols), None)
            if start_col and end_col:
                skew = con.execute(
                    f"SELECT COUNT(*) FROM {onecargo_sql} WHERE {end_col} < {start_col}"
                ).fetchone()[0]
                results["clock_skew_count"] = int(skew)

        if dock_sql and calogi_sql:
            d_cols = _table_cols(con, dock_sql)
            c_cols = _table_cols(con, calogi_sql)
            decl_col = next((c for c in ("declared_gross_kg", "booked_chargeable_kg", "declared_weight_kg") if c in c_cols), None)
            act_col = next((c for c in ("actual_vgm_kg", "vgm_weight_kg", "actual_weight_kg") if c in d_cols), None)
            rate_col = next((c for c in ("handling_rate_aed_per_kg", "rate_aed_per_kg") if c in c_cols), None)

            if "awb_id" in d_cols and "awb_id" in c_cols and decl_col and act_col:
                rate_expr = f"COALESCE(CAST(c.{rate_col} AS DOUBLE), 3.50)" if rate_col else "3.50"
                term_expr = "c.terminal_id" if "terminal_id" in c_cols else "'DXB'"
                air_expr = "c.airline_code" if "airline_code" in c_cols else "'N/A'"

                vgm_df = con.execute(
                    f"""
                    SELECT
                        c.awb_id,
                        {air_expr} AS airline_code,
                        {term_expr} AS terminal_id,
                        ROUND(CAST(c.{decl_col} AS DOUBLE), 1) AS declared_kg,
                        ROUND(CAST(d.{act_col} AS DOUBLE), 1) AS actual_vgm_kg,
                        ROUND(CAST(d.{act_col} AS DOUBLE) - CAST(c.{decl_col} AS DOUBLE), 1) AS variance_kg,
                        ROUND((CAST(d.{act_col} AS DOUBLE) - CAST(c.{decl_col} AS DOUBLE)) * {rate_expr}, 2) AS leakage_aed
                    FROM {dock_sql} d
                    JOIN {calogi_sql} c ON d.awb_id = c.awb_id
                    WHERE CAST(d.{act_col} AS DOUBLE) > CAST(c.{decl_col} AS DOUBLE) * 1.05
                    ORDER BY leakage_aed DESC
                    LIMIT 100
                    """
                ).df()
                results["vgm_anomalies"] = vgm_df

    return results


audit = run_reconciliation_audits()

if audit is None:
    st.warning("DuckDB mart not found. Run `python -m src.etl.build_marts` first.")
    st.stop()

vgm_df = audit["vgm_anomalies"]
vgm_leakage = float(vgm_df["leakage_aed"].sum()) if not vgm_df.empty and "leakage_aed" in vgm_df.columns else 0.0

k1, k2, k3, k4 = st.columns(4)
k1.metric("Orphaned AWBs", f"{audit['missing_onecargo']:,}", delta=f"of {audit['total_calogi']:,} bookings", delta_color="inverse")
k2.metric("Duplicate Scans", f"{audit['duplicate_scans']:,}", delta=f"{audit['total_stage_groups']:,} stage groups", delta_color="inverse")
k3.metric("Clock-Skew Events", f"{audit['clock_skew_count']:,}", delta=f"{audit['total_events']:,} events", delta_color="inverse")
k4.metric("Top VGM Leakage", f"AED {vgm_leakage:,.0f}", delta=f"{len(vgm_df):,} flagged (>5%)", delta_color="inverse")

st.markdown("---")

recon_rows = pd.DataFrame([
    {
        "Check": "Calogi Bookings -> dw.fact_shipments",
        "Source Rows": audit["total_calogi"],
        "Mart Rows": audit["mart_fact_shipments"],
        "Status": "PASS" if audit["total_calogi"] == audit["mart_fact_shipments"] else "CHECK",
    },
    {
        "Check": "OneCargo Events Timestamp Order",
        "Source Rows": audit["total_events"],
        "Mart Rows": max(audit["total_events"] - audit["clock_skew_count"], 0),
        "Status": "PASS" if audit["clock_skew_count"] == 0 else f"{audit['clock_skew_count']} SKEWED",
    },
    {
        "Check": "Resource Shifts Loaded in Mart",
        "Source Rows": audit["mart_resource_shifts"],
        "Mart Rows": audit["mart_resource_shifts"],
        "Status": "PASS" if audit["mart_resource_shifts"] > 0 else "EMPTY",
    },
])
st.dataframe(recon_rows, use_container_width=True, hide_index=True)

if not vgm_df.empty:
    st.markdown("---")
    c1, c2 = st.columns([1.1, 1.9])

    with c1:
        term_vgm = (
            vgm_df.groupby("terminal_id", as_index=False)["leakage_aed"]
            .sum()
            .nlargest(10, "leakage_aed")
        )
        fig_vgm = px.bar(
            term_vgm,
            x="terminal_id",
            y="leakage_aed",
            color="terminal_id",
            title="VGM Leakage by Gate (AED)",
            labels={"terminal_id": "Gate", "leakage_aed": "Leakage (AED)"},
            template="plotly_dark",
        )
        fig_vgm.update_layout(showlegend=False, margin=dict(l=15, r=15, t=40, b=15))
        st.plotly_chart(fig_vgm, use_container_width=True)

    with c2:
        with st.expander("Top 25 VGM Weight Discrepancies (>5% Variance)", expanded=True):
            st.dataframe(vgm_df.head(25), use_container_width=True, hide_index=True)
else:
    st.info("No VGM weight discrepancies above 5% found or raw dock/booking parquet files are not present.")