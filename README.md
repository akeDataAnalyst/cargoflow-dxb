# **CargoFlow DXB: Aviation Cargo Analytics, Cut-Off Risk & Capacity Optimization**
---

## **Description**
CargoFlow DXB is an end-to-end air cargo operations intelligence platform built for Dubai International Airport (DXB) across Freight Gates FG2–FG6. It combines a DuckDB star schema warehouse, cross-system data quality reconciliation, LightGBM cut-off risk scoring (`0.8386` ROC-AUC), Prophet hourly workload forecasting, prescriptive shift staffing optimization, and a multi-page Streamlit command center.

---
## **Problem**
High-volume air cargo hubs face tight departure cut-off windows, uneven gate dwell times, dock turnaround bottlenecks, and unaligned shift staffing during demand spikes. At the same time, fragmented booking, milestone scan, and weight records can hide unbilled VGM weight variances, SLA exposure, and excessive overtime spend—while rigid dashboards break when warehouse columns evolve or large row counts slow down browser rendering.

---
## **Solution**
CargoFlow DXB delivers a resilient, end-to-end operational analytics workflow:
* **Data Engineering & Reconciliation:** Loads Parquet stages into a DuckDB star schema and audits Calogi bookings, OneCargo milestone events, duplicate scans, timestamp skew, and VGM weight discrepancies (`>5%` variance).
* **Predictive Risk & Demand Modeling:** Scores shipment flight cut-off risk with LightGBM (`0.8386` ROC-AUC), aligns inference features to training schemas, and forecasts hourly cargo tonnage with Prophet.
* **Prescriptive Capacity Planning:** Compares baseline versus optimized shift staffing across Freight Gates at `AED 180/hr` overtime rates, achieving a `45.1%` overtime reduction (`AED 18,756` saved).
* **Interactive Command Center:** Surfaces executive KPIs, dwell and turnaround diagnostics, single-shipment risk simulation, and fast sampled/WebGL Plotly charts with defensive column fallbacks.

---
## **Tech Stack**
* **Languages & Data Processing:** Python, Pandas, NumPy, PyArrow / Parquet
* **Analytics Warehouse & SQL:** DuckDB 
* **Machine Learning & Forecasting:** LightGBM, Prophet, Joblib
* **Interactive App & Visualization:** Streamlit, Plotly
* **Version Control:** VS Code, Git / GitHub

---
## **Recommendation**
* **Deploy Tiered Cut-Off Interventions:** Use LightGBM risk scores in `2_Flight_Risk_Radar.py` to route high-risk AWBs above the alert threshold to fast-track build lanes before cutoff deadlines.
* **Rebalance Shift Staffing Around Peak Waves:** Apply the prescriptive staffing schedule from `3_Resource_Planner.py` ahead of high-tonnage windows to capture the `45.1%` (`AED 18,756`) overtime reduction.
* **Enforce Automated VGM & Timestamp Gateways:** Use `4_Data_Quality_Audit.py` checks to catch `>5%` VGM weight variances for billing recovery and resolve clock-skew or missing milestone scans upstream.
* **Maintain Schema & Test Guardrails:** Keep defensive column lookups and feature-alignment helpers intact, and add `pytest` unit tests for data quality invariants and model inference before production promotion.

---
## **Develped by Aklilu Abera | Data Analyst**
