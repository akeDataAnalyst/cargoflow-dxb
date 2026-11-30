"""
Reusable Plotly Charting Components for CargoFlow DXB
-----------------------------------------------------
Provides schema-resilient Plotly figures for terminal dwell times, risk score
distributions, Prophet workload forecasts, and freight gate turnaround metrics.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def _pick_column(df: pd.DataFrame, candidates: tuple[str, ...], fallback_numeric: bool = False) -> str | None:
    """Returns the first matching column name from candidates, or an optional numeric fallback."""
    for col in candidates:
        if col in df.columns:
            return col
    if fallback_numeric:
        num_cols = df.select_dtypes(include=["number", "float", "int"]).columns.tolist()
        if num_cols:
            return num_cols[0]
    return None


def _empty_figure(title: str) -> go.Figure:
    """Returns a dark-themed empty figure with a clear message."""
    fig = go.Figure()
    fig.update_layout(
        title=title,
        template="plotly_dark",
        margin=dict(l=15, r=15, t=40, b=15),
        annotations=[
            dict(
                text="Insufficient data for visualization",
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=13, color="#A0A0A0"),
            )
        ],
    )
    return fig


def plot_terminal_dwell_boxplot(df: pd.DataFrame) -> go.Figure:
    """Generates a box plot comparing total hub dwell times across DXB Freight Gates."""
    if df is None or df.empty:
        return _empty_figure("Hub Dwell Time by Freight Gate")

    term_col = _pick_column(df, ("terminal_id", "freight_gate", "gate_id"))
    dwell_col = _pick_column(df, ("total_hub_dwell_mins", "hub_dwell_mins", "dock_turnaround_mins"), fallback_numeric=True)

    if not term_col or not dwell_col:
        return _empty_figure("Hub Dwell Time by Freight Gate")

    fig = px.box(
        df,
        x=term_col,
        y=dwell_col,
        color=term_col,
        title="Hub Dwell Time Distribution by Freight Gate (FG2 - FG6)",
        labels={term_col: "Freight Gate", dwell_col: "Hub Dwell (min)"},
        template="plotly_dark",
    )
    fig.update_layout(showlegend=False, margin=dict(l=15, r=15, t=40, b=15))
    return fig


def plot_risk_probability_distribution(preds_df: pd.DataFrame) -> go.Figure:
    """Generates a histogram of predicted cut-off risk probabilities."""
    if preds_df is None or preds_df.empty:
        return _empty_figure("Flight Cut-Off Risk Probability Distribution")

    prob_col = _pick_column(preds_df, ("predicted_cutoff_prob", "cutoff_risk_prob", "risk_prob"), fallback_numeric=True)
    if not prob_col:
        return _empty_figure("Flight Cut-Off Risk Probability Distribution")

    color_col = _pick_column(preds_df, ("missed_cutoff_flag", "high_risk_alert", "terminal_id"))

    fig = px.histogram(
        preds_df,
        x=prob_col,
        color=color_col,
        nbins=40,
        title="Flight Cut-Off Risk Probability Distribution (LightGBM)",
        labels={prob_col: "Predicted Risk Probability", "count": "Shipments"},
        barmode="overlay",
        template="plotly_dark",
    )
    fig.update_layout(margin=dict(l=15, r=15, t=40, b=15))
    return fig


def plot_workload_forecast(forecast_df: pd.DataFrame) -> go.Figure:
    """Generates a time-series line chart for Prophet hourly cargo tonnage forecasts."""
    if forecast_df is None or forecast_df.empty:
        return _empty_figure("Prophet Hourly Cargo Tonnage Forecast")

    time_col = _pick_column(forecast_df, ("ds", "hour_ts", "timestamp", "ts"))
    pred_col = _pick_column(forecast_df, ("yhat", "forecast_kg", "workload_kg"), fallback_numeric=True)

    if not time_col or not pred_col:
        return _empty_figure("Prophet Hourly Cargo Tonnage Forecast")

    plot_df = forecast_df.copy()
    plot_df[time_col] = pd.to_datetime(plot_df[time_col], errors="coerce")
    plot_df = plot_df.dropna(subset=[time_col]).sort_values(time_col)

    if plot_df.empty:
        return _empty_figure("Prophet Hourly Cargo Tonnage Forecast")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=plot_df[time_col],
            y=plot_df[pred_col],
            mode="lines",
            name="Forecasted Tonnage (kg)",
            line=dict(color="#00CC96", width=2),
        )
    )

    if {"yhat_upper", "yhat_lower"}.issubset(plot_df.columns):
        x_vals = plot_df[time_col].tolist() + plot_df[time_col].tolist()[::-1]
        y_vals = plot_df["yhat_upper"].tolist() + plot_df["yhat_lower"].tolist()[::-1]
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                fill="toself",
                fillcolor="rgba(0, 204, 150, 0.2)",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                name="Confidence Interval",
            )
        )

    fig.update_layout(
        title="Prophet Hourly Cargo Tonnage Forecast (DXB Freight Gates)",
        xaxis_title="Timestamp",
        yaxis_title="Tonnage (kg)",
        template="plotly_dark",
        margin=dict(l=15, r=15, t=40, b=15),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_terminal_congestion_bar(df: pd.DataFrame) -> go.Figure:
    """Generates a grouped bar chart comparing dock turnaround and dwell/queue metrics by terminal."""
    if df is None or df.empty:
        return _empty_figure("Terminal Turnaround & Dwell by Freight Gate")

    term_col = _pick_column(df, ("terminal_id", "freight_gate", "gate_id"))
    if not term_col:
        return _empty_figure("Terminal Turnaround & Dwell by Freight Gate")

    dock_col = _pick_column(df, ("dock_turnaround_mins", "turnaround_mins"))
    dwell_col = _pick_column(df, ("total_queue_mins", "total_hub_dwell_mins", "hub_dwell_mins"))

    if dock_col and dwell_col and dock_col != dwell_col:
        agg_df = df.groupby(term_col, as_index=False)[[dock_col, dwell_col]].mean()
        fig = go.Figure(
            data=[
                go.Bar(name="Dock Turnaround (min)", x=agg_df[term_col], y=agg_df[dock_col], marker_color="#636EFA"),
                go.Bar(name="Queue / Hub Dwell (min)", x=agg_df[term_col], y=agg_df[dwell_col], marker_color="#EF553B"),
            ]
        )
    elif dwell_col or dock_col:
        metric_col = dwell_col or dock_col
        agg_df = df.groupby(term_col, as_index=False)[metric_col].mean()
        fig = go.Figure(
            data=[
                go.Bar(name="Mean Dwell (min)", x=agg_df[term_col], y=agg_df[metric_col], marker_color="#636EFA"),
            ]
        )
    else:
        agg_df = df.groupby(term_col, as_index=False).size()
        fig = go.Figure(
            data=[
                go.Bar(name="Shipment Volume", x=agg_df[term_col], y=agg_df["size"], marker_color="#636EFA"),
            ]
        )

    fig.update_layout(
        barmode="group",
        title="Average Terminal Turnaround & Dwell by Freight Gate",
        xaxis_title="Freight Gate",
        yaxis_title="Minutes / Count",
        template="plotly_dark",
        margin=dict(l=15, r=15, t=40, b=15),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig