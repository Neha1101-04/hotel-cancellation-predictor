"""Plotly figures. Palette: validated categorical slots 1 (blue = lower) and
2 (orange = high); neutrals for everything else."""
from __future__ import annotations
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from .config import HIGH_RISK, LOWER_RISK, RISK_COLORS

INK, MUTED, GRID = "#191919", "#666666", "#e6e8ec"
ORDER = {"risk_category": [LOWER_RISK, HIGH_RISK]}


def _style(fig, height=340, legend=True):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter, Segoe UI, sans-serif", color=INK, size=13),
        title=dict(font=dict(size=15), x=0), showlegend=legend,
        legend=dict(orientation="h", y=-0.25, x=0, title_text=""), hoverlabel=dict(font_size=13))
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=MUTED))
    return fig


def risk_distribution(df):
    c = df["risk_category"].value_counts().reindex([LOWER_RISK, HIGH_RISK]).fillna(0).reset_index()
    c.columns = ["risk_category", "bookings"]
    fig = px.bar(c, x="risk_category", y="bookings", color="risk_category", text="bookings",
                 color_discrete_map=RISK_COLORS, title="High-risk vs lower-risk bookings")
    fig.update_traces(textposition="outside", marker_cornerradius=4)
    fig.update_xaxes(title=""); fig.update_yaxes(title="Bookings")
    return _style(fig, legend=False)


def probability_distribution(df, threshold):
    fig = px.histogram(df, x="cancellation_probability", color="risk_category", nbins=30,
                       color_discrete_map=RISK_COLORS, category_orders=ORDER,
                       title="Distribution of predicted cancellation probability")
    fig.add_vline(x=threshold, line_dash="dash", line_color=MUTED,
                  annotation_text=f"Threshold {threshold:.2f}", annotation_position="top right")
    fig.update_layout(barmode="stack", bargap=0.04)
    fig.update_xaxes(title="Cancellation probability", range=[0, 1]); fig.update_yaxes(title="Bookings")
    return _style(fig)


def risk_by_deposit(df):
    g = df.groupby(["deposit_policy", "risk_category"]).size().reset_index(name="bookings")
    fig = px.bar(g, x="deposit_policy", y="bookings", color="risk_category", barmode="stack",
                 color_discrete_map=RISK_COLORS, category_orders=ORDER,
                 title="Risk category by deposit policy")
    fig.update_traces(marker_cornerradius=3)
    fig.update_xaxes(title="Deposit policy"); fig.update_yaxes(title="Bookings")
    return _style(fig)


def response_vs_risk(df):
    fig = px.box(df, x="risk_category", y="mean_response_time", color="risk_category",
                 color_discrete_map=RISK_COLORS, category_orders=ORDER, points=False,
                 title="Mean response time (hours) by risk category")
    fig.update_xaxes(title=""); fig.update_yaxes(title="Mean response time (hours)")
    return _style(fig, legend=False)


def top_probabilities(df, n=15):
    t = df.nlargest(n, "cancellation_probability").sort_values("cancellation_probability")
    fig = px.bar(t, x="cancellation_probability", y="booking_id", orientation="h",
                 color="risk_category", color_discrete_map=RISK_COLORS,
                 title=f"Top {len(t)} bookings by cancellation probability",
                 hover_data={"deposit_policy": True} if "deposit_policy" in t else None)
    fig.update_traces(marker_cornerradius=3)
    fig.update_xaxes(title="Cancellation probability", range=[0, 1]); fig.update_yaxes(title="", type="category")
    return _style(fig, height=max(340, 24 * len(t) + 90), legend=False)


def deposit_share_chart(summary):
    fig = px.bar(summary.sort_values("high_risk_share"), x="high_risk_share", y="deposit_policy",
                 orientation="h", text=summary.sort_values("high_risk_share")["high_risk_share"].map("{:.0%}".format),
                 title="Share of bookings flagged high risk, by deposit policy")
    fig.update_traces(marker_color="#8a929c", marker_cornerradius=3, textposition="outside")
    fig.update_xaxes(title="Share flagged high risk", tickformat=".0%", range=[0, 1]); fig.update_yaxes(title="")
    return _style(fig, height=300, legend=False)


def room_risk_chart(df, col, title):
    g = df.groupby([col, "risk_category"]).size().reset_index(name="bookings")
    fig = px.bar(g, x=col, y="bookings", color="risk_category", barmode="stack",
                 color_discrete_map=RISK_COLORS, category_orders=ORDER, title=title)
    fig.update_traces(marker_cornerradius=3)
    fig.update_xaxes(title=""); fig.update_yaxes(title="Bookings")
    return _style(fig, height=300)
