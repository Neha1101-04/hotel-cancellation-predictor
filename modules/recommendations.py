"""Transparent rule-based recommendations. They are driven by the model's risk
category plus simple, visible flags. They are NOT model output and make no claim
about preventing cancellations."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .config import (HIGH_RISK, LOWER_RISK, SLOW_RESPONSE_HOURS, REPEATED_MODS,
                     UNUSUAL_PRICE_QUANTILE)

RULES = [
    ("High Risk", "Proactive customer confirmation; monitor booking status until arrival."),
    ("Flag: slow replies", f"Mean response time above {SLOW_RESPONSE_HOURS}h -> prioritise pending communication."),
    ("Flag: repeated changes", f"{REPEATED_MODS}+ modification records -> review recent modifications with the guest."),
    ("Flag: unusual price changes", f"Cumulative price-change score in the top {int((1-UNUSUAL_PRICE_QUANTILE)*100)}% of this batch -> review pricing clarity."),
    ("Lower Risk", "Standard communication, normal booking reminders, routine monitoring."),
]


def add_recommendations(pred: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    ctx_cols = ["booking_id", "room_type", "booking_channel", "deposit_policy", "lead_time_days",
                "mod_count", "price_change_max", "slow_share", "comm_count",
                "mean_response_time", "min_response_time", "price_change_score", "response_time_score"]
    ctx = features[[c for c in ctx_cols if c in features.columns]]
    df = pred.merge(ctx, on="booking_id", how="left")

    df["flag_slow_replies"] = df["mean_response_time"] > SLOW_RESPONSE_HOURS
    df["flag_repeated_changes"] = df["mod_count"] >= REPEATED_MODS
    q = df["price_change_score"].quantile(UNUSUAL_PRICE_QUANTILE)
    df["flag_unusual_price"] = (df["price_change_score"] >= q) & (df["price_change_score"] > 0)

    def action(r):
        if r["risk_category"] == HIGH_RISK:
            parts = ["Proactively confirm the booking with the guest", "monitor booking status"]
            if r["flag_repeated_changes"] or r["flag_unusual_price"]:
                parts.insert(1, "review recent price modifications")
            if r["flag_slow_replies"]:
                parts.insert(1, "prioritise pending communication")
            return "; ".join(parts).capitalize() + "."
        parts = ["Standard communication", "send normal booking reminder", "routine monitoring"]
        if r["flag_slow_replies"]:
            parts.append("keep an eye on reply times")
        return "; ".join(parts).capitalize() + "."

    df["recommended_action"] = df.apply(action, axis=1)
    return df


def retention_list(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["booking_id", "cancellation_probability", "deposit_policy", "lead_time_days", "recommended_action"]
    return (df[df["risk_category"] == HIGH_RISK].sort_values("cancellation_probability", ascending=False)
            [[c for c in cols if c in df.columns]])


def communication_list(df: pd.DataFrame) -> pd.DataFrame:
    """The communication logs hold no 'resolved/pending' status, so slow response
    patterns are used as the prioritisation signal."""
    d = df[df["flag_slow_replies"]].copy()
    d["priority"] = np.where(d["risk_category"] == HIGH_RISK, "1 - High risk + slow replies", "2 - Slow replies")
    return d.sort_values(["priority", "mean_response_time"], ascending=[True, False])[
        ["booking_id", "priority", "risk_category", "mean_response_time", "slow_share", "comm_count"]]


def pricing_list(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["flag_repeated_changes"] | df["flag_unusual_price"]].copy()
    return d.sort_values("price_change_score", ascending=False)[
        ["booking_id", "risk_category", "mod_count", "price_change_score", "price_change_max",
         "flag_repeated_changes", "flag_unusual_price"]]


def deposit_summary(df: pd.DataFrame, labels: pd.DataFrame | None = None) -> pd.DataFrame:
    g = df.groupby("deposit_policy").agg(
        bookings=("booking_id", "size"),
        high_risk=("risk_category", lambda s: int((s == HIGH_RISK).sum())),
        mean_probability=("cancellation_probability", "mean")).reset_index()
    g["high_risk_share"] = g["high_risk"] / g["bookings"]
    g["small_group"] = g["bookings"] < 30
    return g.sort_values("high_risk_share", ascending=False)


def inventory_summary(df: pd.DataFrame) -> dict:
    hi = df[df["risk_category"] == HIGH_RISK]
    return {"total": len(df), "high": len(hi),
            "share": len(hi) / len(df) if len(df) else 0.0,
            "prob_sum": float(df["cancellation_probability"].sum())}
