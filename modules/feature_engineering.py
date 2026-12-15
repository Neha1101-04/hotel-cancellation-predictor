"""Booking-level feature engineering identical to notebook cells 24, 28, 32, 39."""
from __future__ import annotations
import pandas as pd
from .config import FEATURE_ORDER, SLOW_RESPONSE_HOURS


def engineer_features(bookings: pd.DataFrame, mods: pd.DataFrame, comm: pd.DataFrame,
                      ref: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (features_table, unscored_bookings).

    features_table: one row per scorable booking = booking columns + the five model
    features (+ context columns used only for business rules / charts).
    unscored_bookings: bookings with no communication records (never imputed).
    """
    # ---- modifications (cell 24) -----------------------------------------
    m = mods.copy()
    m["price_gap"] = m["price_change_usd"] - ref["price_mean"]       # FROZEN training mean
    m["is_increase"] = (m["price_change_usd"] > 0).astype(float).where(m["price_change_usd"].notna())
    mod_agg = m.groupby("booking_id").agg(
        mod_count=("booking_id", "size"),
        price_change_sum=("price_change_usd", "sum"),
        price_change_max=("price_change_usd", "max"),
        share_increase=("is_increase", "mean"),
        price_change_score=("price_gap", "sum"),
    ).reset_index()

    # ---- communications (cell 28) ----------------------------------------
    c = comm.copy()
    c["response_gap"] = c["response_time_hours"] - ref["response_mean"]  # FROZEN training mean
    c["is_slow"] = (c["response_time_hours"] > SLOW_RESPONSE_HOURS).astype(int)
    comm_agg = c.groupby("booking_id").agg(
        comm_count=("booking_id", "size"),
        mean_response_time=("response_time_hours", "mean"),
        max_response_time=("response_time_hours", "max"),
        min_response_time=("response_time_hours", "min"),
        slow_share=("is_slow", "mean"),
        response_time_score=("response_gap", "sum"),
    ).reset_index()

    # ---- merge (cell 32) and fill (cell 39) ------------------------------
    t = bookings.merge(mod_agg, on="booking_id", how="left").merge(comm_agg, on="booking_id", how="left")
    for col in ["mod_count", "price_change_sum", "price_change_max", "share_increase", "price_change_score"]:
        t[col] = t[col].fillna(0)       # bookings without modifications, as in the notebook

    no_comm = t["comm_count"].isna()
    unscored = t.loc[no_comm, ["booking_id"]].copy()
    unscored["reason"] = "No communication records - response-time features cannot be computed"
    t = t.loc[~no_comm].reset_index(drop=True)
    t["comm_count"] = t["comm_count"].astype(int)
    t["mod_count"] = t["mod_count"].astype(int)

    for col in ["mean_response_time", "price_change_score", "response_time_score", "min_response_time"]:
        t[col] = t[col].astype(float)
    return t, unscored.reset_index(drop=True)


def model_input(features: pd.DataFrame) -> pd.DataFrame:
    """Exactly the five model features, in training order. No target, no ID."""
    return features[FEATURE_ORDER].copy()
