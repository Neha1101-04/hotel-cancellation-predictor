"""Cleaning that mirrors the notebook (cells 16-20, 37). Reference statistics
are FROZEN training values - never recomputed from the uploaded batch."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .config import UNKNOWN_DEPOSIT


def clean_ids(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["booking_id"] = out["booking_id"].astype("string").str.strip()
    return out[out["booking_id"].notna() & (out["booking_id"] != "")].copy()


def prepare_bookings(bookings: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = clean_ids(bookings)
    n0 = len(df)
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset="booking_id", keep="first")
    dep = df["deposit_policy"].astype("string").str.strip()
    n_filled = int((dep.isna() | (dep == "")).sum())
    df["deposit_policy"] = dep.mask(dep == "").fillna(UNKNOWN_DEPOSIT).astype(object)
    df["booking_id"] = df["booking_id"].astype(object)
    return df.reset_index(drop=True), {"duplicates_removed": n0 - len(df),
                                        "deposit_policy_filled_unknown": n_filled}


def prepare_modifications(mods: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = clean_ids(mods)
    n0 = len(df)
    df = df.drop_duplicates()
    df["price_change_usd"] = pd.to_numeric(df["price_change_usd"], errors="coerce")
    df["booking_id"] = df["booking_id"].astype(object)
    # Notebook cell 12: blank prices stay missing and are skipped when summing.
    return df.reset_index(drop=True), {"duplicates_removed": n0 - len(df),
                                        "missing_price": int(df["price_change_usd"].isna().sum())}


def clean_communications(comm: pd.DataFrame, ref: dict) -> tuple[pd.DataFrame, dict]:
    """negatives -> NaN, clip to frozen training fences, fill with frozen median."""
    df = clean_ids(comm)
    n0 = len(df)
    df = df.drop_duplicates()
    r = pd.to_numeric(df["response_time_hours"], errors="coerce").astype(float)
    n_missing = int(r.isna().sum())
    neg = r < 0
    n_negative = int(neg.sum())
    r[neg] = np.nan
    lo, hi = ref["response_clip_lower"], ref["response_clip_upper"]
    n_extreme = int(((r > hi) | (r < lo)).sum())
    r = r.clip(lower=lo, upper=hi)
    r = r.fillna(ref["response_median_after_clip"])
    df["response_time_hours"] = r
    df["booking_id"] = df["booking_id"].astype(object)
    return df.reset_index(drop=True), {
        "duplicates_removed": n0 - len(df), "originally_missing": n_missing,
        "negative_set_to_median": n_negative, "extreme_clipped": n_extreme}
