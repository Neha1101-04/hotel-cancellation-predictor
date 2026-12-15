"""Validation of the uploaded CSV files. Nothing here changes the data."""
from __future__ import annotations
from dataclasses import dataclass, field
import pandas as pd
from .config import SCHEMAS


@dataclass
class ValidationReport:
    name: str
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


def read_csv_safely(source):
    """Return (DataFrame | None, error message | None). `source` = path or file-like."""
    try:
        df = pd.read_csv(source)
    except pd.errors.EmptyDataError:
        return None, "The file is empty."
    except Exception as exc:
        return None, f"Could not read the file as CSV: {exc}"
    df.columns = [str(c).strip() for c in df.columns]
    return df, None


def _clean_ids(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip()


def validate_dataset(key: str, df: pd.DataFrame | None, read_error: str | None = None) -> ValidationReport:
    schema = SCHEMAS[key]
    rep = ValidationReport(schema["label"])
    if df is None:
        rep.errors.append(read_error or "No file provided.")
        return rep
    if df.empty:
        rep.errors.append("The file contains a header but no rows.")
        return rep

    missing_req = [c for c in schema["required"] if c not in df.columns]
    if missing_req:
        rep.errors.append(f"Missing required column(s): {', '.join(missing_req)}. "
                          f"Columns found: {', '.join(df.columns)}.")
        return rep
    miss_exp = [c for c in schema["expected"] if c not in df.columns]
    if miss_exp:
        rep.warnings.append(f"Expected column(s) not found (not needed for the model): {', '.join(miss_exp)}.")

    ids = _clean_ids(df["booking_id"])
    bad_ids = int(ids.isna().sum() + (ids == "").sum())
    if bad_ids:
        rep.warnings.append(f"{bad_ids} row(s) have a missing/blank booking_id and will be dropped.")

    # numeric columns must be numeric
    for col in ("price_change_usd", "response_time_hours"):
        if col in df.columns:
            coerced = pd.to_numeric(df[col], errors="coerce")
            non_numeric = int((coerced.isna() & df[col].notna()).sum())
            if non_numeric:
                rep.warnings.append(f"{non_numeric} non-numeric value(s) in '{col}' will be treated as missing.")
            if coerced.notna().sum() == 0:
                rep.errors.append(f"Column '{col}' contains no numeric values.")

    valid_ids = ids.dropna()[ids.dropna() != ""]
    full_dups = int(df.duplicated().sum())
    rep.stats = {
        "rows": int(len(df)), "columns": int(df.shape[1]),
        "missing_by_column": df.isna().sum().to_dict(),
        "exact_duplicate_rows": full_dups,
        "invalid_booking_ids": bad_ids,
        "unique_booking_ids": int(valid_ids.nunique()),
    }
    if key == "bookings":
        dup_ids = int(valid_ids.duplicated().sum())
        rep.stats["duplicate_booking_ids"] = dup_ids
        if dup_ids:
            rep.warnings.append(f"{dup_ids} duplicate booking_id row(s); the first occurrence is kept.")
        n_missing_dep = int(df["deposit_policy"].isna().sum())
        if n_missing_dep:
            rep.warnings.append(f"{n_missing_dep} missing deposit_policy value(s) will be set to 'unknown' (as in the notebook).")
    else:
        if full_dups:
            rep.warnings.append(f"{full_dups} exact duplicate row(s) will be removed so they are not double counted.")
    return rep


def validate_cross_file(bookings, mods, comms) -> ValidationReport:
    """Relationship checks between the cleaned-ID versions of the three files."""
    rep = ValidationReport("Cross-file checks")
    b_ids = set(_clean_ids(bookings["booking_id"]).dropna())
    for label, df in (("modification", mods), ("communication", comms)):
        ids = set(_clean_ids(df["booking_id"]).dropna())
        orphans = len(ids - b_ids)
        if orphans:
            rep.warnings.append(f"{orphans} booking_id(s) in the {label} file are not in the booking file; "
                                "those records are ignored.")
    c_ids = set(_clean_ids(comms["booking_id"]).dropna())
    no_comm = len(b_ids - c_ids)
    rep.stats["bookings_without_communication"] = no_comm
    if no_comm:
        rep.warnings.append(f"{no_comm} booking(s) have no communication records. The model needs response-time "
                            "features that cannot be computed without them, so these bookings are NOT scored.")
    if not (b_ids & c_ids):
        rep.errors.append("No booking_id appears in both the booking file and the communication file.")
    return rep


def validate_labels(df, read_error=None) -> ValidationReport:
    rep = ValidationReport("Optional outcome file")
    if df is None:
        rep.errors.append(read_error or "No file.")
        return rep
    cols = {"booking_id", "cancelled"}
    if not cols.issubset(df.columns):
        rep.errors.append("Outcome file needs 'booking_id' and 'cancelled' (Yes/No) columns.")
        return rep
    bad = ~df["cancelled"].astype("string").str.strip().str.lower().isin(["yes", "no"])
    if bad.any():
        rep.warnings.append(f"{int(bad.sum())} row(s) have a 'cancelled' value other than Yes/No and are ignored.")
    return rep
