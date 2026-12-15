"""Central configuration. Every value here is traceable to the training notebook
(`assets/Predicting_Hotel_Booking_Cancellations_updated_RF.ipynb`) or is a clearly
labelled business-rule setting that does NOT affect the model."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "hotel_cancellation_model.pkl"
REFERENCE_PATH = ROOT / "reference_values.json"
SAMPLE_DIR = ROOT / "sample_data"

APP_TITLE = "Hotel Booking Risk Management Dashboard"

# ---- Model contract (notebook cell 83 / 85) --------------------------------
FEATURE_ORDER = [
    "mean_response_time",
    "price_change_score",
    "deposit_policy",
    "response_time_score",
    "min_response_time",
]
NUMERIC_FEATURES = ["mean_response_time", "price_change_score",
                    "response_time_score", "min_response_time"]
CATEGORICAL_FEATURES = ["deposit_policy"]
TRAINING_SKLEARN_VERSION = "1.9.0"   # notebook cell 122
UNKNOWN_DEPOSIT = "unknown"          # notebook cell 37

# ---- Raw CSV schemas (notebook cell 4 / 7) ---------------------------------
# required = needed to compute a model feature; expected = in the original schema
SCHEMAS = {
    "bookings": {
        "label": "Booking CSV (guest_booking.csv)",
        "required": ["booking_id", "deposit_policy"],
        "expected": ["room_type", "booking_channel", "lead_time_days"],
    },
    "modifications": {
        "label": "Booking modifications CSV (booking_modifications.csv)",
        "required": ["booking_id", "price_change_usd"],
        "expected": ["record_id", "mod_date", "mod_type"],
    },
    "communications": {
        "label": "Communication logs CSV (communication_logs.csv)",
        "required": ["booking_id", "response_time_hours"],
        "expected": ["record_id", "contact_date", "channel"],
    },
}

# ---- Labels ------------------------------------------------------------------
HIGH_RISK = "High Risk"
LOWER_RISK = "Lower Risk"
# Validated categorical palette slots 1 and 2 (adjacent pair, CVD-safe)
COLOR_LOWER = "#257de0"
COLOR_HIGH = "#f47230"
RISK_COLORS = {LOWER_RISK: COLOR_LOWER, HIGH_RISK: COLOR_HIGH}

# ---- Business-rule settings (NOT model parameters) ---------------------------
SLOW_RESPONSE_HOURS = 12      # notebook cell 28: is_slow = response_time_hours > 12
REPEATED_MODS = 3             # 3+ modifications = "repeated" (business setting)
UNUSUAL_PRICE_QUANTILE = 0.90 # top decile of price_change_score in the batch
