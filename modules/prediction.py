"""Run the saved pipeline and apply the stored threshold."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .config import FEATURE_ORDER, HIGH_RISK, LOWER_RISK
from .feature_engineering import model_input


def predict_risk(model, threshold: float, features: pd.DataFrame) -> pd.DataFrame:
    X = model_input(features)
    if list(X.columns) != FEATURE_ORDER:
        raise ValueError("Feature columns/order do not match the trained model.")
    if X.isna().any().any():
        raise ValueError("Model input contains missing values; refusing to predict.")
    pos = list(model.classes_).index(1)
    proba = np.asarray(model.predict_proba(X))[:, pos]
    if not ((proba >= 0) & (proba <= 1)).all():
        raise ValueError("Predicted probabilities fall outside [0, 1].")
    high = proba >= threshold
    return pd.DataFrame({
        "booking_id": features["booking_id"].to_numpy(),
        "cancellation_probability": proba,
        "predicted_cancelled": np.where(high, "Yes", "No"),
        "risk_category": np.where(high, HIGH_RISK, LOWER_RISK),
    })
