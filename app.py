"""Hotel booking cancellation predictor (Streamlit).

Needs two files next to this script (both created from your notebook):
  - hotel_cancellation_model.pkl   -> {'model': pipeline, 'threshold': float}
  - reference_values.json          -> {'response_mean': float, 'price_mean': float}

Run with:  streamlit run app.py
"""
import json

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Hotel Cancellation Predictor", page_icon="🏨")


@st.cache_resource
def load_artifacts():
    bundle = joblib.load("hotel_cancellation_model.pkl")
    with open("reference_values.json") as f:
        ref = json.load(f)
    return bundle["model"], float(bundle["threshold"]), ref


def deposit_options(model):
    """Read the deposit policy categories the model was trained on."""
    try:
        pre = model.named_steps["preprocessor"]
        return list(pre.named_transformers_["cat"].categories_[0])
    except Exception:
        return ["unknown"]


def parse_prices(text):
    """'50, -20, 15.5' -> [50.0, -20.0, 15.5]. Returns (values, error_message)."""
    if not text.strip():
        return [], None
    try:
        return [float(x) for x in text.split(",") if x.strip()], None
    except ValueError:
        return [], "Enter price changes as numbers separated by commas, e.g. 50, -20"


model, threshold, ref = load_artifacts()

st.title("🏨 Hotel Booking Cancellation Predictor")
st.write(
    "Enter what is known about a booking's deposit policy, guest communication "
    "and price changes to estimate how likely it is to be cancelled."
)

# ---------- Inputs ----------
st.subheader("Booking details")
deposit = st.selectbox("Deposit policy", deposit_options(model))

st.subheader("Guest communication")
col1, col2, col3 = st.columns(3)
n_contacts = col1.number_input("Number of contacts", min_value=1, value=3, step=1)
mean_resp = col2.number_input("Average response time (hours)", min_value=0.0, value=6.0)
min_resp = col3.number_input("Fastest response time (hours)", min_value=0.0, value=1.0)

st.subheader("Price changes (from booking modifications)")
price_text = st.text_input(
    "Price changes in USD, comma separated (leave blank if none)",
    placeholder="e.g. 50, -20, 35",
)
prices, price_error = parse_prices(price_text)
if price_error:
    st.error(price_error)

# ---------- Prediction ----------
if st.button("Predict", type="primary", disabled=price_error is not None):
    if min_resp > mean_resp:
        st.warning("Fastest response time cannot be higher than the average. Please check the inputs.")
        st.stop()

    # Rebuild the engineered features exactly as in the notebook:
    # each score is the sum of (value - overall average) across the records.
    response_time_score = n_contacts * (mean_resp - ref["response_mean"])
    price_change_score = sum(p - ref["price_mean"] for p in prices)  # 0 when there are none

    row = pd.DataFrame(
        [
            {
                "mean_response_time": mean_resp,
                "price_change_score": price_change_score,
                "deposit_policy": deposit,
                "response_time_score": response_time_score,
                "min_response_time": min_resp,
            }
        ]
    )

    prob = float(model.predict_proba(row)[0, 1])
    will_cancel = prob >= threshold

    st.divider()
    st.metric("Estimated cancellation probability", f"{prob:.0%}")
    st.progress(min(max(prob, 0.0), 1.0))

    if will_cancel:
        st.error(
            f"High risk: probability is above the decision threshold ({threshold:.2f}). "
            "Consider a reminder call or a confirmation request."
        )
    else:
        st.success(f"Lower risk: probability is below the decision threshold ({threshold:.2f}).")

    with st.expander("Inputs sent to the model"):
        st.dataframe(row)

with st.expander("About this model"):
    st.write(
        "Trained on historical bookings using deposit policy, guest response times "
        "and price-change history. Validation ROC-AUC is about 0.7, so treat the "
        "output as a risk signal to prioritise follow-ups, not as a certain outcome. "
        f"The decision threshold ({threshold:.2f}) was chosen to favour catching "
        "more cancellations at the cost of some false alarms."
    )
