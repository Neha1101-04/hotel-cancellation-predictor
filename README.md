# Hotel Booking Risk Management Dashboard

A Streamlit application that integrates an **already-trained Random Forest** model to estimate the
cancellation risk of hotel bookings from three operational CSV files, then turns the results into
rule-based business recommendations and an interactive management dashboard.

> The model output is a **risk estimate, not a guarantee** that a guest will cancel. Recommendations are
> rule-based suggestions and are not proven to prevent cancellations. The app never retrains the model.
## Live app : https://hotel-cancellation-predictor-au2hapwngtktotqvmuuibj.streamlit.app/

## Screenshots
| Overview | Predictions |
|---|---|
| ![Home](assets/screenshots/home.png) | ![Predictions](assets/screenshots/pred.png) |
| **Recommendations** | **Management dashboard** |
| ![Recommendations](assets/screenshots/rec.png) | ![Dashboard](assets/screenshots/dash.png) |

## Business problem
Cancellations leave rooms unsold and make staffing and inventory harder to plan. If management can see
which bookings look most fragile, it can communicate earlier, review confusing price changes and plan
availability more carefully.

## Machine-learning approach (from the notebook)
* Model: tuned `RandomForestClassifier` inside a Scikit-learn `Pipeline`
  (`MinMaxScaler` on numeric features, `OneHotEncoder(drop='first', handle_unknown='ignore')` on `deposit_policy`).
* Features, in training order: `mean_response_time`, `price_change_score`, `deposit_policy`,
  `response_time_score`, `min_response_time`.
* Threshold: read from the artifact (`0.28`). `probability >= threshold` -> **High Risk**, else **Lower Risk**.

## Model integration
`hotel_cancellation_model.pkl` is a dict `{'model': pipeline, 'threshold': float}` loaded with Joblib and cached
with `st.cache_resource`. The raw five-column DataFrame goes straight into `predict_proba()`; no scaler or
encoder is applied manually. Unseen deposit-policy values are handled by the pipeline's encoder.

## Feature engineering and the reference-value issue
The notebook computes `price_gap` and `response_gap` using **overall means from the full training files**, and
its cleaning of response times uses IQR fences and a median from the full communication file.
Recomputing those per uploaded batch would silently change the features (the test suite proves this).

The model artifact does **not** contain these values, and the notebook only saved two of them
(cell 121, `reference_values.json`, which was not supplied). So `scripts/generate_reference_values.py`
recomputes them from the original modification and communication files with the notebook's exact steps and
writes `reference_values.json`. They were verified against numbers printed in the notebook
(Q1 4.2945, Q3 11.9963, fences -7.2582 / 23.5490, cleaned mean 8.3760, median 8.1279).

| Feature | Calculation (identical to notebook) |
|---|---|
| `price_change_score` | sum over a booking's modification rows of `price_change_usd - price_mean` (blank prices skipped); 0 if no modifications |
| `mean_response_time`, `min_response_time` | mean / min of cleaned `response_time_hours` per booking |
| `response_time_score` | sum over a booking's rows of `cleaned response - response_mean` |
| `deposit_policy` | missing -> `'unknown'` |

Cleaning of `response_time_hours`: negatives -> missing; clip to `[max(lower fence, 0), upper fence]`; missing -> median.
All constants are the frozen training values.

**Bookings with no communication records** cannot get response-time features. The notebook never encountered
this case, so rather than invent an imputation they are listed as *not scored*.

## Dataset upload instructions
Upload three CSVs on **Upload & Analyze** (or press *Use bundled sample files*):

| File | Required columns | Also expected |
|---|---|---|
| Booking | `booking_id`, `deposit_policy` | `room_type`, `booking_channel`, `lead_time_days` |
| Modifications | `booking_id`, `price_change_usd` | `record_id`, `mod_date`, `mod_type` |
| Communication logs | `booking_id`, `response_time_hours` | `record_id`, `contact_date`, `channel` |

An optional outcome CSV (`booking_id`, `cancelled` Yes/No) enables a retrospective evaluation on the dashboard.
It is never used as a feature. Note the saved model was trained on labelled bookings, so such scores are optimistic.

## Installation and run
```bash
cd hotel_booking_risk_dashboard
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Run the tests:
```bash
python -m pytest -q
```
If you ever need to regenerate the frozen reference values:
```bash
python scripts/generate_reference_values.py --modifications path/to/booking_modifications.csv --communications path/to/communication_logs.csv
```
`scikit-learn==1.9.0` is pinned because the model was pickled with that version.

## Pages
1. **Home / Overview** - purpose, workflow, model details, threshold.
2. **Upload & Analyze** - validation, previews, missing values, duplicates, cleaning, engineered features, run predictions.
3. **Predictions** - searchable/filterable/sortable table with risk colours, CSV download.
4. **Business Recommendations** - retention, communication, pricing, deposit policy, inventory, and the rules used.
5. **Management Dashboard** - KPIs and five Plotly charts computed only from your processed data.

## Project structure
```
app.py                     # entry point + sidebar navigation
modules/config.py          # schemas, feature order, business-rule settings
modules/model_loader.py    # artifact + reference loading and checks
modules/data_validation.py # CSV validation
modules/data_preprocessing.py
modules/feature_engineering.py
modules/prediction.py
modules/recommendations.py
modules/dashboard.py       # Plotly charts
modules/pages.py           # page renderers
modules/storage.py         # session-state store (swap for SQLite/Supabase later)
scripts/generate_reference_values.py
tests/                     # 23 tests incl. notebook-parity test
```

## Limitations and future improvements
* The communication logs have no resolved/pending status, so "unresolved queries" are approximated by slow response times (> 12 h, the notebook's definition).
* Rule thresholds (3+ modifications, top-decile price score) are adjustable business settings in `modules/config.py`, not model parameters.
* Deposit policy was a weak feature in the notebook; deposit-policy comparisons are observed patterns only.
* Probabilities are not verified to be calibrated; "sum of probabilities" is indicative only.
* The bundled sample data includes bookings the model was trained on.
* Future: persistent storage (SQLite/Supabase), outcome tracking over time, drift monitoring, a calibrated model.
