"""Streamlit page renderers. Each takes the loaded ModelBundle."""
from __future__ import annotations
import pandas as pd
import streamlit as st

from . import dashboard as charts
from . import recommendations as rec
from .config import (APP_TITLE, SAMPLE_DIR, SCHEMAS, FEATURE_ORDER, HIGH_RISK, LOWER_RISK,
                     SLOW_RESPONSE_HOURS, REPEATED_MODS, UNUSUAL_PRICE_QUANTILE, COLOR_HIGH, COLOR_LOWER)
from .data_preprocessing import (prepare_bookings, prepare_modifications, clean_communications)
from .data_validation import (read_csv_safely, validate_dataset, validate_cross_file,
                              validate_labels)
from .feature_engineering import engineer_features
from .prediction import predict_risk
from .storage import get_store

SAMPLE_FILES = {"bookings": "guest_booking.csv", "modifications": "booking_modifications.csv",
                "communications": "communication_logs.csv"}
DISCLAIMER = ("The model output is a **risk estimate**, not a guarantee that a guest will cancel. "
              "Recommendations are rule-based suggestions and are not proven to prevent cancellations.")


# ------------------------------------------------------------------ helpers
def _kpi(col, label, value, help_=None):
    with col:
        with st.container(border=True):
            st.metric(label, value, help=help_)


def _need_predictions():
    preds = get_store().get("predictions")
    if preds is None:
        st.info("No predictions yet. Go to **Upload & Analyze**, process your three CSV files and run predictions.")
    return preds


def _risk_style(val):
    color = COLOR_HIGH if val == HIGH_RISK else COLOR_LOWER
    return f"color: #191919; background-color: {color}; font-weight: 600; text-align: center"


def _legend_note():
    st.caption(f"Colour key: **{HIGH_RISK}** = orange, **{LOWER_RISK}** = blue. Risk is always also written as text.")


# --------------------------------------------------------------------- Home
def home(bundle):
    st.title(APP_TITLE)
    st.markdown("Predict which hotel bookings are most at risk of cancellation and turn the result into "
                "practical actions for the front desk, revenue and operations teams.")
    st.info(DISCLAIMER)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Why predict cancellations?")
        st.markdown(
            "- **Retention** - reach out early to bookings that look fragile.\n"
            "- **Communication** - spot slow-reply patterns before they hurt the guest experience.\n"
            "- **Pricing clarity** - find bookings with repeated or unusual price changes.\n"
            "- **Inventory planning** - see how many rooms carry elevated cancellation risk.")
        st.subheader("How it works")
        st.markdown(
            "1. **Upload** the booking, modification and communication CSV files.\n"
            "2. The app **validates and cleans** them exactly as in model development.\n"
            "3. It **calculates the five model features** per booking (you never type them).\n"
            "4. Your saved **Random Forest** estimates each cancellation probability.\n"
            "5. Bookings at or above the saved **threshold** are labelled *High Risk*.\n"
            "6. Review recommendations and the dashboard, then **download** the results.")
    with c2:
        st.subheader("Model information")
        with st.container(border=True):
            p = bundle.estimator_params
            st.markdown(f"**Model:** {bundle.estimator_name} inside a Scikit-learn pipeline "
                        "(MinMaxScaler + OneHotEncoder + classifier)")
            st.markdown(f"**Classification threshold (from saved artifact):** `{bundle.threshold:.2f}`")
            st.markdown("**Rule:** probability >= threshold -> *High Risk*; otherwise *Lower Risk*")
            st.markdown("**Input features:** " + ", ".join(f"`{f}`" for f in FEATURE_ORDER))
            st.markdown("**Hyper-parameters:** " + ", ".join(f"{k}={v}" for k, v in p.items()))
            st.markdown("**Known deposit policies:** " + ", ".join(f"`{c}`" for c in bundle.known_deposit_policies))
        if bundle.version_warning:
            st.warning(bundle.version_warning)
        st.subheader("Three separate things")
        st.markdown("- **Model prediction** - probability + risk category.\n"
                    "- **Rule-based recommendation** - transparent if/then suggestions.\n"
                    "- **Actual business outcome** - only known after the stay; shown only if you upload outcomes.")


# ------------------------------------------------------------------- Upload
def _read_sources(use_sample: bool):
    out = {}
    for key, schema in SCHEMAS.items():
        up = st.session_state.get(f"up_{key}")
        if up is not None:
            out[key] = read_csv_safely(up)
        elif use_sample:
            out[key] = read_csv_safely(SAMPLE_DIR / SAMPLE_FILES[key])
        else:
            out[key] = None
    return out


def _show_report(key, df, rep):
    badge = "✅" if rep.ok else "❌"
    with st.expander(f"{badge} {rep.name}", expanded=not rep.ok):
        for e in rep.errors:
            st.error(e)
        for w in rep.warnings:
            st.warning(w)
        if df is not None and rep.ok:
            s = rep.stats
            m = st.columns(4)
            m[0].metric("Rows", f"{s['rows']:,}")
            m[1].metric("Unique booking IDs", f"{s['unique_booking_ids']:,}")
            m[2].metric("Exact duplicate rows", s["exact_duplicate_rows"])
            m[3].metric("Invalid booking IDs", s["invalid_booking_ids"])
            st.markdown("**Preview (first 10 rows)**")
            st.dataframe(df.head(10), width="stretch", hide_index=True)
            miss = pd.DataFrame({"column": list(s["missing_by_column"]),
                                 "missing values": list(s["missing_by_column"].values())})
            st.markdown("**Missing values by column**")
            st.dataframe(miss, width="stretch", hide_index=True)


def upload(bundle):
    store = get_store()
    st.title("Upload & Analyze Bookings")
    st.markdown("Upload the three operational CSV files. Model features are calculated for you.")

    cols = st.columns(3)
    for col, (key, schema) in zip(cols, SCHEMAS.items()):
        with col:
            st.file_uploader(schema["label"], type="csv", key=f"up_{key}")
            st.caption("Required columns: " + ", ".join(f"`{c}`" for c in schema["required"]))
    with st.expander("Optional: upload known outcomes for retrospective evaluation"):
        st.caption("A CSV with `booking_id` and `cancelled` (Yes/No). It is **never** used as a prediction "
                   "feature - only to compare predictions with what happened.")
        st.file_uploader("Outcome CSV (optional)", type="csv", key="up_labels")

    if st.button("Use bundled sample files (original project data)"):
        st.session_state["use_sample"] = True
    if st.session_state.get("use_sample") and not any(
            st.session_state.get(f"up_{k}") for k in SCHEMAS):
        st.caption("Using the bundled sample files. Upload your own files above to override them.")
    sources = _read_sources(bool(st.session_state.get("use_sample")))

    if any(v is None for v in sources.values()):
        missing = [SCHEMAS[k]["label"] for k, v in sources.items() if v is None]
        st.warning("Waiting for: " + "; ".join(missing) + ". Predictions are disabled until all three files are valid.")

    st.subheader("1. Validation")
    reports, frames = {}, {}
    for key, src in sources.items():
        if src is None:
            continue
        df, err = src
        reports[key] = validate_dataset(key, df, err)
        frames[key] = df
        _show_report(key, df, reports[key])

    if len(frames) < 3 or not all(r.ok for r in reports.values()):
        if len(frames) == 3:
            st.error("Fix the errors above before processing.")
        return

    cross = validate_cross_file(frames["bookings"], frames["modifications"], frames["communications"])
    for w in cross.warnings:
        st.warning(w)
    for e in cross.errors:
        st.error(e)
    if not cross.ok:
        return

    st.subheader("2. Process datasets")
    if st.button("Clean, merge and engineer features", type="primary"):
        ref = bundle.reference
        b, b_stats = prepare_bookings(frames["bookings"])
        m, m_stats = prepare_modifications(frames["modifications"])
        c, c_stats = clean_communications(frames["communications"], ref)
        feats, unscored = engineer_features(b, m, c, ref)
        store.clear_from("features")
        store.set("features", feats)
        store.set("unscored", unscored)
        store.set("prep_stats", {"bookings": b_stats, "modifications": m_stats, "communications": c_stats})
        store.set("n_input_bookings", len(b))
        lab = None
        if st.session_state.get("up_labels") is not None:
            ldf, lerr = read_csv_safely(st.session_state["up_labels"])
            lrep = validate_labels(ldf, lerr)
            for e in lrep.errors: st.error(e)
            for w in lrep.warnings: st.warning(w)
            if lrep.ok:
                lab = ldf[["booking_id", "cancelled"]].copy()
                lab["booking_id"] = lab["booking_id"].astype(str).str.strip()
        store.set("labels", lab)

    feats = store.get("features")
    if feats is None:
        return
    unscored = store.get("unscored")
    stats = store.get("prep_stats")
    c1, c2, c3 = st.columns(3)
    _kpi(c1, "Bookings in file", f"{store.get('n_input_bookings'):,}")
    _kpi(c2, "Valid bookings processed", f"{len(feats):,}")
    _kpi(c3, "Not scored (no communication records)", f"{len(unscored):,}")
    with st.expander("Cleaning summary (applied with frozen training statistics)"):
        cs = stats["communications"]
        st.markdown(
            f"- Bookings: {stats['bookings']['duplicates_removed']} duplicates removed; "
            f"{stats['bookings']['deposit_policy_filled_unknown']} missing deposit policies set to `unknown`.\n"
            f"- Modifications: {stats['modifications']['duplicates_removed']} duplicates removed; "
            f"{stats['modifications']['missing_price']} blank prices left missing and skipped in sums.\n"
            f"- Communications: {cs['negative_set_to_median']} negative response times replaced by the "
            f"training median; {cs['extreme_clipped']} extreme values clipped to the training fences; "
            f"{cs['duplicates_removed']} duplicates removed.")
        r = bundle.reference
        st.caption(f"Training reference values: price mean {r['price_mean']:.4f}, response mean "
                   f"{r['response_mean']:.4f}, response clip range [{r['response_clip_lower']:.2f}, "
                   f"{r['response_clip_upper']:.2f}], median fill {r['response_median_after_clip']:.4f}.")
    if len(unscored):
        with st.expander(f"Bookings not scored ({len(unscored)})"):
            st.dataframe(unscored, width="stretch", hide_index=True)

    st.subheader("3. Engineered model features")
    st.caption("These five columns, in this order, are exactly what the model receives.")
    show = feats[["booking_id"] + FEATURE_ORDER]
    st.dataframe(show, width="stretch", hide_index=True)

    st.subheader("4. Predict")
    if st.button("Run cancellation predictions", type="primary"):
        try:
            preds = predict_risk(bundle.model, bundle.threshold, feats)
            full = rec.add_recommendations(preds, feats)
            store.set("predictions", full)
            st.success(f"Predictions generated for {len(full):,} bookings. Open **Predictions** in the sidebar.")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
    elif store.get("predictions") is not None:
        st.success("Predictions are ready for this session. Open **Predictions** in the sidebar.")


# -------------------------------------------------------------- Predictions
def predictions(bundle):
    st.title("Cancellation Risk Predictions")
    df = _need_predictions()
    if df is None:
        return
    st.caption(f"Threshold used: {bundle.threshold:.2f}. {DISCLAIMER}")
    f1, f2, f3, f4 = st.columns([2, 2, 2, 2])
    q = f1.text_input("Search booking ID")
    risk = f2.multiselect("Risk category", [HIGH_RISK, LOWER_RISK], default=[HIGH_RISK, LOWER_RISK])
    dep = f3.multiselect("Deposit policy", sorted(df["deposit_policy"].unique()))
    pmin = f4.slider("Minimum probability", 0.0, 1.0, 0.0, 0.01)
    only_high = st.toggle("Show high-risk bookings only")
    sort_by = st.radio("Sort by probability", ["Highest first", "Lowest first"], horizontal=True)

    view = df.copy()
    if q: view = view[view["booking_id"].str.contains(q.strip(), case=False, na=False)]
    if only_high: view = view[view["risk_category"] == HIGH_RISK]
    elif risk: view = view[view["risk_category"].isin(risk)]
    else: view = view.iloc[0:0]
    if dep: view = view[view["deposit_policy"].isin(dep)]
    view = view[view["cancellation_probability"] >= pmin]
    view = view.sort_values("cancellation_probability", ascending=(sort_by == "Lowest first"))

    _kpi_cols = st.columns(3)
    _kpi(_kpi_cols[0], "Bookings shown", f"{len(view):,}")
    _kpi(_kpi_cols[1], "High risk in view", f"{int((view['risk_category'] == HIGH_RISK).sum()):,}")
    _kpi(_kpi_cols[2], "Average probability", f"{view['cancellation_probability'].mean():.1%}" if len(view) else "-")
    _legend_note()

    table = view[["booking_id", "cancellation_probability", "predicted_cancelled", "risk_category",
                  "recommended_action"]].rename(columns={
        "booking_id": "Booking ID", "cancellation_probability": "Cancellation probability",
        "predicted_cancelled": "Predicted cancelled", "risk_category": "Risk category",
        "recommended_action": "Recommended action (rule-based)"})
    st.dataframe(
        table.style.map(_risk_style, subset=["Risk category"]),
        width="stretch", hide_index=True, height=520,
        column_config={"Cancellation probability": st.column_config.ProgressColumn(
            "Cancellation probability", min_value=0.0, max_value=1.0, format="%.3f"),
            "Recommended action (rule-based)": st.column_config.TextColumn(width="large")})

    out_cols = ["booking_id", "cancellation_probability", "predicted_cancelled", "risk_category",
                "recommended_action"]
    export = view[out_cols + [c for c in FEATURE_ORDER if c in view.columns]].copy()
    export.insert(3, "threshold_used", round(bundle.threshold, 4))
    d1, d2 = st.columns(2)
    d1.download_button("Download filtered results (CSV)", export.to_csv(index=False).encode(),
                       "cancellation_risk_predictions_filtered.csv", "text/csv")
    full = df[out_cols + [c for c in FEATURE_ORDER if c in df.columns]].copy()
    full.insert(3, "threshold_used", round(bundle.threshold, 4))
    d2.download_button("Download all results (CSV)", full.to_csv(index=False).encode(),
                       "cancellation_risk_predictions.csv", "text/csv")


# ---------------------------------------------------- Business recommendations
def recommendations(bundle):
    st.title("Business Recommendations")
    df = _need_predictions()
    if df is None:
        return
    st.info("**Layers:** the *risk category* comes from the model. Everything on this page is a "
            "*rule-based suggestion* built from it. These actions are not proven to prevent cancellations.")
    t1, t2, t3, t4, t5, t6 = st.tabs(["Customer retention", "Communication", "Pricing & modifications",
                                      "Deposit policy", "Inventory", "Rules used"])
    high = rec.retention_list(df)
    with t1:
        st.subheader("Customer retention")
        st.markdown(f"**{len(high):,}** bookings are classified {HIGH_RISK}. Suggested approach: contact them "
                    "proactively, confirm booking details and monitor status up to arrival. Highest probabilities first.")
        st.dataframe(high, width="stretch", hide_index=True,
                     column_config={"cancellation_probability": st.column_config.ProgressColumn(
                         "cancellation_probability", min_value=0.0, max_value=1.0, format="%.3f")})
    with t2:
        st.subheader("Communication management")
        comm = rec.communication_list(df)
        st.markdown(f"The communication logs contain response times but **no resolved/pending status**, so "
                    f"unresolved queries cannot be identified directly. Instead, bookings with a mean response "
                    f"time above **{SLOW_RESPONSE_HOURS} hours** (the notebook's 'slow' definition) are prioritised; "
                    f"high-risk bookings come first. **{len(comm):,}** bookings match.")
        st.dataframe(comm, width="stretch", hide_index=True)
    with t3:
        st.subheader("Pricing and modification monitoring")
        pr = rec.pricing_list(df)
        st.markdown(f"Bookings with **{REPEATED_MODS}+ modifications** or a cumulative price-change score in the "
                    f"top {int((1-UNUSUAL_PRICE_QUANTILE)*100)}% of this batch. Suggested action: review whether the "
                    f"price changes were clearly explained to the guest. **{len(pr):,}** bookings flagged.")
        st.dataframe(pr, width="stretch", hide_index=True)
    with t4:
        st.subheader("Deposit policy analysis")
        ds = rec.deposit_summary(df)
        st.plotly_chart(charts.deposit_share_chart(ds), width="stretch")
        st.dataframe(ds.rename(columns={"high_risk_share": "high_risk_share", "small_group": "fewer than 30 bookings"}),
                     width="stretch", hide_index=True,
                     column_config={"high_risk_share": st.column_config.NumberColumn(format="percent"),
                                    "mean_probability": st.column_config.NumberColumn(format="%.3f")})
        st.warning("These are **observed patterns in predicted risk**, not proof that a deposit policy causes "
                   "or prevents cancellations. In the notebook, deposit policy was among the weaker features. "
                   "Groups with few bookings are unreliable.")
    with t5:
        st.subheader("Inventory management")
        inv = rec.inventory_summary(df)
        c = st.columns(3)
        _kpi(c[0], "High-risk bookings", f"{inv['high']:,}")
        _kpi(c[1], "Share of bookings", f"{inv['share']:.1%}")
        _kpi(c[2], "Sum of probabilities", f"{inv['prob_sum']:.0f}",
             "Indicative only; probabilities are not guaranteed to be calibrated.")
        st.markdown("Use these counts to plan housekeeping, room availability and staffing around bookings that "
                    "may not materialise. This dataset has no revenue or room-night data, so exposure is shown in "
                    "bookings. **Overbooking is not recommended automatically** - it needs a separate business decision.")
        i1, i2 = st.columns(2)
        if "room_type" in df: i1.plotly_chart(charts.room_risk_chart(df, "room_type", "Risk by room type"), width="stretch")
        if "booking_channel" in df: i2.plotly_chart(charts.room_risk_chart(df, "booking_channel", "Risk by booking channel"), width="stretch")
    with t6:
        st.subheader("Rules used (transparent)")
        st.table(pd.DataFrame(rec.RULES, columns=["Condition", "Suggested action"]))


# ---------------------------------------------------------------- Dashboard
def management_dashboard(bundle):
    st.title("Management Dashboard")
    df = _need_predictions()
    if df is None:
        return
    st.caption("All figures are computed from the data you uploaded and processed in this session.")
    n = len(df); hi = int((df["risk_category"] == HIGH_RISK).sum())
    k = st.columns(4)
    _kpi(k[0], "Total bookings analyzed", f"{n:,}")
    _kpi(k[1], "Predicted high-risk", f"{hi:,}")
    _kpi(k[2], "Predicted lower-risk", f"{n - hi:,}")
    _kpi(k[3], "Flagged as high risk", f"{hi / n:.1%}")

    c1, c2 = st.columns(2)
    c1.plotly_chart(charts.risk_distribution(df), width="stretch")
    c2.plotly_chart(charts.probability_distribution(df, bundle.threshold), width="stretch")
    c3, c4 = st.columns(2)
    c3.plotly_chart(charts.risk_by_deposit(df), width="stretch")
    c4.plotly_chart(charts.response_vs_risk(df), width="stretch")
    st.plotly_chart(charts.top_probabilities(df), width="stretch")

    labels = get_store().get("labels")
    if labels is not None:
        _evaluation(df, labels)


def _evaluation(df, labels):
    from sklearn.metrics import (confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score)
    st.subheader("Actual business outcomes (retrospective, optional)")
    lab = labels.assign(y=labels["cancelled"].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})).dropna(subset=["y"])
    m = df.merge(lab[["booking_id", "y"]], on="booking_id")
    if m.empty:
        st.info("No booking IDs overlap between predictions and the outcome file.")
        return
    y = m["y"].astype(int); p = (m["risk_category"] == HIGH_RISK).astype(int)
    st.warning("The saved model was trained on the labelled bookings, so scores on those bookings are "
               "optimistic. Use this section only to sanity-check the pipeline, not as proof of accuracy.")
    c = st.columns(4)
    _kpi(c[0], "Bookings matched", f"{len(m):,}")
    _kpi(c[1], "Precision", f"{precision_score(y, p, zero_division=0):.2f}")
    _kpi(c[2], "Recall", f"{recall_score(y, p, zero_division=0):.2f}")
    _kpi(c[3], "F1", f"{f1_score(y, p, zero_division=0):.2f}")
    if y.nunique() == 2:
        st.caption(f"ROC-AUC: {roc_auc_score(y, m['cancellation_probability']):.3f}")
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    st.table(pd.DataFrame([[tn, fp], [fn, tp]], index=["Actually kept", "Actually cancelled"],
                          columns=["Predicted Lower Risk", "Predicted High Risk"]))
