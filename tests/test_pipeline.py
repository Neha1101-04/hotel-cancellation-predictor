"""Run with:  python -m pytest -q"""
import numpy as np
import pandas as pd
import pytest

from modules.config import SAMPLE_DIR, FEATURE_ORDER, HIGH_RISK, LOWER_RISK
from modules.model_loader import load_bundle, ModelLoadError
from modules.data_validation import validate_dataset, validate_cross_file, read_csv_safely
from modules.data_preprocessing import prepare_bookings, prepare_modifications, clean_communications
from modules.feature_engineering import engineer_features, model_input
from modules.prediction import predict_risk
from modules import recommendations as rec


@pytest.fixture(scope="module")
def bundle():
    return load_bundle()


@pytest.fixture(scope="module")
def raw():
    return (pd.read_csv(SAMPLE_DIR / "guest_booking.csv"),
            pd.read_csv(SAMPLE_DIR / "booking_modifications.csv"),
            pd.read_csv(SAMPLE_DIR / "communication_logs.csv"))


def app_features(raw, ref):
    bk, bm, comm = raw
    b, _ = prepare_bookings(bk); m, _ = prepare_modifications(bm); c, _ = clean_communications(comm, ref)
    return engineer_features(b, m, c, ref)


def notebook_features(raw):
    """LITERAL copy of the notebook's cleaning + feature code (cells 16-20, 24, 28, 32, 37, 39),
    using whole-file statistics exactly as the notebook does."""
    bk, bm, comm = [d.copy() for d in raw]
    comm.loc[comm['response_time_hours'] < 0, 'response_time_hours'] = np.nan
    Q1 = comm['response_time_hours'].quantile(0.25); Q3 = comm['response_time_hours'].quantile(0.75)
    IQR = Q3 - Q1; lower = Q1 - 1.5 * IQR; upper = Q3 + 1.5 * IQR
    comm['response_time_hours'] = comm['response_time_hours'].clip(lower=max(lower, 0), upper=upper)
    comm['response_time_hours'] = comm['response_time_hours'].fillna(comm['response_time_hours'].median())
    bm['price_gap'] = bm['price_change_usd'] - bm['price_change_usd'].mean()
    mod_agg = bm.groupby('booking_id').agg(price_change_score=('price_gap', 'sum')).reset_index()
    comm['response_gap'] = comm['response_time_hours'] - comm['response_time_hours'].mean()
    comm_agg = comm.groupby('booking_id').agg(
        mean_response_time=('response_time_hours', 'mean'),
        min_response_time=('response_time_hours', 'min'),
        response_time_score=('response_gap', 'sum')).reset_index()
    t = bk.copy()
    for tab in [mod_agg, comm_agg]:
        t = t.merge(tab, on='booking_id', how='left')
    t['deposit_policy'] = t['deposit_policy'].fillna('unknown')
    t['price_change_score'] = t['price_change_score'].fillna(0)
    return t


# ---- model + reference ------------------------------------------------------
def test_model_loads_and_threshold(bundle):
    assert bundle.threshold == pytest.approx(0.28)
    assert list(bundle.model.feature_names_in_) == FEATURE_ORDER


def test_reference_matches_notebook_printed_values(bundle):
    r = bundle.reference
    assert r["response_q1"] == pytest.approx(4.294455570566598)          # cell 17
    assert r["response_q3"] == pytest.approx(11.996258620940727)
    assert r["response_lower_fence"] == pytest.approx(-7.258249004994596)  # cell 18
    assert r["response_upper_fence"] == pytest.approx(23.548963196501923)
    assert r["response_mean"] == pytest.approx(8.376039, abs=1e-6)        # cell 21
    assert r["response_median_after_clip"] == pytest.approx(8.127945, abs=1e-6)


def test_missing_model_gives_clear_error(tmp_path):
    with pytest.raises(ModelLoadError):
        load_bundle(tmp_path / "nope.pkl")


# ---- validation -------------------------------------------------------------
def test_validation_accepts_real_files(raw):
    for key, df in zip(["bookings", "modifications", "communications"], raw):
        assert validate_dataset(key, df).ok
    assert validate_cross_file(*raw).ok


@pytest.mark.parametrize("key,drop", [("bookings", "deposit_policy"), ("modifications", "price_change_usd"),
                                      ("communications", "response_time_hours"), ("bookings", "booking_id")])
def test_missing_required_column_is_error(raw, key, drop):
    df = dict(zip(["bookings", "modifications", "communications"], raw))[key].drop(columns=drop)
    rep = validate_dataset(key, df)
    assert not rep.ok and drop in rep.errors[0]


def test_empty_and_unreadable_file():
    assert not validate_dataset("bookings", None, "boom").ok
    assert not validate_dataset("bookings", pd.DataFrame(columns=["booking_id", "deposit_policy"])).ok


def test_invalid_ids_and_duplicates(raw):
    bk = raw[0].head(10).copy()
    bk.loc[0, "booking_id"] = None; bk.loc[1, "booking_id"] = "  "
    bk = pd.concat([bk, bk.iloc[[5]]])
    rep = validate_dataset("bookings", bk)
    assert rep.stats["invalid_booking_ids"] == 2 and rep.stats["duplicate_booking_ids"] == 1
    prepared, st_ = prepare_bookings(bk)
    assert prepared["booking_id"].is_unique and len(prepared) == 8
    assert st_["duplicates_removed"] == 1


# ---- cleaning / features ----------------------------------------------------
def test_cleaning_matches_notebook_describe(raw, bundle):
    c, stats = clean_communications(raw[2], bundle.reference)
    d = c["response_time_hours"].describe()
    assert stats["negative_set_to_median"] == 107                          # cell 14
    assert d["mean"] == pytest.approx(8.376039, abs=1e-6)                  # cell 21
    assert d["min"] == pytest.approx(0.1, abs=1e-6) and d["max"] == pytest.approx(23.548963, abs=1e-6)
    assert d["25%"] == pytest.approx(4.340872, abs=1e-6)
    assert c["response_time_hours"].isna().sum() == 0 and (c["response_time_hours"] >= 0).all()


def test_features_have_five_columns_in_order_and_match_notebook(raw, bundle):
    feats, unscored = app_features(raw, bundle.reference)
    assert len(unscored) == 0 and len(feats) == len(raw[0]) == 3134
    X = model_input(feats)
    assert list(X.columns) == FEATURE_ORDER and not X.isna().any().any()
    nb = notebook_features(raw).set_index("booking_id").loc[feats["booking_id"]]
    for col in FEATURE_ORDER[:1] + ["price_change_score", "response_time_score", "min_response_time"]:
        np.testing.assert_allclose(X[col].to_numpy(), nb[col].to_numpy(), rtol=1e-9, atol=1e-9, err_msg=col)
    assert (X["deposit_policy"].to_numpy() == nb["deposit_policy"].to_numpy()).all()


def test_target_never_a_feature(raw, bundle):
    bk = raw[0].copy(); bk["cancelled"] = "Yes"
    feats, _ = app_features((bk, raw[1], raw[2]), bundle.reference)
    assert "cancelled" not in model_input(feats).columns


def test_subset_batch_gives_same_features_as_full(raw, bundle):
    """Frozen reference means: a small batch must not change a booking's features."""
    full, _ = app_features(raw, bundle.reference)
    ids = raw[0]["booking_id"].iloc[100:140]
    sub_raw = (raw[0][raw[0].booking_id.isin(ids)], raw[1][raw[1].booking_id.isin(ids)],
               raw[2][raw[2].booking_id.isin(ids)])
    sub, _ = app_features(sub_raw, bundle.reference)
    a = full.set_index("booking_id").loc[sub["booking_id"], FEATURE_ORDER[:1] + ["price_change_score", "response_time_score"]]
    b = sub.set_index("booking_id")[FEATURE_ORDER[:1] + ["price_change_score", "response_time_score"]]
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), rtol=1e-9)
    # ...whereas per-batch means (the mistake we avoid) WOULD differ:
    naive = notebook_features(sub_raw).set_index("booking_id")
    assert not np.allclose(naive.loc[b.index, "response_time_score"], b["response_time_score"])


def test_booking_without_communication_is_not_scored_or_imputed(raw, bundle):
    ids = raw[0]["booking_id"].iloc[:5]
    comm = raw[2][~raw[2].booking_id.isin(ids.iloc[:1])]
    feats, unscored = app_features((raw[0].head(5), raw[1], comm), bundle.reference)
    assert list(unscored["booking_id"]) == [ids.iloc[0]] and len(feats) == 4


# ---- prediction -------------------------------------------------------------
def test_pipeline_predictions_equal_direct_saved_model(raw, bundle):
    """KEY TEST: app prediction path == saved model on notebook-engineered features."""
    feats, _ = app_features(raw, bundle.reference)
    app_pred = predict_risk(bundle.model, bundle.threshold, feats)

    nb = notebook_features(raw)
    direct_proba = bundle.model.predict_proba(nb[FEATURE_ORDER])[:, 1]
    direct = pd.Series(direct_proba, index=nb["booking_id"])

    np.testing.assert_allclose(app_pred["cancellation_probability"].to_numpy(),
                               direct.loc[app_pred["booking_id"]].to_numpy(), rtol=0, atol=1e-12)
    expected = np.where(direct.loc[app_pred["booking_id"]].to_numpy() >= 0.28, HIGH_RISK, LOWER_RISK)
    assert (app_pred["risk_category"].to_numpy() == expected).all()


def test_matches_notebook_submission_head(raw, bundle):
    """Notebook cell 108 printed these predictions for the first test bookings."""
    feats, _ = app_features(raw, bundle.reference)
    p = predict_risk(bundle.model, bundle.threshold, feats).set_index("booking_id")
    expected = {"BKG-0022": "Yes", "BKG-0024": "Yes", "BKG-0032": "No", "BKG-0036": "Yes", "BKG-0038": "Yes"}
    for k, v in expected.items():
        assert p.loc[k, "predicted_cancelled"] == v, k


def test_probabilities_ids_and_order_preserved(raw, bundle):
    feats, _ = app_features(raw, bundle.reference)
    p = predict_risk(bundle.model, bundle.threshold, feats)
    assert p["cancellation_probability"].between(0, 1).all()
    assert list(p["booking_id"]) == list(feats["booking_id"])
    assert set(p["booking_id"]) == set(raw[0]["booking_id"])


class _Stub:
    classes_ = np.array([0, 1])
    def __init__(self, probs): self.p = np.array(probs)
    def predict_proba(self, X): return np.c_[1 - self.p, self.p]


def test_threshold_boundary_is_inclusive(raw, bundle):
    feats, _ = app_features(raw, bundle.reference)
    f = feats.head(3)
    out = predict_risk(_Stub([0.2799, 0.28, 0.9]), 0.28, f)
    assert list(out["risk_category"]) == [LOWER_RISK, HIGH_RISK, HIGH_RISK]


def test_unseen_deposit_policy_is_handled(raw, bundle):
    feats, _ = app_features(raw, bundle.reference)
    f = feats.head(20).copy(); f["deposit_policy"] = "Totally New Policy"
    out = predict_risk(bundle.model, bundle.threshold, f)
    assert out["cancellation_probability"].between(0, 1).all() and len(out) == 20


def test_prediction_refuses_nan(raw, bundle):
    feats, _ = app_features(raw, bundle.reference)
    f = feats.head(3).copy(); f.loc[0, "mean_response_time"] = np.nan
    with pytest.raises(ValueError):
        predict_risk(bundle.model, bundle.threshold, f)


# ---- recommendations --------------------------------------------------------
def test_recommendations_logic(raw, bundle):
    feats, _ = app_features(raw, bundle.reference)
    full = rec.add_recommendations(predict_risk(bundle.model, bundle.threshold, feats), feats)
    hi = full[full.risk_category == HIGH_RISK]; lo = full[full.risk_category == LOWER_RISK]
    assert hi["recommended_action"].str.contains("confirm", case=False).all()
    assert lo["recommended_action"].str.contains("Standard communication").all()
    assert not full["recommended_action"].str.contains("prevent|guarantee", case=False).any()
    ds = rec.deposit_summary(full)
    assert ds["bookings"].sum() == len(full)
