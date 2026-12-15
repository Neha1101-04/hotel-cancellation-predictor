"""Headless run of the real Streamlit app with Streamlit's AppTest."""
from streamlit.testing.v1 import AppTest
from modules.config import ROOT

PAGES = ["Home / Overview", "Upload & Analyze", "Predictions", "Business Recommendations", "Management Dashboard"]


def test_full_flow_without_exceptions():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception
    at.radio(key="nav").set_value("Predictions").run()
    assert "No predictions yet" in at.info[0].value          # guarded before data exists
    at.radio(key="nav").set_value("Upload & Analyze").run()
    next(b for b in at.button if "sample" in b.label).click().run()
    next(b for b in at.button if "Clean, merge" in b.label).click().run()
    next(b for b in at.button if "Run cancellation" in b.label).click().run()
    assert not at.exception and any("Predictions generated" in s.value for s in at.success)
    for p in PAGES:
        at.radio(key="nav").set_value(p).run()
        assert not at.exception, (p, at.exception)
    at.radio(key="nav").set_value("Management Dashboard").run()
    labels = [m.label for m in at.metric]
    assert "Total bookings analyzed" in labels and "Flagged as high risk" in labels
