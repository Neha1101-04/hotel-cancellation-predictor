"""Hotel Booking Risk Management Dashboard - Streamlit entry point.
Run:  streamlit run app.py"""
import streamlit as st

from modules import pages
from modules.config import APP_TITLE
from modules.model_loader import ModelLoadError, load_bundle

st.set_page_config(page_title=APP_TITLE, page_icon="🏨", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1280px;}
h1 {font-weight: 700; letter-spacing: -0.01em;}
[data-testid="stMetricValue"] {font-size: 1.8rem;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.2);}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading model...")
def get_bundle():
    return load_bundle()


try:
    bundle = get_bundle()
except ModelLoadError as exc:
    st.error(f"Could not start the application: {exc}")
    st.stop()

PAGES = {
    "Home / Overview": pages.home,
    "Upload & Analyze": pages.upload,
    "Predictions": pages.predictions,
    "Business Recommendations": pages.recommendations,
    "Management Dashboard": pages.management_dashboard,
}
with st.sidebar:
    st.markdown("### 🏨 Booking Risk")
    choice = st.radio("Navigate", list(PAGES), key="nav", label_visibility="collapsed")
    st.divider()
    st.caption(f"Threshold: **{bundle.threshold:.2f}**")
    st.caption("Risk estimates only - not guarantees.")

PAGES[choice](bundle)
