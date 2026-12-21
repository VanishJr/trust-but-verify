import streamlit as st

from utils import DIAGNOSE_TITLE, load_data, sidebar_filters

data = load_data()
group = sidebar_filters(data["survey_core"])

st.title(DIAGNOSE_TITLE)
