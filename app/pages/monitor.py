import streamlit as st

from utils import MONITOR_TITLE, load_data, sidebar_filters

data = load_data()
group = sidebar_filters(data["survey_core"])

st.title(MONITOR_TITLE)
