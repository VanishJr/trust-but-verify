import streamlit as st

from utils import ACT_TITLE, load_data, sidebar_filters

data = load_data()
group = sidebar_filters(data["survey_core"])

st.title(ACT_TITLE)
