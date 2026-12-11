"""Trust, but Verify: dashboard (stub that proves the deployment path)."""

from pathlib import Path

import pandas as pd
import streamlit as st

from trust_but_verify.metrics import use_share

# --- Page configuration and title ---------------------------------------------

st.set_page_config(page_title="Trust, but Verify", page_icon="🔍", layout="wide")
st.title("Trust, but Verify")
st.caption("Source: Stack Overflow Developer Survey 2023–2026 | GitHub Innovation Graph")


# --- Data ---------------------------------------------------------------------
# Streamlit reruns the whole script on every interaction; cache_data reads the file once.


@st.cache_data
def load_core() -> pd.DataFrame:
    path = Path(__file__).resolve().parent.parent / "data" / "processed" / "survey_core.parquet"
    return pd.read_parquet(path)


core = load_core()
ai_use = use_share(core, []).set_index("year")["share"]

# --- Key metrics --------------------------------------------------------------

col1, col2, col3 = st.columns(3)
col1.metric("Survey respondents", f"{len(core):,}")
col2.metric("Use AI tools in 2026", f"{ai_use.loc[2026]:.0%}")
col3.metric("Survey years", "2023–2026")
