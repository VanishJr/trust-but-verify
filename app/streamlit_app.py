"""Trust, but Verify: the dashboard. Single entry point: `make app`.

Runs on every page switch, so the page config and the navigation live here, once. Pages are
ordered like the squiggle: Monitor (what?) -> Diagnose (why?) -> Act (what do developers
keep?) -> Info. The sidebar is kept for the filters, which each page shows through
utils.sidebar_filters().

The pages live in app_pages/, not pages/: Streamlit treats a pages/ folder next to this file
as its older multipage app, and on a freshly started server a direct link to a page then
opened without the top navigation.
"""

import streamlit as st

from utils import ACT_TITLE, DIAGNOSE_TITLE, INFO_TITLE, MONITOR_TITLE

st.set_page_config(page_title="Trust, but Verify", page_icon=":material/fact_check:", layout="wide")

# Page titles are questions; navigation on top keeps the sidebar for the filters
pg = st.navigation(
    {
        "Monitor": [
            st.Page(
                "app_pages/monitor.py",
                title=MONITOR_TITLE,
                icon=":material/monitoring:",
                default=True,
            )
        ],
        "Diagnose": [
            st.Page("app_pages/diagnose.py", title=DIAGNOSE_TITLE, icon=":material/troubleshoot:")
        ],
        "Act": [st.Page("app_pages/act.py", title=ACT_TITLE, icon=":material/construction:")],
        "Info": [st.Page("app_pages/info.py", title=INFO_TITLE, icon=":material/info:")],
    },
    position="top",
)
pg.run()
