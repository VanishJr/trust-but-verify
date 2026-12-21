from pathlib import Path

from streamlit.testing.v1 import AppTest
from utils import (
    ACT_TITLE,
    DIAGNOSE_TITLE,
    EVERYONE,
    FILTERS,
    INFO_TITLE,
    MONITOR_TITLE,
    Group,
    filter_options,
)

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def start(page: str | None = None, group: Group | None = None) -> AppTest:
    """Run the app, go to a page (default: the first one) and choose a group in the sidebar."""
    at = AppTest.from_file(str(APP)).run(timeout=60)
    if page is not None:
        at.switch_page(f"pages/{page}.py").run(timeout=60)
    for key, value in (group or {}).items():
        at.selectbox(key=key).select(value).run(timeout=60)
    return at


def test_pages_have_question_titles():
    pages = [
        (None, MONITOR_TITLE),
        ("monitor", MONITOR_TITLE),
        ("diagnose", DIAGNOSE_TITLE),
        ("act", ACT_TITLE),
        ("info", INFO_TITLE),
    ]
    for page, title in pages:
        at = start(page)
        assert not at.exception, page
        assert at.title[0].value == title


def test_sidebar_filters(core):
    at = start()
    options = filter_options(core)
    for key, label in FILTERS.items():
        box = at.selectbox(key=key)
        assert box.label == label and box.options == options[key] and box.value == EVERYONE[key]
    latest = core[core["year"] == core["year"].max()]
    caption = at.sidebar.caption[0].value
    assert "All developers" in caption and f"{len(latest):,}" in caption


def test_filters_survive_info_and_back():
    at = start(group={"exp_band": "0-4"})
    at.switch_page("pages/diagnose.py").run(timeout=60)
    assert at.selectbox(key="exp_band").value == "0-4"
    at.switch_page("pages/info.py").run(timeout=60)
    assert len(at.sidebar.selectbox) == 0
    at.switch_page("pages/monitor.py").run(timeout=60)
    assert at.selectbox(key="exp_band").value == "0-4"
    assert at.sidebar.caption[0].value.startswith("0-4 years of coding.")
