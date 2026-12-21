from pathlib import Path

import streamlit as st
from streamlit.testing.v1 import AppTest

from utils import (
    ACT_TITLE,
    DIAGNOSE_TITLE,
    EVERYONE,
    FILTERS,
    INFO_TITLE,
    MONITOR_TITLE,
    WIDGET_KEYS,
    Group,
    filter_options,
    in_group,
)

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def start(page: str | None = None, group: Group | None = None) -> AppTest:
    """Run the app, go to a page (default: the first one) and choose a group in the sidebar."""
    at = AppTest.from_file(str(APP)).run(timeout=60)
    if page is not None:
        at.switch_page(f"pages/{page}.py").run(timeout=60)
    for key, value in (group or {}).items():
        at.selectbox(key=WIDGET_KEYS[key]).select(value).run(timeout=60)
    return at


def test_navigation(monkeypatch):
    # With the pages in pages/, AppTest runs the entry file only on its first run, so the
    # navigation is read from that run through a spy on st.navigation
    seen = {}
    navigation = st.navigation

    def spy(pages, **kwargs):
        seen.update(pages=pages, **kwargs)
        return navigation(pages, **kwargs)

    monkeypatch.setattr(st, "navigation", spy)
    AppTest.from_file(str(APP)).run(timeout=60)
    sections = seen["pages"]
    assert list(sections) == ["Monitor", "Diagnose", "Act", "Info"]
    pages = [page for section in sections.values() for page in section]
    assert [page.title for page in pages] == [MONITOR_TITLE, DIAGNOSE_TITLE, ACT_TITLE, INFO_TITLE]
    # Monitor is the default page (empty url path)
    assert [page.url_path for page in pages] == ["", "diagnose", "act", "info"]
    assert seen["position"] == "top"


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
        box = at.selectbox(key=WIDGET_KEYS[key])
        assert box.label == label and box.options == options[key] and box.value == EVERYONE[key]
    latest = core[core["year"] == core["year"].max()]
    assert at.sidebar.caption[0].value == f"All developers. Respondents in 2026: {len(latest):,}"


def test_sidebar_caption_for_a_group(core):
    group = {"age_band": "25-34", "country": "France"}
    at = start(group=group)
    latest = core[core["year"] == core["year"].max()]
    n = int(in_group(latest, group).sum())
    assert at.sidebar.caption[0].value == f"Aged 25-34; France. Respondents in 2026: {n:,}"


def test_filters_survive_info_and_back():
    at = start(group={"exp_band": "0-4"})
    at.switch_page("pages/diagnose.py").run(timeout=60)
    assert at.selectbox(key=WIDGET_KEYS["exp_band"]).value == "0-4"
    at.switch_page("pages/info.py").run(timeout=60)
    assert len(at.sidebar.selectbox) == 0
    at.switch_page("pages/monitor.py").run(timeout=60)
    assert at.selectbox(key=WIDGET_KEYS["exp_band"]).value == "0-4"
    assert at.sidebar.caption[0].value.startswith("0-4 years of coding. Respondents in 2026:")
