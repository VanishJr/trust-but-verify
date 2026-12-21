import base64
import json
from pathlib import Path

import numpy as np
import pytest
import streamlit as st
from groups import EMPTY, MID, RENAMED, SMALL, SMALL_COUNTRY
from streamlit.proto.Metric_pb2 import Metric
from streamlit.testing.v1 import AppTest

from trust_but_verify.palette import BLUE, GREY
from utils import (
    ACT_TITLE,
    ALL_DEVELOPERS,
    DIAGNOSE_TITLE,
    EVERYONE,
    FILTERS,
    INFO_TITLE,
    MEASURE_TITLES,
    MEASURES,
    MONITOR_TITLE,
    WIDGET_KEYS,
    YOUR_GROUP,
    Group,
    by_band,
    by_country,
    filter_options,
    in_group,
    latest_year,
    pct,
    pts,
    topic_trend,
    trend,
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


def colour(metric) -> str:
    """The colour Streamlit gives a card's delta and sparkline."""
    return Metric.MetricColor.Name(metric.proto.color)


def charts(at: AppTest) -> list[dict]:
    """Every Plotly chart on the page (all tabs), as figure JSON."""
    return [json.loads(chart.proto.spec) for chart in at.get("plotly_chart")]


def values(array) -> list:
    """A Plotly JSON array as a list (numeric arrays come base64-encoded)."""
    if isinstance(array, dict):
        return np.frombuffer(base64.b64decode(array["bdata"]), dtype=array["dtype"]).tolist()
    return list(array)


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


# --- Monitor ------------------------------------------------------------------


def test_monitor_cards_for_everyone(core, gh_topic_world, gh_economy_quarter):
    at = start("monitor")
    assert not at.exception
    use, fav, dis, pushers = at.metric
    assert use.value == pct(trend(core, "use", {}).iloc[-1]["share"]) and colour(use) == "BLUE"
    assert use.label.endswith(str(latest_year(core, "use")))
    assert fav.delta.startswith("-") and colour(fav) == "ORANGE"
    assert dis.label.endswith(str(latest_year(core, "distrust"))) and colour(dis) == "ORANGE"
    cc = topic_trend(gh_topic_world, gh_economy_quarter, ["claude-code"], per_million=False)
    assert (
        pushers.value == f"{cc['value'].iloc[-1]:,.0f}" and "filters do not apply" in pushers.help
    )


def test_monitor_for_a_group(core):
    at = start("monitor", MID)
    assert at.metric[0].value == pct(trend(core, "use", MID).iloc[-1]["share"])
    over_time = charts(at)[0]
    lines = {trace["name"]: trace["line"]["color"] for trace in over_time["data"]}
    assert lines == {YOUR_GROUP: BLUE, ALL_DEVELOPERS: GREY}
    first, last = trend(core, "use", {})["year"].agg(["min", "max"])
    assert over_time["layout"]["title"]["text"].endswith(f"{first}–{last}")
    bars = {trace["name"]: trace["marker"]["color"] for trace in charts(at)[1]["data"]}
    assert bars[YOUR_GROUP] == BLUE and GREY in bars.values()
    everyone = charts(start("monitor"))[0]
    assert [(t["name"], t["line"]["color"]) for t in everyone["data"]] == [(ALL_DEVELOPERS, BLUE)]


def test_monitor_caption():
    at = start("monitor", {"age_band": "65+"})
    caption = at.main.caption[0].value
    assert caption.startswith("Stack Overflow Developer Survey respondents. Aged 65+ against all")
    # the 2026 questions changed, and the trust question was not asked
    assert "worded the use and attitude questions differently" in caption
    assert "did not ask the trust question" in caption


def test_monitor_cards_compare_with_the_year_before(core, gh_topic_world, gh_economy_quarter):
    at = start("monitor", MID)
    for card, measure in zip(at.metric[:3], MEASURES.values(), strict=True):
        last = latest_year(core, measure)
        shares = trend(core, measure, MID).set_index("year")["share"]
        assert card.label.endswith(f", {last}") and card.value == pct(shares[last])
        assert card.delta == pts(shares[last] - shares[last - 1], str(last - 1))
        assert list(card.proto.chart_data) == pytest.approx(shares.tolist())
    # claude-code: quarters from the first one where the topic is listed
    cc = topic_trend(gh_topic_world, gh_economy_quarter, ["claude-code"], per_million=False)
    listed = cc.loc[cc["value"].gt(0).idxmax() :, "value"]
    assert list(at.metric[3].proto.chart_data) == listed.tolist()


def test_monitor_charts_follow_the_switches(core):
    at = start("monitor", MID)
    for name, measure in MEASURES.items():
        at.segmented_control(key="measure").set_value(name).run(timeout=60)
        over_time, _, world = charts(at)
        lines = {trace["name"]: trace for trace in over_time["data"]}
        assert values(lines[YOUR_GROUP]["y"]) == pytest.approx(trend(core, measure, MID)["share"])
        everyone = trend(core, measure, {})["share"]
        assert values(lines[ALL_DEVELOPERS]["y"]) == pytest.approx(everyone)
        assert lines[YOUR_GROUP]["line"]["width"] > lines[ALL_DEVELOPERS]["line"]["width"]
        assert over_time["layout"]["title"]["text"].startswith(MEASURE_TITLES[measure])
        want = by_country(core, measure, MID)
        z = dict(zip(world["data"][0]["locations"], values(world["data"][0]["z"]), strict=True))
        assert z == pytest.approx(dict(zip(want["iso3"], want["share"], strict=True)))
        for breakdown in ("exp_band", "age_band"):
            at.segmented_control(key="breakdown").set_value(FILTERS[breakdown]).run(timeout=60)
            bars = charts(at)[1]
            want = by_band(core, measure, breakdown, MID)
            got = {
                band: (share, trace["marker"]["color"])
                for trace in bars["data"]
                for band, share in zip(values(trace["y"]), values(trace["x"]), strict=True)
            }
            colours = [BLUE if mine else GREY for mine in want["in_group"]]
            assert {band: colour for band, (_, colour) in got.items()} == dict(
                zip(want["band"], colours, strict=True)
            )
            shares = {band: share for band, (share, _) in got.items()}
            assert shares == pytest.approx(dict(zip(want["band"], want["share"], strict=True)))
            assert bars["layout"]["title"]["text"].endswith(f", {latest_year(core, measure)}")


def test_monitor_names_missing_years():
    at = start("monitor", RENAMED)
    assert not at.exception
    note = " ".join(c.value for c in at.tabs[0].caption)
    assert "2023" in note and "2024" in note and "role name" in note
    # distrust has one year (2025) for this role: a value, but no change and no sparkline
    distrust = at.metric[2]
    assert distrust.value != "—" and not distrust.delta and not list(distrust.proto.chart_data)


def test_monitor_for_a_role_named_only_in_the_last_year():
    at = start("monitor", {"role": "Hardware engineer"})
    at.segmented_control(key="measure").set_value("Distrust").run(timeout=60)
    assert not at.exception
    assert at.metric[2].value == "—" and "did not use the role name" in at.metric[2].help
    assert "did not use the role name" in at.tabs[0].warning[0].value


def test_monitor_survives_an_empty_group():
    for group in (SMALL, EMPTY):
        at = start("monitor", group)
        assert not at.exception
        assert [m.value for m in at.metric[:3]] == ["—"] * 3
        # EMPTY's role is a last-year name, so its distrust card names the rename instead
        assert all("Fewer than" in m.help or "role name" in m.help for m in at.metric[:3])
        # the warning sits in the tab whose chart lost its line
        assert at.tabs[0].warning and at.tabs[2].warning


def test_monitor_for_a_small_country(core):
    # Indonesia is listed (100+ respondents) but has under 100 answers on the 2026 questions
    at = start("monitor", SMALL_COUNTRY)
    assert not at.exception
    use, fav, dis, _ = at.metric
    assert use.value == "—" and fav.value == "—"
    distrust = trend(core, "distrust", SMALL_COUNTRY).set_index("year")["share"]
    assert dis.value == pct(distrust[latest_year(core, "distrust")])


def test_monitor_map_outlines_the_chosen_country():
    at = start("monitor", {"country": "Germany"})
    trace = charts(at)[2]["data"][0]
    widths = dict(zip(trace["locations"], trace["marker"]["line"]["width"], strict=True))
    assert widths.pop("DEU") > max(widths.values())
    assert any("Germany is outlined" in c.value for c in at.tabs[2].caption)


def test_monitor_map_with_few_countries(core):
    # 0-4 years of coding: two countries reach 100 answers on AI use, too few for a colour scale
    at = start("monitor", MID)
    world = charts(at)[2]
    assert world["layout"]["coloraxis"]["showscale"] is False
    want = by_country(core, "use", MID)
    note = at.tabs[2].caption[0].value
    assert all(f"{c} {pct(s)}" in note for c, s in zip(want["country"], want["share"], strict=True))
