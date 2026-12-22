import ast
import base64
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from groups import EMPTY, MID, RENAMED, SMALL, SMALL_COUNTRY
from streamlit.proto.Metric_pb2 import Metric
from streamlit.testing.v1 import AppTest

from trust_but_verify.metrics import MIN_GROUP
from trust_but_verify.palette import BLUE, GREY, GREY_TEXT
from utils import (
    ACT_TITLE,
    AGENT_MEASURES,
    ALL_DEVELOPERS,
    ALL_LEVELS,
    AVOID_LABELS,
    COUNTS,
    DEFAULT_TOPICS,
    DIAGNOSE_TITLE,
    EVERYONE,
    FILTERS,
    GITHUB_LISTING,
    INFO_TITLE,
    MEASURE_TITLES,
    MEASURES,
    MONITOR_TITLE,
    NOTEBOOK_URL,
    REPO_URL,
    TASK_MEASURES,
    TOP_AGENTS,
    TOPICS,
    TRUST_LEVELS,
    WIDGET_KEYS,
    YOUR_GROUP,
    Group,
    agent_shares,
    avoid_shares,
    by_band,
    by_country,
    filter_options,
    group_ids,
    in_group,
    latest_year,
    pct,
    pts,
    quarter_label,
    series_colours,
    task_shares,
    topic_trend,
    trend,
    verify_shares,
    want_left_empty,
)

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"
GERMANY = {"country": "Germany"}


def start(page: str | None = None, group: Group | None = None) -> AppTest:
    """Run the app, go to a page (default: the first one) and choose a group in the sidebar."""
    at = AppTest.from_file(str(APP)).run(timeout=60)
    if page is not None:
        at.switch_page(f"app_pages/{page}.py").run(timeout=60)
    for key, value in (group or {}).items():
        at.selectbox(key=WIDGET_KEYS[key]).select(value).run(timeout=60)
    return at


def colour(metric) -> str:
    """The colour Streamlit gives a card's delta and sparkline."""
    return Metric.MetricColor.Name(metric.proto.color)


def direction(metric) -> str:
    """The arrow Streamlit draws next to a card's delta."""
    return Metric.MetricDirection.Name(metric.proto.direction)


def charts(at: AppTest) -> list[dict]:
    """Every Plotly chart on the page (all tabs), as figure JSON."""
    return [json.loads(chart.proto.spec) for chart in at.get("plotly_chart")]


def values(array) -> list:
    """A Plotly JSON array as a list (numeric arrays come base64-encoded)."""
    if isinstance(array, dict):
        return np.frombuffer(base64.b64decode(array["bdata"]), dtype=array["dtype"]).tolist()
    return list(array)


def test_navigation(monkeypatch):
    # The navigation is read from the first run through a spy on st.navigation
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


def test_no_pages_folder_next_to_the_entry_file():
    # Streamlit treats a folder named pages/ next to the entry file as its older multipage
    # app: on a freshly started server, a direct link to a page then opened without the top
    # navigation. The pages live in app_pages/.
    assert not (APP.parent / "pages").exists()
    assert sorted(p.name for p in (APP.parent / "app_pages").glob("*.py")) == [
        "act.py",
        "diagnose.py",
        "info.py",
        "monitor.py",
    ]


def test_pages_take_min_group_from_utils():
    # the boundary tests move utils.MIN_GROUP; a page that imports it from the package would
    # keep its texts at the old line
    for path in (APP.parent / "app_pages").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module != "utils":
                assert "MIN_GROUP" not in [alias.name for alias in node.names], path.name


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
    at.switch_page("app_pages/diagnose.py").run(timeout=60)
    assert at.selectbox(key=WIDGET_KEYS["exp_band"]).value == "0-4"
    at.switch_page("app_pages/info.py").run(timeout=60)
    assert len(at.sidebar.selectbox) == 0
    at.switch_page("app_pages/monitor.py").run(timeout=60)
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
    # the comparison sits in the subtitle, as on the other pages
    assert over_time["layout"]["title"]["subtitle"]["text"] == "Your group and all developers"
    assert charts(at)[1]["layout"]["title"]["subtitle"]["text"] == "All developers"
    germany = charts(start("monitor", {**MID, "country": "Germany"}))[1]
    subtitle = germany["layout"]["title"]["subtitle"]["text"]
    assert subtitle == "Developers who match your other filters: Germany"
    world = charts(at)[2]["layout"]["title"]["subtitle"]["text"]
    assert world == "Developers who match your other filters: 0-4 years of coding"
    world = charts(start("monitor", {"country": "Germany"}))[2]["layout"]["title"]["subtitle"]
    assert world["text"] == "All developers"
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


def test_monitor_names_every_band_left_out(core):
    # a band under 100 answers has no bar; the note names every such band, the group's own too
    last = latest_year(core, "use")
    seen = {}
    for name, group, breakdown in [
        ("everyone by age", {}, "age_band"),
        ("Germany by years", GERMANY, "exp_band"),
        ("Germany 0-4 by years", {**GERMANY, **MID}, "exp_band"),
        ("0-4 by age", MID, "age_band"),
    ]:
        at = start("monitor", group)
        at.segmented_control(key="breakdown").set_value(FILTERS[breakdown]).run(timeout=60)
        shown = set(by_band(core, "use", breakdown, group)["band"])
        seen[name] = [str(b) for b in core[breakdown].cat.categories if str(b) not in shown]
        notes = [caption.value for caption in at.tabs[1].caption]
        if seen[name]:
            left_out = ", ".join(seen[name])
            assert notes == [f"No bar for {left_out}: fewer than {MIN_GROUP} answers in {last}."]
        else:
            assert notes == []
    assert seen["everyone by age"] == [] and seen["Germany by years"] == ["0-4"]
    assert seen["0-4 by age"] == ["45-54", "55-64", "65+"]


def test_monitor_for_a_role_whose_capitals_changed(core):
    # "Senior Executive (C-Suite, VP, etc.)" in 2023 and 2024 is the same role
    role = "Senior executive (C-suite, VP, etc.)"
    at = start("monitor", {"role": role})
    assert not at.exception
    rows = core[core["role"].str.casefold().eq(role.casefold()).fillna(False).astype(bool)]
    answered = rows.dropna(subset=["ai_user"]).groupby("year").size()
    years = answered[answered >= MIN_GROUP].index.tolist()
    assert 2023 in years
    lines = {trace["name"]: trace for trace in charts(at)[0]["data"]}
    assert values(lines[YOUR_GROUP]["x"]) == years
    assert not any("role name" in caption.value for caption in at.tabs[0].caption)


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
        # the warning sits in the tab whose chart lost its line, and the subtitle drops the group
        assert at.tabs[0].warning and at.tabs[2].warning
        assert charts(at)[0]["layout"]["title"]["subtitle"]["text"] == "All developers"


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


# --- Diagnose -----------------------------------------------------------------

FEAR = AVOID_LABELS["Concern over losing job skills or training an AI to replace you"]


def share(frame, column, key):
    return frame.set_index(column).loc[key, "share"]


def bars_by_series(chart) -> dict[str, dict[str, float]]:
    """series -> {category: share} of a grouped horizontal bar chart."""
    return {
        trace["name"]: dict(zip(values(trace["y"]), values(trace["x"]), strict=True))
        for trace in chart["data"]
    }


def test_diagnose_cards(data):
    at = start("diagnose")
    assert not at.exception
    # labels break onto a second line in the card
    assert [" ".join(m.label.split()) for m in at.metric] == [
        "Avoid AI mainly for fear of losing skills",
        "Sometimes use AI output as-is",
        "Find implementation less satisfying with AI",
    ]
    assert all(not m.delta for m in at.metric)  # no comparison for everyone
    at = start("diagnose", MID)
    assert [colour(m) for m in at.metric] == ["ORANGE", "ORANGE", "BLUE"]
    cards = [
        (
            share(avoid_shares(data, MID)[0], "answer", FEAR),
            share(avoid_shares(data, {})[0], "answer", FEAR),
        ),
        (
            share(verify_shares(data, MID, None)[0], "step", "Use as-is"),
            share(verify_shares(data, {}, None)[0], "step", "Use as-is"),
        ),
        (
            share(task_shares(data, MID, "less satisfying"), "task", "Implementation"),
            share(task_shares(data, {}, "less satisfying"), "task", "Implementation"),
        ),
    ]
    for card, (mine, everyone) in zip(at.metric, cards, strict=True):
        assert card.value == pct(mine) and card.delta == pts(mine - everyone, "all developers")
    # the other side of the satisfaction question, as the notebook says
    mine, everyone = (
        share(task_shares(data, group, "more satisfying"), "task", "Implementation")
        for group in (MID, {})
    )
    note = f"It improved for {pct(mine)} of your group and {pct(everyone)} of all developers."
    assert note in at.metric[2].help
    # most who ticked "Use as-is" also checked: true for all developers, not every group
    assert "among all developers, most who ticked it" in at.metric[1].help


def test_diagnose_caption():
    caption = start("diagnose", {"age_band": "18-24"}).main.caption[0].value
    assert "asked in 2026 only" in caption and "Aged 18-24 compared with all developers" in caption


def test_diagnose_tabs_follow_the_switches(data):
    at = start("diagnose", MID)
    reasons = charts(at)[0]
    colours = {trace["name"]: trace["marker"]["color"] for trace in reasons["data"]}
    assert colours == {YOUR_GROUP: BLUE, ALL_DEVELOPERS: GREY}
    everyone = avoid_shares(data, {})[0]
    want = {
        YOUR_GROUP: dict(zip(*avoid_shares(data, MID)[0].T.values, strict=True)),
        ALL_DEVELOPERS: dict(zip(*everyone.T.values, strict=True)),
    }
    got = bars_by_series(reasons)
    assert got.keys() == want.keys()
    for series in want:
        assert got[series] == pytest.approx(want[series])
    # largest share of all developers on top (Plotly lists categories from the bottom)
    order = everyone.sort_values("share", ascending=False)["answer"].tolist()
    assert list(reasons["layout"]["yaxis"]["categoryarray"]) == order[::-1]
    # your group's bar on top in each pair (the last trace is drawn on top)
    assert [trace["name"] for trace in reasons["data"]] == [ALL_DEVELOPERS, YOUR_GROUP]
    # the hover gives the number of answers
    n_mine, n_all = avoid_shares(data, MID)[1], avoid_shares(data, {})[1]
    assert [values(t["customdata"])[0][1] for t in reasons["data"]] == [n_all, n_mine]
    assert all(
        "%{x:.1%} (%{customdata[1]:,} answers)" in t["hovertemplate"] for t in reasons["data"]
    )

    box = at.selectbox(key="trust_level")
    assert box.options == [ALL_LEVELS, *TRUST_LEVELS.values()]
    for full, short in [(None, ALL_LEVELS), *((k, v) for k, v in TRUST_LEVELS.items())]:
        at.selectbox(key="trust_level").select(short).run(timeout=60)
        assert not at.exception
        steps = charts(at)[1]
        got = bars_by_series(steps)
        mine, n_mine = verify_shares(data, MID, full)
        everyone, n_all = verify_shares(data, {}, full)
        counts = [values(trace["customdata"])[0][1] for trace in steps["data"]]
        assert counts == ([n_all] if mine.empty else [n_all, n_mine])
        order = everyone.sort_values("share", ascending=False)["step"].tolist()
        assert list(steps["layout"]["yaxis"]["categoryarray"]) == order[::-1]
        subtitle = steps["layout"]["title"]["subtitle"]["text"]
        if full is None:
            assert subtitle == "Your group and all developers"
        else:
            assert subtitle.startswith(f"Developers who {short[:1].lower()}{short[1:]}")
        assert got[ALL_DEVELOPERS] == pytest.approx(dict(zip(*everyone.T.values, strict=True)))
        if mine.empty:
            assert YOUR_GROUP not in got and at.tabs[1].warning
        else:
            assert got[YOUR_GROUP] == pytest.approx(dict(zip(*mine.T.values, strict=True)))

    for name, measure in TASK_MEASURES.items():
        at.segmented_control(key="task_measure").set_value(name).run(timeout=60)
        tasks = charts(at)[2]
        got = bars_by_series(tasks)
        order = task_shares(data, {}, measure).sort_values("share", ascending=False)["task"]
        assert list(tasks["layout"]["yaxis"]["categoryarray"]) == order.tolist()[::-1]
        for series, group in ((YOUR_GROUP, MID), (ALL_DEVELOPERS, {})):
            frame = task_shares(data, group, measure)
            assert got[series] == pytest.approx(
                dict(zip(frame["task"], frame["share"], strict=True))
            )


def test_diagnose_for_everyone():
    at = start("diagnose")
    assert len(charts(at)) == 3
    for chart in charts(at):
        assert [(t["name"], t["marker"]["color"]) for t in chart["data"]] == [
            (ALL_DEVELOPERS, BLUE)
        ]
        subtitle = chart["layout"]["title"]["subtitle"]["text"]
        assert subtitle.endswith("ll developers") and "your group" not in subtitle


def test_diagnose_survives_an_empty_group():
    for group in (SMALL, EMPTY):
        at = start("diagnose", group)
        assert not at.exception and [m.value for m in at.metric] == ["—"] * 3
        assert all("Fewer than" in m.help for m in at.metric)
        assert at.tabs[0].warning and at.tabs[1].warning and at.tabs[2].warning


def test_diagnose_for_a_small_country():
    at = start("diagnose", SMALL_COUNTRY)
    assert not at.exception and at.metric[0].value == "—" and at.tabs[0].warning


def test_diagnose_titles_and_captions(core, data):
    year = int(core["year"].max())
    at = start("diagnose", MID)
    for chart in charts(at):
        assert chart["layout"]["title"]["text"].endswith(f", {year}")
        assert chart["layout"]["title"]["subtitle"]["text"] == "Your group and all developers"
    n_mine, n_all = avoid_shares(data, MID)[1], avoid_shares(data, {})[1]
    assert f"your group {n_mine:,}, all developers {n_all:,}" in at.tabs[0].caption[0].value
    n_mine, n_all = verify_shares(data, MID, None)[1], verify_shares(data, {}, None)[1]
    assert f"your group {n_mine:,}, all developers {n_all:,}" in at.tabs[1].caption[0].value
    # the satisfaction note belongs to Less satisfying only
    assert "improved" not in at.tabs[2].caption[0].value
    at.segmented_control(key="task_measure").set_value("Less satisfying").run(timeout=60)
    note = at.tabs[2].caption[0].value
    assert balance(data, {}, "all developers") in note and balance(data, MID, "your group") in note
    # no filter, one trust level: no comparison in the subtitle
    at = start("diagnose")
    level = list(TRUST_LEVELS.values())[1]
    at.selectbox(key="trust_level").select(level).run(timeout=60)
    subtitle = charts(at)[1]["layout"]["title"]["subtitle"]["text"]
    assert subtitle == f"Developers who {level[:1].lower()}{level[1:]}"


def balance(data, group, name) -> str:
    """The satisfaction note for one group: tasks where more said it improved than decreased,
    and implementation's two shares."""
    more = task_shares(data, group, "more satisfying").set_index("task")["share"]
    less = task_shares(data, group, "less satisfying").set_index("task")["share"]
    task = "Implementation"
    return (
        f"{name}: {(more > less).sum()} of {len(more)} tasks ({task.lower()}: "
        f"{pct(more[task])} against {pct(less[task])})"
    )


def test_diagnose_satisfaction_note_for_a_group(data):
    # Switzerland: 6 of 7 tasks, unlike all developers' 7 of 7
    group = {"country": "Switzerland"}
    at = start("diagnose", group)
    at.segmented_control(key="task_measure").set_value("Less satisfying").run(timeout=60)
    note = at.tabs[2].caption[0].value
    mine, everyone = balance(data, group, "your group"), balance(data, {}, "all developers")
    assert mine.startswith("your group: 6 of 7") and everyone.startswith("all developers: 7 of 7")
    assert mine in note and everyone in note
    # a group without bars gets no figures of its own
    at = start("diagnose", SMALL_COUNTRY)
    at.segmented_control(key="task_measure").set_value("Less satisfying").run(timeout=60)
    assert "your group:" not in at.tabs[2].caption[0].value


def test_diagnose_withheld_group_is_not_in_the_subtitle():
    # Indonesia: under 100 answers on all three questions, so only all developers are drawn
    at = start("diagnose", SMALL_COUNTRY)
    for chart in charts(at):
        assert chart["layout"]["title"]["subtitle"]["text"] == "All developers"
    assert "at this trust level" not in at.tabs[1].warning[0].value


def test_diagnose_names_tasks_left_out():
    # Israel: usefulness of two tasks has under 100 answers
    at = start("diagnose", {"country": "Israel"})
    note = at.tabs[2].caption[0].value
    assert "Architecture exploration" in note and "Communication" in note
    assert "Review" not in note.split("No bar")[-1]


def test_diagnose_card_count_comes_from_its_question(data):
    at = start("diagnose", SMALL_COUNTRY)
    tasks = task_shares(data, SMALL_COUNTRY, "less satisfying", min_n=0).set_index("task")["n"]
    assert at.metric[2].help == f"Fewer than 100 answers ({tasks['Implementation']:,})."


def test_diagnose_card_at_the_100_answer_line(data, monkeypatch):
    import utils

    _, n = avoid_shares(data, SMALL_COUNTRY)
    monkeypatch.setattr(utils, "MIN_GROUP", n)
    assert start("diagnose", SMALL_COUNTRY).metric[0].value != "—"
    monkeypatch.setattr(utils, "MIN_GROUP", n + 1)
    card = start("diagnose", SMALL_COUNTRY).metric[0]
    assert card.value == "—" and card.help == f"Fewer than {n + 1} answers ({n:,})."


def test_diagnose_note_for_one_answer():
    # Indonesia: one respondent at this trust level answered the steps question
    at = start("diagnose", SMALL_COUNTRY)
    level = TRUST_LEVELS["I do not trust it for most work tasks"]
    at.selectbox(key="trust_level").select(level).run(timeout=60)
    note = at.tabs[1].warning[0].value
    assert "has 1 answer at this trust level, fewer than" in note


# --- Act ----------------------------------------------------------------------

AGENT_TITLES = {
    "used": "Share who used each coding agent",
    "kept": "Share of each agent's users who want to keep using it",
}
TOPICS_NOTE = "Public GitHub, world total; the sidebar filters do not apply"
NOTE = f"fewer than {MIN_GROUP} users in your group"


def most_used(data) -> list[str]:
    """The agents all developers used most (the chart's rows, before any extra one)."""
    return agent_shares(data, {})[0].head(TOP_AGENTS)["agent"].tolist()


def ai_agents(data) -> tuple[pd.Series, str, str]:
    """ai-agents pushers by quarter, the last quarter and the same quarter a year before."""
    pushers = topic_trend(
        data["gh_topic_world"], data["gh_economy_quarter"], ["ai-agents"], per_million=False
    ).set_index("period")["value"]
    last = pushers.index[-1]
    return pushers, last, str(pd.Period(last, freq="Q") - 4)


def measure_switch(at: AppTest, measure: str) -> dict:
    """Set the Coding agents switch and return the agents chart."""
    name = next(k for k, v in AGENT_MEASURES.items() if v == measure)
    at.segmented_control(key="agent_measure").set_value(name).run(timeout=60)
    assert not at.exception
    return charts(at)[0]


def test_act_cards_for_everyone(data):
    at = start("act")
    assert not at.exception
    used, kept, pushers = at.metric
    everyone, n_all = agent_shares(data, {})
    top = everyone.iloc[0]
    assert used.label == "Most used coding agent" and used.value == top["agent"] == "Claude Code"
    assert used.delta == f"{pct(top['used'])} used it" and not used.proto.delta_description
    assert f"among the {n_all:,} who answered the question" in used.help
    best = everyone.loc[everyone["kept"].idxmax()]
    assert kept.label == f"Kept best (agents with {MIN_GROUP}+ users)"
    assert kept.value == best["agent"] and kept.delta == f"{pct(best['kept'])} want to keep it"
    assert kept.help.startswith("The agent whose users most often also want to use it")
    assert not kept.proto.delta_description and "All:" not in used.help + kept.help
    # the agent cards are neutral: grey, no arrow
    assert [(colour(m), direction(m)) for m in (used, kept)] == [("GRAY", "NONE")] * 2


def test_act_github_card(data):
    at = start("act")
    pushers = at.metric[2]
    series, last, before = ai_agents(data)
    assert pushers.label == f"ai-agents, {quarter_label(last)}"
    assert pushers.value == f"{series[last]:,.0f}"
    assert pushers.delta == f"×{series[last] / series[before]:.0f} vs {quarter_label(before)}"
    # all of GitHub is context, not your group: grey, as Monitor's claude-code card
    assert (colour(pushers), direction(pushers)) == ("GRAY", "NONE")
    assert pushers.proto.delta_description == "not filtered"
    # the small chart: pushers by quarter from the first quarter the topic is listed
    listed = series.loc[series.gt(0).idxmax() :]
    assert list(pushers.proto.chart_data) == listed.tolist()
    assert "filters do not apply" in pushers.help and "lower bound" in pushers.help
    # GitHub itself grew in the same year
    pushes = data["gh_economy_quarter"].groupby("period")["git_pushes"].sum() / 1e6
    rates = topic_trend(
        data["gh_topic_world"], data["gh_economy_quarter"], ["ai-agents"], per_million=True
    ).set_index("period")["value"]
    assert (
        f"World git pushes grew from {pushes[before]:,.0f} to {pushes[last]:,.0f} million in the "
        f"same year; per million git pushes the rise is ×{rates[last] / rates[before]:.0f}."
    ) in pushers.help
    # the filters do not change it
    assert start("act", MID).metric[2].value == pushers.value


def test_act_cards_for_a_group(data):
    everyone, _ = agent_shares(data, {})
    shares = everyone.set_index("agent")
    leader = everyone.iloc[0]
    # 0-4 years: Copilot most used, Claude Code kept best; Germany: Open Code kept best, so its
    # all-developers share (45%) differs from all developers' best (46%)
    for group, most, keeper in (
        (MID, "GitHub Copilot", "Claude Code"),
        (GERMANY, None, "Open Code"),
    ):
        at = start("act", group)
        used, kept, _ = at.metric
        mine, n = agent_shares(data, group)
        top = mine.iloc[0]
        assert used.value == top["agent"] and most in (None, top["agent"])
        assert used.delta == f"{pct(top['used'])} used it"
        # the same agent's share among all developers; all developers' own leader in the help
        assert used.proto.delta_description == f"all: {pct(shares.loc[top['agent'], 'used'])}"
        assert f"among the {n:,} in your group who answered" in used.help
        assert f"who used {leader['agent']} most ({pct(leader['used'])})" in used.help
        best = mine.loc[mine["kept"].idxmax()]
        assert kept.value == best["agent"] == keeper
        assert kept.delta == f"{pct(best['kept'])} want to keep it"
        assert kept.proto.delta_description == f"all: {pct(shares.loc[keeper, 'kept'])}"
        assert all("All: the same share among all developers" in m.help for m in (used, kept))
        assert f"at least {MIN_GROUP} users in your group" in kept.help
        assert [(colour(m), direction(m)) for m in (used, kept)] == [("GRAY", "NONE")] * 2
    assert pct(shares.loc["Open Code", "kept"]) != pct(everyone["kept"].max())


def test_act_cards_name_the_runner_up(data):
    # a near tie must not read as a clear winner (Germany: 678 users against 676)
    for group in ({}, GERMANY, MID):
        mine, _ = agent_shares(data, group)
        used, kept = start("act", group).metric[:2]
        top, nxt = mine.iloc[0], mine.iloc[1]
        assert used.value == top["agent"]
        assert (
            f"{top['agent']}: {top['users']:,} users. Next: {nxt['agent']}, "
            f"{nxt['users']:,} users ({pct(nxt['used'])})."
        ) in used.help
        keepers = mine.dropna(subset=["kept"]).sort_values("kept", ascending=False, kind="stable")
        best, second = keepers.iloc[0], keepers.iloc[1]
        assert kept.value == best["agent"]
        assert (
            f"{best['agent']}: {pct(best['kept'])} of {best['users']:,} users. Next: "
            f"{second['agent']}, {pct(second['kept'])} of {second['users']:,} users."
        ) in kept.help
    mine, _ = agent_shares(data, GERMANY)
    assert mine["users"].iloc[0] - mine["users"].iloc[1] == 2


def test_act_caption():
    caption = start("act", {"age_band": "18-24"}).main.caption[0].value
    assert caption.startswith("Stack Overflow Developer Survey 2026 respondents")
    assert "Aged 18-24 compared with all developers" in caption
    assert "GitHub Innovation Graph" in caption and "not filtered" in caption
    assert "All developers." in start("act").main.caption[0].value


def test_coding_agents_chart_follows_the_switch(data):
    at = start("act", MID)
    assert at.segmented_control(key="agent_measure").value == "Want to keep using"
    rows = most_used(data)
    everyone, n_all = agent_shares(data, {})
    everyone = everyone[everyone["agent"].isin(rows)]
    mine, n_mine = agent_shares(data, MID)
    mine = mine[mine["agent"].isin(rows)]
    # no kept share for agents under 100 users in the group
    missing = sorted(mine.loc[mine["kept"].isna(), "agent"])
    assert missing == ["JetBrains AI", "Warp", "Windsurf"]
    for measure in AGENT_MEASURES.values():
        bars = measure_switch(at, measure)
        layout = bars["layout"]
        assert layout["title"]["text"] == f"{AGENT_TITLES[measure]}, 2026"
        assert layout["title"]["subtitle"]["text"] == "Your group and all developers"
        # the most used agents, the largest share of all developers on top
        order = everyone.sort_values(measure, ascending=False)["agent"].tolist()
        assert list(layout["yaxis"]["categoryarray"]) == order[::-1]
        # your group's bar on top in each pair, blue; all developers grey
        assert [(t["name"], t["marker"]["color"]) for t in bars["data"]] == [
            (ALL_DEVELOPERS, GREY),
            (YOUR_GROUP, BLUE),
        ]
        got = bars_by_series(bars)
        want = dict(zip(everyone["agent"], everyone[measure], strict=True))
        assert got[ALL_DEVELOPERS] == pytest.approx(want)
        drawn = mine.dropna(subset=[measure])
        assert got[YOUR_GROUP] == pytest.approx(
            dict(zip(drawn["agent"], drawn[measure], strict=True))
        )
        # the hover gives the agent's users and how many answered
        hover = {t["name"]: values(t["customdata"]) for t in bars["data"]}
        assert {r[1] for r in hover[YOUR_GROUP]} == set(drawn["users"])
        assert {r[2] for r in hover[YOUR_GROUP]} == {n_mine}
        assert {r[2] for r in hover[ALL_DEVELOPERS]} == {n_all}
        assert layout["showlegend"] is True and not at.tabs[0].warning
        caption = at.tabs[0].caption[0].value
        assert f"The {TOP_AGENTS} agents all developers used most." in caption
        notes = {a["y"]: a for a in layout.get("annotations", [])}
        if measure == "used":
            # a used share needs 100 answers in the group, not 100 users of the agent
            assert len(drawn) == TOP_AGENTS and not notes
            assert f"(your group {n_mine:,}, all developers {n_all:,})" in caption
            assert "%{customdata[2]:,} who answered" in bars["data"][0]["hovertemplate"]
            assert "users of the agent" not in caption
        else:
            # a note in the place of each missing bar, in the upper half of the pair
            assert sorted(notes) == missing
            assert {a["text"] for a in notes.values()} == {NOTE}
            assert all(a["yshift"] > 0 for a in notes.values())
            left = f"{pct(want_left_empty(data, MID))} of your group and "
            left += f"{pct(want_left_empty(data, {}))} of all developers"
            assert left in caption and "lower bounds" in caption
            assert f"needs at least {MIN_GROUP} users of the agent in it" in caption
            assert "%{customdata[1]:,} users" in bars["data"][0]["hovertemplate"]


def test_kept_caption_gives_each_groups_empty_answers(data):
    # France left the want-to-use question empty more often than all developers (43% and 39%)
    group = {"country": "France"}
    mine, everyone = pct(want_left_empty(data, group)), pct(want_left_empty(data, {}))
    assert mine != everyone
    caption = start("act", group).tabs[0].caption[0].value
    assert f"{mine} of your group and {everyone} of all developers" in caption


def test_kept_best_agent_joins_the_chart(data):
    # United States: Pi is kept best (114 users) but is not among the 10 most used
    group = {"country": "United States of America"}
    at = start("act", group)
    assert at.metric[1].value == "Pi" and "Pi" not in most_used(data)
    for measure in AGENT_MEASURES.values():
        bars = measure_switch(at, measure)
        assert sorted(bars["layout"]["yaxis"]["categoryarray"]) == sorted([*most_used(data), "Pi"])
        assert "Pi" in bars_by_series(bars)[YOUR_GROUP]
        caption = at.tabs[0].caption[0].value
        assert (
            f"The {TOP_AGENTS} agents all developers used most, and Pi, kept best in your group."
            in caption
        )
    # no extra row when the kept-best agent is already there
    at = start("act", MID)
    assert len(charts(at)[0]["layout"]["yaxis"]["categoryarray"]) == TOP_AGENTS
    assert "kept best in your group" not in at.tabs[0].caption[0].value


def test_coding_agents_for_everyone(data):
    at = start("act")
    for measure in AGENT_MEASURES.values():
        bars = measure_switch(at, measure)
        assert [(t["name"], t["marker"]["color"]) for t in bars["data"]] == [(ALL_DEVELOPERS, BLUE)]
        assert bars["layout"]["title"]["subtitle"]["text"] == "All developers"
        assert not bars["layout"].get("annotations") and bars["layout"]["showlegend"] is False
        assert len(bars["layout"]["yaxis"]["categoryarray"]) == TOP_AGENTS
        caption = at.tabs[0].caption[0].value
        assert "your group" not in caption and "all developers who" not in caption
        if measure == "used":
            assert f"({agent_shares(data, {})[1]:,})" in caption
        else:
            assert f"({pct(want_left_empty(data, {}))} of those who answered" in caption


def test_act_survives_an_empty_group(data):
    _, n_all = agent_shares(data, {})
    for group in (SMALL, EMPTY):
        at = start("act", group)
        assert not at.exception
        n = agent_shares(data, group)[1]
        assert [m.value for m in at.metric[:2]] == ["—", "—"]
        assert all(m.help == f"Fewer than {MIN_GROUP} answers ({n:,})." for m in at.metric[:2])
        assert not at.metric[0].delta and at.metric[2].value != "—"
        for measure in AGENT_MEASURES.values():
            bars = measure_switch(at, measure)
            # the warning sits in the agents tab; the subtitle drops the group
            assert at.tabs[0].warning and not at.tabs[1].warning
            warning = at.tabs[0].warning[0].value
            assert f"{n:,} answered the question, fewer than {MIN_GROUP}" in warning
            assert [t["name"] for t in bars["data"]] == [ALL_DEVELOPERS]
            assert bars["layout"]["title"]["subtitle"]["text"] == "All developers"
            # the caption names all developers' figures as theirs
            caption = at.tabs[0].caption[0].value
            assert "your group" not in caption and "—" not in caption
            if measure == "used":
                assert f"(all developers {n_all:,})" in caption
            else:
                assert (
                    f"({pct(want_left_empty(data, {}))} of all developers who answered" in caption
                )


def test_act_for_a_small_country(data):
    # Indonesia: listed, but only 51 answered the agents question
    at = start("act", SMALL_COUNTRY)
    assert not at.exception
    _, n = agent_shares(data, SMALL_COUNTRY)
    assert at.metric[0].value == "—" and at.metric[1].value == "—"
    assert at.metric[0].help == f"Fewer than {MIN_GROUP} answers ({n:,})."
    warning = at.tabs[0].warning[0].value
    assert f"{n:,} answered the question, fewer than {MIN_GROUP}" in warning
    assert at.metric[2].value != "—"


def test_act_when_no_agent_reaches_100_users(data):
    # Denmark: 102 answered the agents question, but no agent has 100 users there
    group = {"country": "Denmark"}
    at = start("act", group)
    assert not at.exception
    mine, n = agent_shares(data, group)
    assert n >= MIN_GROUP
    # enough answers for the used shares, too few users of any agent for a kept share
    assert at.metric[0].value == mine.iloc[0]["agent"] and at.metric[1].value == "—"
    want = f"No agent has at least {MIN_GROUP} users in your group ({n:,} answered the question)."
    assert at.metric[1].help == want
    used = measure_switch(at, "used")
    assert not at.tabs[0].warning
    assert used["layout"]["title"]["subtitle"]["text"] == "Your group and all developers"
    assert len(bars_by_series(used)[YOUR_GROUP]) == TOP_AGENTS
    kept = measure_switch(at, "kept")
    warning = at.tabs[0].warning[0].value
    assert f"no agent has at least {MIN_GROUP} users in your group ({n:,} answered" in warning
    assert [t["name"] for t in kept["data"]] == [ALL_DEVELOPERS]


def test_act_at_the_100_lines(data, monkeypatch):
    # move the line to real counts: shown at the count, hidden one above it
    import utils

    # answers: Indonesia, 51 answered the question
    _, n = agent_shares(data, SMALL_COUNTRY)
    monkeypatch.setattr(utils, "MIN_GROUP", n)
    assert start("act", SMALL_COUNTRY).metric[0].value != "—"
    monkeypatch.setattr(utils, "MIN_GROUP", n + 1)
    card = start("act", SMALL_COUNTRY).metric[0]
    assert card.value == "—" and card.help == f"Fewer than {n + 1} answers ({n:,})."
    # Denmark: at its own 102 answers the used card shows, and the kept card says no agent
    # has that many users (not too few answers)
    group = {"country": "Denmark"}
    _, n = agent_shares(data, group)
    monkeypatch.setattr(utils, "MIN_GROUP", n)
    used, kept, _ = start("act", group).metric
    assert used.value != "—" and kept.help.startswith("No agent has at least")
    # users: Denmark's most used agent has 71 users
    top = agent_shares(data, group)[0].iloc[0]
    monkeypatch.setattr(utils, "MIN_GROUP", int(top["users"]))
    assert start("act", group).metric[1].value == top["agent"]
    monkeypatch.setattr(utils, "MIN_GROUP", int(top["users"]) + 1)
    card = start("act", group).metric[1]
    assert card.value == "—" and card.help.startswith("No agent has at least")
    # JetBrains AI has 98 users in 0-4 years of coding: a kept bar at 98, a note at 99
    for line, shown in ((98, True), (99, False)):
        monkeypatch.setattr(utils, "MIN_GROUP", line)
        bars = charts(start("act", MID))[0]
        assert ("JetBrains AI" in bars_by_series(bars)[YOUR_GROUP]) is shown
        notes = [a["y"] for a in bars["layout"].get("annotations", [])]
        assert ("JetBrains AI" in notes) is not shown


def topics_from(data, per_million: bool) -> pd.DataFrame:
    """The topic lines the chart should draw: from the start of the year before the first
    topic is listed (2022 Q1, as the notebook)."""
    lines = topic_trend(data["gh_topic_world"], data["gh_economy_quarter"], TOPICS, per_million)
    return lines[lines["period"] >= "2022Q1"]


def test_topics_chart_follows_the_switches(data):
    at = start("act")
    assert at.multiselect(key="topics").value == DEFAULT_TOPICS
    for name, per_million in COUNTS.items():
        at.segmented_control(key="count").set_value(name).run(timeout=60)
        lines = charts(at)[1]
        want = topics_from(data, per_million)
        # nothing is listed before 2023
        assert want.loc[want["period"] < "2023Q1", "value"].eq(0).all()
        got = {t["name"]: values(t["y"]) for t in lines["data"]}
        assert set(got) == set(TOPICS)
        for topic in TOPICS:
            assert got[topic] == pytest.approx(want.loc[want["topic"] == topic, "value"].tolist())
        x = values(lines["data"][0]["x"])
        assert x[0].startswith("2022-01-01") and x[-1].startswith("2026-04-01")
        # the axis ends with the data, not where the end labels would need room
        left, right = lines["layout"]["xaxis"]["range"]
        assert left.startswith("2022-01-01") and right.startswith("2026-04-01")
        colours = {t["name"]: t["line"]["color"] for t in lines["data"]}
        assert colours == {t: BLUE if t in DEFAULT_TOPICS else GREY for t in TOPICS}
        widths = {t["name"]: t["line"]["width"] for t in lines["data"]}
        others = [t for t in TOPICS if t not in DEFAULT_TOPICS]
        assert min(widths[t] for t in DEFAULT_TOPICS) > max(widths[t] for t in others)
        # the chosen lines are drawn last, on top
        assert {t["name"] for t in lines["data"][-len(DEFAULT_TOPICS) :]} == set(DEFAULT_TOPICS)
        title = lines["layout"]["title"]["text"]
        assert title.endswith("by quarter, 2022 Q1–2026 Q2")
        assert ("per million git pushes" in title) is per_million
        assert lines["layout"]["title"]["subtitle"]["text"] == TOPICS_NOTE
        # an end label for every topic: blue for the chosen ones, grey text for the others
        labels = {a["text"]: a["font"]["color"] for a in lines["layout"]["annotations"]}
        assert labels == {t: BLUE if t in DEFAULT_TOPICS else GREY_TEXT for t in TOPICS}
        hover = lines["data"][0]["hovertemplate"]
        assert ("%{y:,.1f}" if per_million else "%{y:,.0f}") in hover
    caption = at.tabs[1].caption[0].value
    assert "lower bounds" in caption and "not filtered" in caption.lower()
    # GitHub's own growth: world git pushes a year before and in the last quarter
    pushes = data["gh_economy_quarter"].groupby("period")["git_pushes"].sum() / 1e6
    _, last, before = ai_agents(data)
    assert (
        f"from {pushes[before]:,.0f} million in {quarter_label(before)} to "
        f"{pushes[last]:,.0f} million in {quarter_label(last)}"
    ) in caption


def test_topics_are_not_filtered():
    everyone, mine = charts(start("act"))[1], charts(start("act", MID))[1]
    assert [values(t["y"]) for t in mine["data"]] == [values(t["y"]) for t in everyone["data"]]


def test_topics_with_other_choices():
    at = start("act")
    at.multiselect(key="topics").set_value(["llm"]).run(timeout=60)
    lines = charts(at)[1]
    assert {t["name"]: t["line"]["color"] for t in lines["data"]} == {
        t: BLUE if t == "llm" else GREY for t in TOPICS
    }
    assert lines["data"][-1]["name"] == "llm"


def test_topics_with_none_chosen():
    at = start("act")
    at.multiselect(key="topics").set_value([]).run(timeout=60)
    assert not at.exception
    lines = charts(at)[1]
    assert {t["line"]["color"] for t in lines["data"]} == {GREY}
    assert {a["font"]["color"] for a in lines["layout"]["annotations"]} == {GREY_TEXT}


def test_topic_labels_keep_apart():
    # five lines can end close together: their labels are moved apart, never down
    at = start("act")
    at.multiselect(key="topics").set_value(TOPICS).run(timeout=60)
    for name in COUNTS:
        at.segmented_control(key="count").set_value(name).run(timeout=60)
        chart = charts(at)[1]
        layout = chart["layout"]
        low, high = layout["yaxis"]["range"]
        plot = layout["height"] - layout["margin"]["t"] - layout["margin"]["b"]
        ends = {t["name"]: values(t["y"])[-1] for t in chart["data"]}
        labels = {a["text"]: a["y"] for a in layout["annotations"]}
        assert all(labels[t] >= ends[t] - 1e-9 for t in TOPICS)
        gaps = np.diff(sorted(labels.values())) * plot / (high - low)
        assert gaps.min() >= 14
        assert max(labels.values()) <= high


# --- Info ---------------------------------------------------------------------

README = (ROOT / "data" / "README.md").read_text()
LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
# the only kinds of element Info shows: text
TEXT_ELEMENTS = {"title", "subheader", "markdown", "caption"}


def walk(node):
    """A block and everything under it, in page order."""
    yield node
    for child in getattr(node, "children", {}).values():
        yield from walk(child)


def page_text(at: AppTest) -> str:
    """All text on the page (outside the sidebar), one element per line."""
    return "\n".join(n.value for n in walk(at.main) if not hasattr(n, "children"))


def act_topics_start() -> str:
    """The first quarter the GitHub topics chart on Act draws, as a label ("2022 Q1")."""
    first = values(charts(start("act"))[1]["data"][0]["x"])[0]
    return quarter_label(str(pd.Period(first[:10], freq="Q")))


def test_info_has_no_cards_tabs_or_filters():
    at = start("info")
    assert not at.exception
    leaves = [n for n in walk(at.main) if not hasattr(n, "children")]
    assert {n.type for n in leaves} == TEXT_ELEMENTS
    assert [s.value for s in at.subheader] == [
        "How to read the dashboard",
        "Definitions",
        "What the numbers do not say",
        "More",
    ]
    assert not at.metric and not at.tabs and not at.get("plotly_chart")
    assert not at.selectbox and not at.multiselect and not at.segmented_control
    # no filters, so no sidebar at all
    assert not dict(at.sidebar.children)
    # the two sources side by side, each in a box with a border, the boxes of the same height
    boxes = [column.children[0] for column in at.columns]
    assert len(boxes) == 2 and all(box.proto.flex_container.border for box in boxes)
    assert all(box.proto.height_config.use_stretch for box in boxes)
    # no other blocks: no expander, popover or third box
    blocks = [n.type for n in walk(at.main) if hasattr(n, "children")]
    assert blocks == [
        "main",
        "flex_container",
        "column",
        "flex_container",
        "column",
        "flex_container",
    ]
    bordered = [
        n for n in walk(at.main) if n.type == "flex_container" and n.proto.flex_container.border
    ]
    assert len(bordered) == 2


def test_info_is_the_same_for_every_group():
    at = start(group=MID)
    at.switch_page("app_pages/info.py").run(timeout=60)
    assert not at.exception and page_text(at) == page_text(start("info"))


def test_info_sources(core, data):
    text = page_text(start("info"))
    per_year = core.groupby("year").size()
    first, last = per_year.index.min(), per_year.index.max()
    # the respondents add up to the table sizes data/README.md gives
    assert f"| `survey_core.parquet` | {per_year.sum():,} |" in README
    assert per_year[last] == len(data["survey_2026"])
    assert f"**Stack Overflow Developer Survey, {first}–{last}**" in text
    assert (
        "What developers say: AI use, attitude to AI, trust in AI output, reasons to avoid AI, "
        "checking AI output, usefulness and satisfaction by task, and coding agents."
    ) in text
    listed = " · ".join(f"{n:,} ({year})" for year, n in per_year.items())
    assert f"Respondents: {listed}." in text
    periods = sorted(data["gh_topic_world"]["period"].unique())
    assert periods == sorted(data["gh_economy_quarter"]["period"].unique())
    span = f"{quarter_label(periods[0])}–{quarter_label(periods[-1])}"
    assert f"**GitHub Innovation Graph, {span}**" in text
    assert (
        "Public activity only. GitHub lists a topic for an economy (a country or region) and "
        f"quarter only when it has more than {GITHUB_LISTING} pushers, so the totals are lower "
        "bounds."
    ) in text
    # the topics chart starts later than the data, as Act draws it
    assert periods[0] < "2022Q1"
    assert (
        f"The topics chart on Act starts in {act_topics_start()}, a year before the first of its "
        "topics is listed."
    ) in text


def test_github_listing_is_the_readme_threshold():
    # data/README.md, "Innovation Graph threshold"
    assert f"only when it has more than {GITHUB_LISTING} pushers" in README


def test_info_licences_attribution_and_links():
    at = start("info")
    text = page_text(at)
    attribution = re.search(r'Attribution: "([^"]+)"', README).group(1)
    licences = dict(LINK.findall(README))
    odbl, cc0 = licences["Open Database License (ODbL) 1.0"], licences["CC0 1.0"]
    assert f"Attribution: {attribution} Licence: [ODbL 1.0]({odbl})." in text
    assert f"Licence: [CC0 1.0]({cc0})." in text
    # the licence lines in normal text, not small grey captions, so they read well
    leaves = [n for n in walk(at.main) if not hasattr(n, "children")]
    licence_lines = [n.type for n in leaves if n.value.startswith(("Attribution:", "Licence:"))]
    assert licence_lines == ["markdown", "markdown"]
    assert set(LINK.findall(text)) == {
        ("ODbL 1.0", odbl),
        ("CC0 1.0", cc0),
        ("Full analysis (notebook)", NOTEBOOK_URL),
        ("Source code and data", REPO_URL),
    }
    assert NOTEBOOK_URL == f"{REPO_URL}/blob/main/notebooks/analysis.ipynb"
    assert (ROOT / "notebooks" / "analysis.ipynb").is_file()
    remote = subprocess.run(
        ["git", "remote", "get-url", "origin"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    if remote.startswith("https://github.com/"):  # not in a clone of a local folder
        assert REPO_URL == remote.removesuffix(".git")
    # the byline: the author's name, once
    assert at.caption[0].value == (
        "Two public sources, pinned snapshots. Analysis and dashboard by Ivan Logutov."
    )
    assert text.count("Ivan Logutov") == 1


def test_info_colour_words():
    text = page_text(start("info"))
    # Streamlit's named colours, set to the palette by the theme
    # (test_theme_colours_match_palette)
    assert (
        "- :blue[**Blue**] is your group: the developers who match the filters in the sidebar, "
        "or all developers when no filter is set. On the GitHub topics chart, blue marks the "
        "topics you choose."
    ) in text
    assert (
        "- :gray[**Grey**] is all developers, shown for comparison, or context such as the other "
        "bands, the other topics and the GitHub cards."
    ) in text
    assert (
        "- :orange[**Orange**] marks what needs attention. On Monitor it is a change the worrying "
        "way, for example distrust going up. On Diagnose it is a share above all developers. The "
        "other way is blue."
    ) in text
    assert set(re.findall(r":(\w+)\[", text)) == {"blue", "gray", "orange"}
    # as the pages draw them
    assert series_colours({}) == {ALL_DEVELOPERS: BLUE}
    assert series_colours(MID) == {YOUR_GROUP: BLUE, ALL_DEVELOPERS: GREY}


def test_info_names_the_unfiltered_github_cards():
    text = page_text(start("info"))
    for page in ("Monitor", "Act"):
        card = start(page.lower()).metric[-1]
        # the grey GitHub card, the same with a filter set
        assert colour(card) == "GRAY"
        assert start(page.lower(), MID).metric[-1].value == card.value
        topic = card.label.split(",")[0]
        assert f"{topic} card on {page}" in text
    assert (
        "The claude-code card on Monitor, the ai-agents card on Act and the GitHub topics chart "
        "show all of public GitHub. The filters do not apply to them."
    ) in text


def test_info_rules_follow_the_pages(core, monkeypatch):
    import utils

    text = page_text(start("info"))
    assert (
        f"A share is shown only when at least {MIN_GROUP} people in the group answered the "
        f"question. On Act, the share who want to keep an agent also needs at least {MIN_GROUP} "
        "users of that agent in the group."
    ) in text
    last = core["year"].max()
    assert (
        "The filters work on Monitor, Diagnose and Act. Your choice stays when you switch pages. "
        f"The role and country lists have the roles and countries with at least {MIN_GROUP} "
        f"respondents in {last}."
    ) in text
    assert (
        f"The chart shows the {TOP_AGENTS} agents all developers used most, and the agent your "
        "group keeps best, if it is not among them."
    ) in text
    assert (
        "**Favourable**: favourable or very favourable toward using AI tools, among AI users (in "
        f"{last}: somewhat or very favourable)."
    ) in text
    # distrust: the years that asked the question; the last survey did not
    asked = core.loc[core["distrust"].notna(), "year"]
    assert asked.max() < last
    assert (
        f"It is only available for {asked.min()}–{asked.max()}, because the {last} survey did not "
        "ask this question. It asked a different trust question, which Diagnose uses."
    ) in text
    assert (
        f"The {last} survey worded the use and attitude questions differently, so part of the "
        f"change from {last - 1} to {last} may come from the new wording."
    ) in text
    assert (
        "An empty answer to the question about the next six months counts as not keeping an "
        "agent, so the shares who want to keep an agent are lower bounds."
    ) in text
    assert "They are not a random sample of all developers." in text
    assert "They do not show what causes what." in text
    # the GitHub card and chart on Act do show change over time
    assert (
        f"Diagnose and the coding agents on Act use one survey year ({last}), so they show no "
        "change over time."
    ) in text
    # the line follows MIN_GROUP where the boundary tests move it
    monkeypatch.setattr(utils, "MIN_GROUP", MIN_GROUP // 2)
    moved = page_text(start("info"))
    assert f"at least {MIN_GROUP // 2} people" in moved
    assert f"at least {MIN_GROUP // 2} users" in moved
    assert f"at least {MIN_GROUP // 2} respondents" in moved
    # the GitHub threshold is GitHub's own, not the dashboard's line
    assert f"more than {GITHUB_LISTING} pushers" in moved


def test_every_number_on_info_comes_from_data(core, data):
    text = page_text(start("info"))
    per_year = core.groupby("year").size()
    first, last = per_year.index.min(), per_year.index.max()
    periods = sorted(data["gh_topic_world"]["period"].unique())
    asked = core.loc[core["distrust"].notna(), "year"]
    # each number on the page, in the phrase that gives it
    phrases = [
        f"Stack Overflow Developer Survey, {first}–{last}",
        "Respondents: " + " · ".join(f"{n:,} ({year})" for year, n in per_year.items()),
        f"GitHub Innovation Graph, {quarter_label(periods[0])}–{quarter_label(periods[-1])}",
        f"more than {GITHUB_LISTING} pushers",
        f"starts in {act_topics_start()}",
        f"at least {MIN_GROUP} people",
        f"at least {MIN_GROUP} users",
        f"at least {MIN_GROUP} respondents in {last}",
        f"the {TOP_AGENTS} agents",
        f"available for {asked.min()}–{asked.max()}, because the {last} survey",
        f"(in {last}: somewhat",
        f"The {last} survey worded",
        f"from {last - 1} to {last}",
        f"one survey year ({last})",
    ]
    rest = text
    for phrase in phrases:
        assert phrase in rest, phrase
        rest = rest.replace(phrase, " ")
    # link targets and licence names are labels, not numbers (as scripts/verify_notebook.py)
    rest = re.sub(r"\]\([^)]*\)", "]", rest)
    rest = re.sub(r"ODbL 1\.0|CC0 1\.0", " ", rest)
    assert re.findall(r".{0,30}\d.{0,30}", rest) == []


def test_info_agent_rules_match_act(data, core):
    # Info's account of Act's coding-agents chart, checked on the chart with plain pandas
    multi = data["survey_2026_multi"]
    used = multi[multi["question"] == "agents_used"]
    users = used["option"].astype(str).value_counts()
    assert users.iloc[TOP_AGENTS - 1] > users.iloc[TOP_AGENTS]  # no tie at the edge
    top = set(users.index[:TOP_AGENTS])
    chart = charts(start("act"))[0]  # Want to keep using, all developers
    assert set(chart["layout"]["yaxis"]["categoryarray"]) == top
    # kept: of each agent's users, the share who also chose it for the next six months; those
    # who left that question empty stay in the base, so the shares are lower bounds
    admired = multi[multi["question"] == "agents_admired"]["option"].astype(str).value_counts()
    bars = chart["data"][0]
    kept = dict(zip(bars["y"], values(bars["x"]), strict=True))
    assert kept == pytest.approx({agent: admired.get(agent, 0) / users[agent] for agent in top})
    wanted = set(multi.loc[multi["question"] == "agents_want", "response_id"])
    assert not set(used["response_id"]) <= wanted
    # the rows stay all developers' top agents for a group with other favourites (0-4 years of
    # coding use Replit Agent more than Warp), and the agent a group keeps best joins them when
    # it is not among them (United States: Pi)
    usa = {"country": "United States of America"}
    for group, own_top, extra in ((MID, True, set()), (usa, False, {"Pi"})):
        ids = set(group_ids(core, group, int(core["year"].max())))
        mine = used[used["response_id"].isin(ids)]["option"].astype(str).value_counts()
        liked = multi[(multi["question"] == "agents_admired") & multi["response_id"].isin(ids)]
        liked = liked["option"].astype(str).value_counts().reindex(mine.index, fill_value=0)
        best = (liked / mine)[mine >= MIN_GROUP].idxmax()
        assert (set(mine.index[:TOP_AGENTS]) != top) is own_top
        assert ({best} - top) == extra
        rows = charts(start("act", group))[0]["layout"]["yaxis"]["categoryarray"]
        assert set(rows) == top | {best}
