import ast
import re
import sys
import tomllib
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest
from groups import EMPTY, MID, RENAMED, SMALL, SMALL_COUNTRY
from streamlit.proto.Metric_pb2 import Metric
from streamlit.testing.v1 import AppTest

from trust_but_verify.metrics import MIN_GROUP
from trust_but_verify.palette import BLUE, GREY, ORANGE
from utils import (
    AGENT_MEASURES,
    ALL_DEVELOPERS,
    AVOID_LABELS,
    COUNTS,
    DEFAULT_TOPICS,
    EVERYONE,
    FILTERS,
    GITHUB_LISTING,
    NOT_A_STEP,
    PROCESSED,
    STEPS,
    TASKS,
    TOP_AGENTS,
    TOPICS,
    TRUST_LEVELS,
    YOUR_GROUP,
    agent_shares,
    answers,
    avoid_shares,
    by_band,
    by_country,
    counted,
    delta,
    filter_options,
    group_ids,
    group_label,
    in_group,
    latest_year,
    pct,
    pts,
    quarter_label,
    role_missing,
    sentence,
    series_colours,
    side_by_side,
    task_shares,
    tone,
    topic_trend,
    topics_start,
    trend,
    verify_shares,
    want_left_empty,
    why_missing,
)
from verify_notebook import (
    AI_TOPICS,
    _q1_values,
    _q2_values,
    _q3_values,
    _q4_values,
    _q5_values,
    _q6_values,
    _q7_values,
    _q8_values,
    _q10_values,
)

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"


def test_filter_options(core):
    options = filter_options(core)
    assert list(options) == list(FILTERS)
    assert [options[key][0] for key in FILTERS] == [EVERYONE[key] for key in FILTERS]
    assert options["exp_band"] == ["All years of coding", "0-4", "5-9", "10-19", "20+"]
    assert options["age_band"] == [
        "All ages",
        "18-24",
        "25-34",
        "35-44",
        "45-54",
        "55-64",
        "65+",
    ]
    latest = core[core["year"] == core["year"].max()]
    # roles and countries need MIN_GROUP respondents in the last year, the year Diagnose and Act
    # use; a smaller one would show only dashes there
    roles = latest["role"].value_counts()
    assert options["role"] == ["All roles", *sorted(roles[roles >= MIN_GROUP].index)]
    assert len(options["role"]) == 35 and "Marketing/Sales professional" not in options["role"]
    counts = latest["country"].value_counts()
    assert options["country"] == ["All countries", *sorted(counts[counts >= MIN_GROUP].index)]
    assert len(options["country"]) == 40 and "Indonesia" in options["country"]
    # the test groups can be chosen in the sidebar
    for group in (MID, SMALL, EMPTY, RENAMED, SMALL_COUNTRY):
        assert all(value in options[key] for key, value in group.items())


def test_role_names_that_differ_only_in_capitals_are_one_role(core):
    # earlier surveys wrote these two role names with other capitals
    every = [2023, 2024, 2025, 2026]
    for role, years in [
        ("Senior executive (C-suite, VP, etc.)", every),
        ("Hardware engineer", [2023, 2024, 2026]),
    ]:
        same = core["role"].str.casefold().eq(role.casefold()).fillna(False).astype(bool)
        mine = in_group(core, {"role": role})
        assert mine.tolist() == same.tolist() and core.loc[mine, "role"].nunique() == 2
        assert sorted(core.loc[mine, "year"].unique()) == years
        missing = [year for year in every if role_missing(core, {"role": role}, year)]
        assert missing == [year for year in every if year not in years]


def test_counted():
    assert counted(1, "answer") == "1 answer"
    assert counted(0, "answer") == "0 answers"
    assert counted(1234, "answer") == "1,234 answers"


def test_in_group_and_group_ids(core):
    everyone = in_group(core, {})
    assert everyone.dtype == bool and everyone.all()
    # a missing country or band is not in the group
    mask = ((core["exp_band"] == "0-4") & (core["country"] == "Germany")).fillna(False)
    got = in_group(core, {"exp_band": "0-4", "country": "Germany"})
    assert got.dtype == bool and got.equals(mask.astype(bool))
    assert not in_group(core, {"country": "Atlantis", "exp_band": "No such band"}).any()
    ids = group_ids(core, {"exp_band": "0-4"}, 2026)
    want = core.loc[(core["year"] == 2026) & (core["exp_band"] == "0-4"), "response_id"]
    assert set(ids) == set(want)


def test_group_label():
    assert group_label({}) == "All developers"
    group = {"exp_band": "0-4", "age_band": "18-24", "role": "Student", "country": "Germany"}
    assert group_label(group) == "0-4 years of coding; aged 18-24; Student; Germany"
    # role names hold commas, so the parts are joined with semicolons
    assert group_label({"role": "Developer, back-end", "country": "Germany"}) == (
        "Developer, back-end; Germany"
    )


def test_series_colours():
    assert series_colours({}) == {ALL_DEVELOPERS: BLUE}
    assert series_colours({"exp_band": "0-4"}) == {YOUR_GROUP: BLUE, ALL_DEVELOPERS: GREY}


MISSING = [None, float("nan"), pd.NA, float("inf")]


def test_formatting():
    assert pct(0.834) == "83%"
    assert [pct(value) for value in MISSING] == ["—"] * len(MISSING)
    assert pct(-0.0) == "0%" and pct(-0.004) == "0%"
    assert pts(0.0491, "2025") == "+4.9 pts vs 2025"
    # Streamlit draws a down arrow only when the delta starts with an ASCII minus
    assert pts(-0.106, "all developers") == "-10.6 pts vs all developers"
    # a change that rounds to zero has no sign
    assert pts(-0.0004, "2025") == "0.0 pts vs 2025" and pts(0.0004, "2025") == "0.0 pts vs 2025"
    assert [pts(value, "2025") for value in MISSING] == [None] * len(MISSING)
    assert tone(0.05, "down") == "blue" and tone(-0.1, "down") == "orange"
    assert tone(0.069, "up") == "orange" and tone(-0.06, "up") == "blue"
    # no visible change, or no value, needs no attention
    assert tone(-0.0004, "down") == "off" and tone(0.0004, "up") == "off"
    assert [tone(value, "up") for value in MISSING] == ["off"] * len(MISSING)


def test_pct_rounds_half_up():
    # as Plotly's ".0%" labels, so a card and a chart show the same whole percent
    assert pct(0.785) == "79%" and pct(0.625) == "63%" and pct(0.834) == "83%"


def test_sentence():
    assert sentence("aged 65+; France") == "Aged 65+; France" and sentence("") == ""
    assert sentence("0-4 years of coding") == "0-4 years of coding"


def show_card(change, versus, worse):
    import streamlit as st

    from utils import delta

    st.metric("Share", "50%", **delta(change, versus, worse))


def test_delta_in_a_card():
    # what the reader sees: Streamlit's colour and arrow for each kind of change
    cases = [
        ((0.0491, "2025", "down"), "+4.9 pts vs 2025", "BLUE", "UP"),
        ((-0.106, "all developers", "down"), "-10.6 pts vs all developers", "ORANGE", "DOWN"),
        ((0.069, "2024", "up"), "+6.9 pts vs 2024", "ORANGE", "UP"),
        ((-0.0004, "2025", "down"), "0.0 pts vs 2025", "GRAY", "NONE"),
        ((None, "2025", "up"), "", "GRAY", "NONE"),
    ]
    for args, text, colour, arrow in cases:
        card = AppTest.from_function(show_card, args=args).run().metric[0]
        assert card.delta == text, args
        assert Metric.MetricColor.Name(card.proto.color) == colour, args
        assert Metric.MetricDirection.Name(card.proto.direction) == arrow, args
    assert delta(None, "2025", "up") == {"delta": None, "delta_color": "off", "delta_arrow": "off"}


def test_groups_have_the_sizes_their_names_promise(core, survey_2026):
    per_year = {
        name: core[in_group(core, group)].groupby("year").size().reindex(range(2023, 2027))
        for name, group in {"MID": MID, "SMALL": SMALL, "EMPTY": EMPTY, "RENAMED": RENAMED}.items()
    }
    assert (per_year["MID"] >= MIN_GROUP).all()
    assert per_year["SMALL"].between(1, MIN_GROUP - 1).all()
    assert per_year["EMPTY"].isna().all()
    assert per_year["RENAMED"].dropna().index.tolist() == [2025, 2026]
    # Indonesia: enough respondents in 2026 to be listed, too few on the questions themselves
    latest = core[(core["year"] == 2026) & in_group(core, SMALL_COUNTRY)]
    detail = survey_2026[survey_2026["response_id"].isin(latest["response_id"])]
    assert len(latest) >= MIN_GROUP
    assert latest["ai_user"].notna().sum() < MIN_GROUP
    assert detail["avoid"].notna().sum() < MIN_GROUP


def test_theme_colours_match_palette():
    theme = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text())["theme"]
    assert (theme["blueColor"], theme["orangeColor"], theme["grayColor"]) == (BLUE, ORANGE, GREY)


# Names of the processed tables, the mapping files and their columns: some hold digits but are
# never shown as text
DATA_NAMES = {
    name
    for path in PROCESSED.glob("*.parquet")
    for name in (path.stem, *pq.read_schema(path).names)
} | {
    name
    for path in (ROOT / "src" / "trust_but_verify" / "mapping_data").glob("*.csv")
    for name in pd.read_csv(path, nrows=0).columns
}
# Plotly settings whose values hold digits but are not numbers on screen
PLOTLY_SETTINGS = {
    "tickformat",
    "hoverformat",
    "text_auto",
    "locationmode",
    "dtick",
    "tick0",
    "xref",
    "yref",
    "xaxis",
    "yaxis",
}
# A number format such as ".0%", ":.1f" or ",.0f"
NUMBER_FORMAT = re.compile(r":?,?(\.\d+)?[%fd]?")
# Labels that hold digits but are not numbers, as in scripts/verify_notebook.py: link targets
# and the licence names. A bare URL is checked like any other text.
NOT_NUMBERS = [r"\]\([^)]*\)", r"\bODbL 1\.0\b", r"\bCC0 1\.0\b"]
# Calls whose arguments go on screen, and arguments that go on screen in any call
SCREEN_CALLS = {"title", "header", "subheader", "caption", "markdown", "write", "text", "str"}
SCREEN_CALLS |= {"info", "warning", "error", "success"}
SCREEN_ARGS = {"text", "title", "label", "help", "category_orders", "tickvals", "ticktext"}


def literals(node: ast.AST) -> list[ast.AST]:
    """The constants written straight into a value, a list or a dict (not those inside a
    calculation such as `share * 100`)."""
    if isinstance(node, ast.Constant):
        return [node]
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return [part for item in node.elts for part in literals(item)]
    if isinstance(node, ast.Dict):
        return [part for item in node.values for part in literals(item)]
    return []


def is_number(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) in (int, float)


def typed_numbers() -> list[str]:
    """Every number typed into app/ where the reader would see it: numbers on screen must come
    from data or constants. Strings: any digit, except f-string format specs, Plotly "%{…}"
    placeholders and settings, number formats, docstrings, data table or column names, link
    targets and the licence names ODbL 1.0 and CC0 1.0.
    Numbers: inside an f-string, a screen call (st.title, st.metric, str, …) or a screen
    argument (text=, title=, category_orders=, …)."""
    found = []
    for path in sorted(APP.rglob("*.py")):
        tree = ast.parse(path.read_text())
        allowed: set[int] = set()
        shown: list[ast.AST] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.FormattedValue):
                if node.format_spec is not None:
                    allowed |= {id(part) for part in ast.walk(node.format_spec)}
                shown.append(node.value)
            elif isinstance(node, ast.keyword) and node.arg in PLOTLY_SETTINGS:
                allowed.add(id(node.value))
            elif isinstance(node, ast.Dict):
                allowed |= {
                    id(value)
                    for key, value in zip(node.keys, node.values, strict=True)
                    if isinstance(key, ast.Constant) and key.value in PLOTLY_SETTINGS
                }
            elif isinstance(node, ast.Call):
                func = node.func
                name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
                args = node.args[1:3] if name == "metric" else node.args
                if name in SCREEN_CALLS or name == "metric":
                    shown += args
                metric_args = {"value", "delta", "delta_description"}
                screen_args = SCREEN_ARGS | (metric_args if name == "metric" else set())
                shown += [kw.value for kw in node.keywords if kw.arg in screen_args]
            if isinstance(node, (ast.Module, ast.AsyncFunctionDef, ast.FunctionDef, ast.ClassDef)):
                if ast.get_docstring(node, clean=False) is not None:
                    allowed.add(id(node.body[0].value))
        numbers = {id(part) for value in shown for part in literals(value) if is_number(part)}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant):
                continue
            if isinstance(node.value, str):
                text = re.sub(r"%\{[^}]*\}", "", node.value)
                for label in NOT_NUMBERS:
                    text = re.sub(label, "", text)
                typed = (
                    id(node) not in allowed
                    and text not in DATA_NAMES
                    and not NUMBER_FORMAT.fullmatch(text)
                    and re.search(r"\d", text) is not None
                )
            else:
                typed = id(node) in numbers
            if typed:
                found.append((node.lineno, node.col_offset, f"{node.value!r}", path))
    return [f"{path.relative_to(ROOT)}:{line}: {text}" for line, _, text, path in sorted(found)]


DEMO = """\
\"\"\"Docstring 2026.\"\"\"
async def load():
    \"\"\"Async docstring 2026.\"\"\"
table = "survey_2026"
fig.update_yaxes(tickformat=".0%")
fig.update_layout(coloraxis_colorbar=dict(tickformat=".0%"), xaxis={"dtick": "M12"})
px.choropleth(df, locationmode="ISO-3", hover_data={"share": ":.1f"}, text_auto=".1%")
fig.add_annotation(xref="x2", text=f"{share:.0%} of %{{y}}")
st.metric(label, pct(share), **delta(change, f"{year - 1}", "down"), height="stretch")
st.title("Use rose to 83% in 2026")
st.caption(f"Compared with {2025}")
st.metric("Countries", 39, delta=4.9)
st.write(2025)
fig.add_annotation(text=2026)
px.bar(df, category_orders={"year": [2023, 2024]})
label = str(2026)
name = "share_2026"
fig.update_layout(xaxis=dict(title="2026"))
st.metric(label, value, delta_description=2025)
st.caption("Stack Exchange Inc. [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/).")
licence = "[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)"
url = "https://example.org/2026/notebook"
st.caption("ODbL 1.0; 89,184 respondents")
st.markdown("[The top 10 agents](https://example.org/agents)")
st.markdown("[Notebook](https://example.org/2026) from 2023")
st.caption("CC0 2.0")
"""


def test_number_check_catches_typed_numbers(tmp_path, monkeypatch):
    # the check must still fail on a number typed where the reader sees it, and let through
    # Plotly settings, number formats, docstrings, data names, links and licence names (a
    # licence name or a link does not hide a typed number next to it)
    page = tmp_path / "app" / "app_pages" / "demo.py"
    page.parent.mkdir(parents=True)
    page.write_text(DEMO)
    monkeypatch.setattr(sys.modules[__name__], "APP", tmp_path / "app")
    monkeypatch.setattr(sys.modules[__name__], "ROOT", tmp_path)
    flagged = [line.removeprefix("app/app_pages/demo.py:") for line in typed_numbers()]
    assert flagged == [
        "10: 'Use rose to 83% in 2026'",
        "11: 2025",
        "12: 39",
        "12: 4.9",
        "13: 2025",
        "14: 2026",
        "15: 2023",
        "15: 2024",
        "16: 2026",
        "17: 'share_2026'",
        "18: '2026'",
        "19: 2025",
        "22: 'https://example.org/2026/notebook'",
        "23: 'ODbL 1.0; 89,184 respondents'",
        "24: '[The top 10 agents](https://example.org/agents)'",
        "25: '[Notebook](https://example.org/2026) from 2023'",
        "26: 'CC0 2.0'",
    ]


def test_app_code_types_no_numbers():
    assert typed_numbers() == []


# --- Monitor ------------------------------------------------------------------


def test_trend_matches_plain_pandas(core):
    d = core[core["exp_band"] == "0-4"]
    want = d[d["ai_user"].notna()].groupby("year")["ai_user"].mean().astype(float)
    got = trend(core, "use", MID).set_index("year")["share"]
    pd.testing.assert_series_equal(got, want, check_names=False, check_index_type=False)
    users = d[d["ai_user"].fillna(False).astype(bool)]
    want = users[users["distrust"].notna()].groupby("year")["distrust"].mean().astype(float)
    got = trend(core, "distrust", MID).set_index("year")["share"]
    pd.testing.assert_series_equal(got, want, check_names=False, check_index_type=False)


def test_trend_equals_notebook(core):
    def last(measure, group, year):
        return trend(core, measure, group).set_index("year").loc[year, "share"]

    assert last("use", MID, 2026) == pytest.approx(_q1_values(core)["novices last"])
    q2 = _q2_values(core)
    assert last("favourable", {"age_band": "18-24"}, 2026) == pytest.approx(q2["youngest last"])
    assert last("favourable", {}, 2026) == pytest.approx(q2["all users last"])
    assert last("distrust", MID, 2025) == pytest.approx(_q3_values(core)["dot 0-4 2025"])


def test_trend_drops_small_years(core):
    assert trend(core, "use", SMALL).empty and trend(core, "use", EMPTY).empty
    assert trend(core, "use", RENAMED)["year"].tolist() == [2025, 2026]


def test_answers(core):
    latest = core[core["year"] == 2026]
    indonesia = latest[latest["country"] == "Indonesia"]
    assert answers(core, "use", SMALL_COUNTRY, 2026) == indonesia["ai_user"].notna().sum()
    users = indonesia[indonesia["ai_user"].fillna(False).astype(bool)]
    assert answers(core, "favourable", SMALL_COUNTRY, 2026) == users["favourable"].notna().sum()
    assert answers(core, "use", EMPTY, 2026) == 0


def test_latest_year(core):
    assert [latest_year(core, m) for m in ("use", "favourable", "distrust")] == [2026, 2026, 2025]


def test_by_band(core):
    q3 = _q3_values(core)
    everyone = by_band(core, "distrust", "exp_band", {}).set_index("band")
    bands = ["0-4", "5-9", "10-19", "20+"]
    assert everyone["share"].to_dict() == pytest.approx({b: q3[f"dot {b} 2025"] for b in bands})
    assert everyone.index.tolist() == bands and everyone["in_group"].all()
    group = {"exp_band": "0-4", "country": "Germany"}
    mine = by_band(core, "distrust", "exp_band", group).set_index("band")
    assert mine["in_group"].to_dict() == {"0-4": True, "5-9": False, "10-19": False, "20+": False}
    users = core[core["ai_user"].fillna(False).astype(bool)]
    german = users[(users["year"] == 2025) & (users["country"] == "Germany")]
    want = german.dropna(subset=["distrust"]).groupby("exp_band", observed=True)["distrust"].mean()
    assert mine["share"].to_dict() == pytest.approx(want.astype(float).to_dict())


def test_by_band_drops_small_bands(core):
    # 65+ and 0-4 years of coding: the 0-4 band has under 100 answers, the others are shown
    small = by_band(core, "use", "exp_band", SMALL)
    assert "0-4" not in small["band"].tolist() and not small["in_group"].any()
    assert by_band(core, "use", "exp_band", EMPTY).empty


def test_by_country(core, nb_data):
    q8 = _q8_values(nb_data)
    everyone = by_country(core, "distrust", {})
    assert len(everyone) == q8["countries"] and everyone["n"].min() == q8["smallest n"]
    assert everyone["share"].max() == pytest.approx(q8["highest"])
    assert everyone["share"].min() == pytest.approx(q8["lowest"])
    assert (everyone["iso3"].str.len() == 3).all() and not everyone["chosen"].any()
    germany = by_country(core, "distrust", {"country": "Germany"})
    assert len(germany) == len(everyone)
    assert germany.loc[germany["chosen"], "country"].tolist() == ["Germany"]
    # the other filters still apply
    novices = by_country(core, "distrust", MID)
    assert 0 < len(novices) < len(everyone) and (novices["n"] >= MIN_GROUP).all()


def test_topic_trend(data, nb_data):
    q10 = _q10_values(nb_data)
    args = (data["gh_topic_world"], data["gh_economy_quarter"], ["chatgpt", "claude-code"])
    counts = topic_trend(*args, per_million=False)
    periods = sorted(data["gh_topic_world"]["period"].unique())
    assert counts.groupby("topic").size().eq(len(periods)).all()
    assert counts["topic"].unique().tolist() == ["chatgpt", "claude-code"]
    assert counts["quarter"].iloc[0] == pd.Timestamp(periods[0][:4])
    last = counts[counts["period"] == periods[-1]].set_index("topic")["value"]
    assert last["claude-code"] == q10["claude-code last"]
    assert counts.loc[counts["topic"] == "chatgpt", "value"].max() == q10["chatgpt peak"]
    # an unlisted quarter counts as 0
    assert counts.loc[counts["topic"] == "claude-code", "value"].iloc[0] == 0
    rates = topic_trend(*args, per_million=True).set_index(["topic", "period"])["value"]
    pushes = data["gh_economy_quarter"].groupby("period")["git_pushes"].sum()
    peak = counts.loc[counts["topic"] == "chatgpt"].set_index("period")["value"].idxmax()
    want = q10["chatgpt peak"] / pushes[peak] * 1e6
    assert rates["chatgpt", peak] == pytest.approx(want)


def test_side_by_side(core):
    mine, everyone = trend(core, "use", MID), trend(core, "use", {})
    both = side_by_side(mine, everyone, MID)
    assert both.groupby("series").size().to_dict() == {
        ALL_DEVELOPERS: len(everyone),
        YOUR_GROUP: len(mine),
    }
    assert side_by_side(everyone, everyone, {})["series"].unique().tolist() == [ALL_DEVELOPERS]


def test_quarter_label():
    assert quarter_label("2026Q2") == "2026 Q2"


def test_why_missing(core):
    # a role name the survey did not use that year, against a group that is just small
    assert why_missing(core, "use", RENAMED, [2023, 2024]) == (
        "the survey did not use the role name “AI/ML engineer” in 2023, 2024"
    )
    counts = ", ".join(f"{answers(core, 'use', SMALL, y):,} in {y}" for y in (2025, 2026))
    assert why_missing(core, "use", SMALL, [2025, 2026]) == (
        f"fewer than {MIN_GROUP} answers ({counts})"
    )
    mixed = {**SMALL, "role": "AI/ML engineer"}
    assert why_missing(core, "use", mixed, [2024, 2025]) == (
        "the survey did not use the role name “AI/ML engineer” in 2024; "
        f"fewer than {MIN_GROUP} answers ({answers(core, 'use', mixed, 2025):,} in 2025)"
    )


# --- Diagnose -----------------------------------------------------------------


def test_avoid_shares(data, nb_data):
    fear = AVOID_LABELS["Concern over losing job skills or training an AI to replace you"]
    young, _ = avoid_shares(data, {"age_band": "18-24"})
    want = _q4_values(nb_data)["fear in 18-24"]
    assert young.set_index("answer").loc[fear, "share"] == pytest.approx(want)
    everyone, n = avoid_shares(data, {})
    assert n == data["survey_2026"]["avoid"].notna().sum()
    assert everyone["answer"].tolist() == list(AVOID_LABELS.values())
    assert everyone["share"].sum() == pytest.approx(1)
    # Indonesia: 60 answered this question
    small, n_small = avoid_shares(data, SMALL_COUNTRY)
    assert small.empty and 0 < n_small < MIN_GROUP


def test_verify_shares(data, nb_data, core):
    q5 = _q5_values(nb_data)
    for level in TRUST_LEVELS:
        steps, _ = verify_shares(data, {}, level)
        want = q5[f"cell {level} / Use as-is"]
        assert steps.set_index("step").loc["Use as-is", "share"] == pytest.approx(want)
    wide, multi = data["survey_2026"], data["survey_2026_multi"]
    answered_trust = set(wide.dropna(subset=["trust_2026"])["response_id"])
    answered_steps = set(multi.loc[multi["question"] == "verify_steps", "response_id"])
    base = answered_trust & answered_steps
    steps, n = verify_shares(data, {}, None)
    assert n == len(base) and steps["step"].tolist() == STEPS and NOT_A_STEP not in STEPS
    novices = set(core.loc[(core["year"] == 2026) & (core["exp_band"] == "0-4"), "response_id"])
    assert verify_shares(data, MID, None)[1] == len(base & novices)
    # 0-4 years of coding who do not trust AI for most work: under 100
    level = next(iter(TRUST_LEVELS))
    mine, n_level = verify_shares(data, MID, level)
    assert mine.empty and 0 < n_level < MIN_GROUP


def test_task_shares(data, nb_data, core):
    q7 = _q7_values(nb_data)
    useful = task_shares(data, {}, "useful").set_index("task")["share"]
    less = task_shares(data, {}, "less satisfying").set_index("task")["share"]
    assert useful.index.tolist() == list(TASKS.values())
    assert useful["Implementation"] == pytest.approx(q7["useful implementation"])
    assert less["Implementation"] == pytest.approx(q7["less implementation"])
    novices = core.loc[(core["year"] == 2026) & (core["exp_band"] == "0-4"), "response_id"]
    wide = data["survey_2026"]
    answers = wide.loc[wide["response_id"].isin(novices), "sat_implementation"].dropna()
    mine = task_shares(data, MID, "less satisfying").set_index("task")
    assert mine.loc["Implementation", "n"] == len(answers)
    decreased = answers.isin(["Somewhat decreased", "Greatly decreased"]).mean()
    assert mine.loc["Implementation", "share"] == pytest.approx(decreased)
    assert task_shares(data, SMALL, "useful").empty


def test_task_shares_more_satisfying(data):
    wide = data["survey_2026"]
    answers = wide["sat_implementation"].dropna().astype(str)
    improved = answers.isin(["Somewhat improved", "Greatly improved"]).mean()
    more = task_shares(data, {}, "more satisfying").set_index("task")["share"]
    assert more["Implementation"] == pytest.approx(improved)


def test_task_shares_at_the_100_answer_line(data):
    # Israel, usefulness: two tasks have exactly 100 answers, one has 99
    israel = {"country": "Israel"}
    counts = task_shares(data, israel, "useful", min_n=0).set_index("task")["n"]
    assert (counts == MIN_GROUP).any() and (counts == MIN_GROUP - 1).any()
    shown = task_shares(data, israel, "useful")["task"].tolist()
    assert shown == counts[counts >= MIN_GROUP].index.tolist()


def test_diagnose_shares_keep_the_100_answer_rule(data, monkeypatch):
    # move the line to Indonesia's own count: shown at the count, hidden one above it
    import utils

    _, n = avoid_shares(data, SMALL_COUNTRY)
    _, n_steps = verify_shares(data, SMALL_COUNTRY, None)
    n_task = task_shares(data, SMALL_COUNTRY, "useful", min_n=0).set_index("task")["n"]
    for line, shown in ((n, True), (n + 1, False)):
        monkeypatch.setattr(utils, "MIN_GROUP", line)
        assert (not avoid_shares(data, SMALL_COUNTRY)[0].empty) is shown
    for line, shown in ((n_steps, True), (n_steps + 1, False)):
        monkeypatch.setattr(utils, "MIN_GROUP", line)
        assert (not verify_shares(data, SMALL_COUNTRY, None)[0].empty) is shown
    for line, shown in ((n_task["Implementation"], True), (n_task["Implementation"] + 1, False)):
        monkeypatch.setattr(utils, "MIN_GROUP", line)
        tasks = task_shares(data, SMALL_COUNTRY, "useful")["task"].tolist()
        assert ("Implementation" in tasks) is shown


# --- Act ----------------------------------------------------------------------


def plain_agents(data, ids=None):
    """Users of each coding agent, those who answered the question and those who also want to
    keep each agent, in plain pandas (ids: the group's response ids; None: everyone)."""
    multi = data["survey_2026_multi"]
    if ids is not None:
        multi = multi[multi["response_id"].isin(ids)]
    used = multi[multi["question"] == "agents_used"]
    admired = multi[multi["question"] == "agents_admired"]
    users = used["option"].astype(str).value_counts()
    keepers = admired["option"].astype(str).value_counts().reindex(users.index, fill_value=0)
    return users, keepers, used["response_id"].nunique()


def test_act_constants():
    assert set(TOPICS) == set(AI_TOPICS) and set(DEFAULT_TOPICS) <= set(TOPICS)
    assert list(AGENT_MEASURES.values()) == ["used", "kept"]
    assert list(COUNTS.values()) == [False, True] and TOP_AGENTS == 10


def test_agent_shares_equal_notebook(data, nb_data):
    q6 = _q6_values(nb_data)
    every, n = agent_shares(data, {})
    used = data["survey_2026_multi"].query("question == 'agents_used'")
    assert len(every) == q6["total"] and n == used["response_id"].nunique()
    # a kept share only for agents with 100+ users, as the notebook shows them
    shown = every[every["kept"].notna()]
    assert len(shown) == q6["shown"] and shown["users"].min() == q6["smallest n"]
    assert (shown["users"] >= MIN_GROUP).all()
    assert every.loc[every["kept"].isna(), "users"].lt(MIN_GROUP).all()
    # most used first; agents with as many users by name (Kavia AI and Syntropy have 63 each)
    assert every["users"].is_monotonic_decreasing
    ranked = every.assign(minus=-every["users"]).sort_values(["minus", "agent"])["agent"]
    assert every["agent"].tolist() == ranked.tolist()
    for rank in (1, 2, 3, 4):
        row = every.iloc[rank - 1]
        assert row["used"] == pytest.approx(q6[f"used {rank}"])
        assert row["kept"] == pytest.approx(q6[f"kept {rank}"])


def test_agent_shares_for_a_group(data, core):
    novices = core.loc[(core["year"] == 2026) & (core["exp_band"] == "0-4"), "response_id"]
    users, keepers, n = plain_agents(data, set(novices))
    mine, n_mine = agent_shares(data, MID)
    assert n_mine == n == 752
    # every agent of the question, also those nobody in the group used
    every, _ = agent_shares(data, {})
    assert set(mine["agent"]) == set(every["agent"])
    users = users.reindex(mine["agent"], fill_value=0)
    mine = mine.set_index("agent")
    assert mine["users"].to_dict() == users.to_dict()
    assert mine["used"].to_dict() == pytest.approx((users / n).to_dict())
    # kept only where the agent has 100+ users in the group
    big = users[users >= MIN_GROUP].index
    assert mine["kept"].dropna().index.sort_values().tolist() == big.sort_values().tolist()
    want = (keepers.reindex(big) / users[big]).to_dict()
    assert mine["kept"].dropna().to_dict() == pytest.approx(want)
    # GitHub Copilot is the most used in the group (64.2% against Claude Code's 63.2%)
    assert mine["used"].idxmax() == "GitHub Copilot"
    # JetBrains AI has 98 users in the group: a used share, no kept share
    assert mine.loc["JetBrains AI", "users"] == 98 and pd.isna(mine.loc["JetBrains AI", "kept"])


def test_agent_shares_for_small_groups(data):
    # Indonesia: 51 answered the question; EMPTY: nobody
    for group in (SMALL_COUNTRY, EMPTY):
        mine, n = agent_shares(data, group)
        assert mine.empty and list(mine.columns) == ["agent", "users", "used", "kept"]
        assert n < MIN_GROUP
    assert agent_shares(data, SMALL_COUNTRY)[1] > 0 and agent_shares(data, EMPTY)[1] == 0
    # Denmark: 102 answered, so used shares; no agent has 100 users, so no kept share
    mine, n = agent_shares(data, {"country": "Denmark"})
    assert n >= MIN_GROUP and mine["used"].notna().all() and mine["kept"].isna().all()
    # an agent nobody in Denmark used is listed with 0 users and a used share of 0
    every, _ = agent_shares(data, {})
    assert set(mine["agent"]) == set(every["agent"])
    unused = mine[mine["users"] == 0]
    assert len(unused) == 15 and unused["used"].eq(0).all()


def test_agent_shares_keep_the_100_rules(data, monkeypatch):
    # used shares need 100 answers (Indonesia: 51); kept shares need 100 users of the agent
    # (JetBrains AI: 98 in 0-4 years of coding). Shown at the count, hidden one above it.
    import utils

    for line, shown in ((51, True), (52, False)):
        monkeypatch.setattr(utils, "MIN_GROUP", line)
        assert (not agent_shares(data, SMALL_COUNTRY)[0].empty) is shown
    for line, shown in ((98, True), (99, False)):
        monkeypatch.setattr(utils, "MIN_GROUP", line)
        kept = agent_shares(data, MID)[0].set_index("agent")["kept"]
        assert pd.notna(kept["JetBrains AI"]) is shown


def test_want_left_empty(data, nb_data, core):
    multi = data["survey_2026_multi"]
    answered = set(multi.query("question == 'agents_used'")["response_id"])
    wanted = set(multi.query("question == 'agents_want'")["response_id"])
    everyone = want_left_empty(data, {})
    assert everyone == pytest.approx(len(answered - wanted) / len(answered))
    assert everyone == pytest.approx(_q6_values(nb_data)["want left empty"])
    novices = set(core.loc[(core["year"] == 2026) & (core["exp_band"] == "0-4"), "response_id"])
    mine = answered & novices
    assert want_left_empty(data, MID) == pytest.approx(len(mine - wanted) / len(mine))
    # fewer than 100 answered: no share
    assert want_left_empty(data, SMALL_COUNTRY) is None and want_left_empty(data, EMPTY) is None


def test_want_left_empty_keeps_the_100_answer_rule(data, monkeypatch):
    # move the line to Indonesia's 51 answers: a share at 51, none at 52
    import utils

    _, n = agent_shares(data, SMALL_COUNTRY)
    for line, shown in ((n, True), (n + 1, False)):
        monkeypatch.setattr(utils, "MIN_GROUP", line)
        assert (want_left_empty(data, SMALL_COUNTRY) is not None) is shown


# --- Info ---------------------------------------------------------------------


def test_topics_start(data):
    # the year before the first of the topics is listed, from its first quarter (as the notebook)
    topics = data["gh_topic_world"]
    listed = topics.loc[topics["topic"].isin(TOPICS) & topics["num_pushers"].gt(0), "period"]
    year = int(listed.min()[:4]) - 1
    assert topics_start(topics) == f"{year}Q1" == "2022Q1"
    assert topics_start(topics) > topics["period"].min()


def test_github_listing_matches_the_raw_data(raw_root):
    # GitHub lists a topic for an economy and quarter only above the threshold: the smallest
    # count in the raw file is one more
    pushers = pd.read_csv(raw_root / "ig" / "topics.csv", usecols=["num_pushers"])["num_pushers"]
    assert pushers.min() == GITHUB_LISTING + 1
