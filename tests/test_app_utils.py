import ast
import re
import sys
import tomllib
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from groups import EMPTY, MID, RENAMED, SMALL, SMALL_COUNTRY
from streamlit.proto.Metric_pb2 import Metric
from streamlit.testing.v1 import AppTest

from trust_but_verify.metrics import MIN_GROUP
from trust_but_verify.palette import BLUE, GREY, ORANGE
from utils import (
    ALL_DEVELOPERS,
    EVERYONE,
    FILTERS,
    PROCESSED,
    YOUR_GROUP,
    delta,
    filter_options,
    group_ids,
    group_label,
    in_group,
    pct,
    pts,
    series_colours,
    tone,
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
    assert options["role"] == ["All roles", *sorted(latest["role"].dropna().unique())]
    counts = latest["country"].value_counts()
    assert options["country"] == ["All countries", *sorted(counts[counts >= MIN_GROUP].index)]
    assert len(options["country"]) == 40 and "Indonesia" in options["country"]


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


# Names of the processed tables and their columns: some hold digits but are never shown as text
DATA_NAMES = {
    name
    for path in PROCESSED.glob("*.parquet")
    for name in (path.stem, *pq.read_schema(path).names)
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
    placeholders and settings, number formats, docstrings and data table or column names.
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
                screen_args = SCREEN_ARGS | ({"value", "delta"} if name == "metric" else set())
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
"""


def test_number_check_catches_typed_numbers(tmp_path, monkeypatch):
    # the check must still fail on a number typed where the reader sees it, and let through
    # Plotly settings, number formats, docstrings and data names
    page = tmp_path / "app" / "pages" / "demo.py"
    page.parent.mkdir(parents=True)
    page.write_text(DEMO)
    monkeypatch.setattr(sys.modules[__name__], "APP", tmp_path / "app")
    monkeypatch.setattr(sys.modules[__name__], "ROOT", tmp_path)
    flagged = [line.removeprefix("app/pages/demo.py:") for line in typed_numbers()]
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
    ]


def test_app_code_types_no_numbers():
    assert typed_numbers() == []
