import ast
import re
import sys
import tomllib
from pathlib import Path

from utils import (
    ALL_DEVELOPERS,
    EVERYONE,
    FILTERS,
    YOUR_GROUP,
    filter_options,
    group_ids,
    group_label,
    in_group,
    pct,
    pts,
    series_colours,
    tone,
)

from trust_but_verify.metrics import MIN_GROUP
from trust_but_verify.palette import BLUE, GREY, ORANGE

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
    assert in_group(core, {}).all()
    # a missing country or band is not in the group
    mask = ((core["exp_band"] == "0-4") & (core["country"] == "Germany")).fillna(False)
    got = in_group(core, {"exp_band": "0-4", "country": "Germany"})
    assert got.astype(bool).tolist() == mask.astype(bool).tolist()
    ids = group_ids(core, {"exp_band": "0-4"}, 2026)
    want = core.loc[(core["year"] == 2026) & (core["exp_band"] == "0-4"), "response_id"]
    assert set(ids) == set(want)


def test_group_label():
    assert group_label({}) == "All developers"
    group = {"exp_band": "0-4", "age_band": "18-24", "role": "Student", "country": "Germany"}
    assert group_label(group) == "0-4 years of coding, aged 18-24, Student, Germany"


def test_series_colours():
    assert series_colours({}) == {ALL_DEVELOPERS: BLUE}
    assert series_colours({"exp_band": "0-4"}) == {YOUR_GROUP: BLUE, ALL_DEVELOPERS: GREY}


def test_formatting():
    assert pct(0.834) == "83%" and pct(None) == "—"
    assert pts(0.0491, "2025") == "+4.9 pts vs 2025"
    # Streamlit draws a down arrow only when the delta starts with an ASCII minus
    assert pts(-0.106, "all developers") == "-10.6 pts vs all developers"
    assert tone(0.05, "down") == "blue" and tone(-0.1, "down") == "orange"
    assert tone(0.069, "up") == "orange" and tone(-0.06, "up") == "blue"


def test_theme_colours_match_palette():
    theme = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text())["theme"]
    assert (theme["blueColor"], theme["orangeColor"], theme["grayColor"]) == (BLUE, ORANGE, GREY)


def digits_in_app_strings() -> list[str]:
    """Every str constant in app/ that holds a digit: numbers on screen must come from data or
    constants. Not counted: f-string format specs, Plotly "%{…}" placeholders, docstrings, and
    snake_case table or column names such as "survey_2026" (never shown)."""
    found = []
    for path in sorted(APP.rglob("*.py")):
        tree = ast.parse(path.read_text())
        skip = {
            id(part)
            for node in ast.walk(tree)
            if isinstance(node, ast.FormattedValue) and node.format_spec is not None
            for part in ast.walk(node.format_spec)
        }
        skip |= {
            id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef))
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
        }
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
                continue
            text = re.sub(r"%\{[^}]*\}", "", node.value)
            if (
                id(node) not in skip
                and not re.fullmatch(r"[a-z]+(_[a-z0-9]+)+", text)
                and re.search(r"\d", text)
            ):
                found.append(f"{path.relative_to(ROOT)}:{node.lineno}: {node.value!r}")
    return found


def test_number_check_catches_typed_numbers(tmp_path, monkeypatch):
    # the check must still fail on a number typed into what the reader sees
    page = tmp_path / "app" / "pages" / "demo.py"
    page.parent.mkdir(parents=True)
    page.write_text(
        '"""Docstring 2026."""\nst.title("Use rose to 83% in 2026")\nt = "survey_2026"\n'
    )
    monkeypatch.setattr(sys.modules[__name__], "APP", tmp_path / "app")
    monkeypatch.setattr(sys.modules[__name__], "ROOT", tmp_path)
    assert digits_in_app_strings() == ["app/pages/demo.py:2: 'Use rose to 83% in 2026'"]


def test_app_code_types_no_numbers():
    assert digits_in_app_strings() == []
