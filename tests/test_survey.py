import pandas as pd
import pytest

from trust_but_verify.survey import (
    CORE_COLUMNS,
    MULTI_2026,
    WIDE_2026,
    UnmappedValueError,
    build_2026,
    build_2026_multi,
    exp_band,
    explode_multi,
    harmonise_core,
    is_ai_user,
    parse_years_code,
    read_columns,
)

GERMANY = {"Germany": "DE"}

DEFAULTS = {
    "response_id": "1",
    "age": "25-34 years old",
    "years_code": "12",
    "role": "Developer, full-stack",
    "country": "Germany",
    "ai_select": {2025: "Yes, I use AI tools daily", 2026: "General-purpose AI chat tools"},
    "attitude": {2026: "Somewhat favorable"},
    "trust": "Somewhat trust",
}


def raw_frame(year: int, **values) -> pd.DataFrame:
    """One respondent with harmonised column names, valid defaults, and `values` on top."""
    row = {}
    for column in CORE_COLUMNS[year].values():
        default = DEFAULTS[column]
        if isinstance(default, dict):
            default = default.get(year, {"ai_select": "Yes", "attitude": "Favorable"}[column])
        row[column] = values.get(column, default)
    return pd.DataFrame([row], dtype="string")


def test_trust_comes_from_aiben_in_2023(tmp_path):
    csv = tmp_path / "r.csv"
    csv.write_text(
        "ResponseId,Age,YearsCode,DevType,Country,AISelect,AISent,AIAcc,AIBen\n"
        "1,25-34 years old,12,Developer,Germany,Yes,Favorable,Increase productivity,"
        "Somewhat distrust\n"
    )
    out = harmonise_core(read_columns(csv, CORE_COLUMNS[2023]), 2023, GERMANY)
    assert out.loc[0, "trust"] == "somewhat_distrust" and bool(out.loc[0, "distrust"])


def test_read_columns_normalises_text_and_missing(tmp_path):
    csv = tmp_path / "r.csv"
    csv.write_text("\ufeffA,B\n  I don\u2019t use AI tools ,NA\nNone,\n", encoding="utf-8")
    out = read_columns(csv, {"A": "a", "B": "b"})
    assert out["a"].tolist() == ["I don't use AI tools", "None"]
    assert out["b"].isna().all()


@pytest.mark.parametrize(
    "year,answer,expected",
    [
        (2023, "Yes", True),
        (2023, "No, but I plan to soon", False),
        (2025, "Yes, I use AI tools weekly", True),
        (2025, "No, and I don't plan to", False),
        (2026, "I don't use AI tools", False),
        (2026, "I don\u2019t use AI tools", False),
        (2026, "AI chat tools;AI coding agents", True),
        # Ticked a tool next to "I don't use": the survey routed them to the AI questions.
        (2026, "General-purpose AI chat tools;I don\u2019t use AI tools", True),
    ],
)
def test_is_ai_user(year, answer, expected):
    out = is_ai_user(
        pd.Series([answer, pd.NA], dtype="string"), year
    )  # normalises the curly apostrophe
    assert out.iloc[0] == expected and out.isna().iloc[1]


def test_parse_years_code():
    s = pd.Series(
        ["Less than 1 year", "More than 50 years", "7", "15 years", "", "200", None],
        dtype="string",
    )
    out = parse_years_code(s)
    assert out.iloc[:3].tolist() == [0.5, 51.0, 7.0] and out.iloc[3:].isna().all()


def test_exp_band_edges():
    assert exp_band(pd.Series([0.5, 4, 5, 9, 10, 19, 20, 51])).astype(str).tolist() == [
        "0-4",
        "0-4",
        "5-9",
        "5-9",
        "10-19",
        "10-19",
        "20+",
        "20+",
    ]


def test_unmapped_label_fails_the_build():
    with pytest.raises(UnmappedValueError, match="Kinda favorable"):
        harmonise_core(raw_frame(2024, attitude="Kinda favorable"), 2024, GERMANY)


def test_unknown_ai_select_answer_fails_the_build():
    with pytest.raises(UnmappedValueError, match="Yes, sometimes"):
        harmonise_core(raw_frame(2024, ai_select="Yes, sometimes"), 2024, GERMANY)


def test_unknown_country_fails_the_build():
    with pytest.raises(UnmappedValueError, match="Atlantis"):
        harmonise_core(raw_frame(2024, country="Atlantis"), 2024, GERMANY)


def test_under_18_and_prefer_not_have_no_age_band():
    out = harmonise_core(raw_frame(2024, age="Under 18 years old"), 2024, GERMANY)
    assert pd.isna(out.loc[0, "age_band"])


@pytest.mark.parametrize(
    "year,label", [(2023, "Very favorable"), (2024, "Favorable"), (2026, "Somewhat favorable")]
)
def test_favourable_labels_set_the_flag(year, label):
    out = harmonise_core(raw_frame(year, attitude=label), year, GERMANY)
    assert out.loc[0, "favourable"] == True  # noqa: E712


@pytest.mark.parametrize("label", ["Somewhat distrust", "Highly distrust"])
def test_distrust_labels_set_the_flag(label):
    out = harmonise_core(raw_frame(2024, trust=label), 2024, GERMANY)
    assert out.loc[0, "distrust"] == True  # noqa: E712


@pytest.mark.parametrize("label", ["Neither trust nor distrust", "Somewhat trust", "Highly trust"])
def test_other_trust_labels_do_not_set_distrust(label):
    out = harmonise_core(raw_frame(2024, trust=label), 2024, GERMANY)
    assert out.loc[0, "distrust"] == False  # noqa: E712


def test_flags_are_missing_when_question_unanswered():
    out = harmonise_core(
        raw_frame(2025, attitude=None, trust="Neither trust nor distrust"), 2025, GERMANY
    )
    assert pd.isna(out.loc[0, "favourable"]) and out.loc[0, "distrust"] == False  # noqa: E712


def test_2026_has_no_trust_and_maps_new_labels():
    out = harmonise_core(raw_frame(2026, attitude="Neutral"), 2026, GERMANY)
    assert pd.isna(out.loc[0, "trust"]) and pd.isna(out.loc[0, "distrust"])
    assert out.loc[0, "attitude"] == "neutral" and out.loc[0, "favourable"] == False  # noqa: E712
    assert list(out.columns) == [
        "year",
        "response_id",
        "age_band",
        "years_code",
        "exp_band",
        "role",
        "country",
        "iso2",
        "ai_user",
        "attitude",
        "favourable",
        "trust",
        "distrust",
    ]


def test_explode_multi_splits_and_skips_unanswered():
    raw = pd.DataFrame({"response_id": [1, 2], "LanguagesHaveWorkedWith": ["Python;SQL", pd.NA]})
    out = explode_multi(raw, {"LanguagesHaveWorkedWith": "languages_worked"})
    assert out.to_dict("records") == [
        {"response_id": 1, "question": "languages_worked", "option": "Python"},
        {"response_id": 1, "question": "languages_worked", "option": "SQL"},
    ]


def test_explode_multi_strips_and_drops_empty_options():
    raw = pd.DataFrame({"response_id": [1], "AIWorkNext": [" Run it locally ;; Use as-is"]})
    out = explode_multi(raw, {"AIWorkNext": "verify_steps"})
    assert out["option"].tolist() == ["Run it locally", "Use as-is"]


def test_wide_2026_names_tasks_in_schema_order():
    assert WIDE_2026["AIImpact_4"] == "impact_debugging_refactoring"
    assert WIDE_2026["AISat_7"] == "sat_communication"


@pytest.mark.raw
def test_2026_answer_counts_match_schema(raw_root):
    """Non-missing counts per column must equal the `nonmissing` column of the official schema."""
    schema = pd.read_csv(
        raw_root / "so/2026/schema.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig"
    )
    expected = dict(zip(schema["column"], schema["nonmissing"].astype(int), strict=True))
    wide = build_2026(raw_root)
    assert len(wide) == 30903 and wide["response_id"].is_unique
    for raw_column, column in WIDE_2026.items():
        if raw_column != "ResponseId":
            assert wide[column].notna().sum() == expected[raw_column], raw_column
    answered = (
        build_2026_multi(raw_root).groupby("question", observed=True)["response_id"].nunique()
    )
    for raw_column, question in MULTI_2026.items():
        assert answered[question] == expected[raw_column], raw_column
