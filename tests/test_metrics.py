import pandas as pd
import pytest

from trust_but_verify.metrics import share, use_share, user_trend


def test_share_counts_only_answered():
    df = pd.DataFrame({"g": ["a"] * 3, "f": pd.array([True, False, pd.NA], dtype="boolean")})
    assert share(df, "f", ["g"], min_n=1).to_dict("records") == [{"g": "a", "n": 2, "share": 0.5}]


def test_share_drops_small_groups():
    df = pd.DataFrame({"g": ["a"] * 99, "f": pd.array([True] * 99, dtype="boolean")})
    assert share(df, "f", ["g"]).empty


def test_share_without_groups_gives_one_row():
    df = pd.DataFrame({"f": pd.array([True, False, False, pd.NA], dtype="boolean")})
    assert share(df, "f", [], min_n=1).to_dict("records") == [{"n": 3, "share": 1 / 3}]


@pytest.mark.parametrize("min_n", [0, 1, 100])
def test_share_without_groups_and_without_answers(min_n):
    df = pd.DataFrame({"f": pd.array([pd.NA, pd.NA], dtype="boolean")})
    out = share(df, "f", [], min_n=min_n)
    assert list(out.columns) == ["n", "share"]
    assert out.empty if min_n else (out["n"].tolist() == [0] and out["share"].isna().all())


def test_share_keeps_category_order_and_skips_missing_groups():
    bands = pd.Categorical(["20+", "0-4", None, "0-4"], categories=["0-4", "20+"], ordered=True)
    df = pd.DataFrame({"band": bands, "f": pd.array([True, False, True, True], dtype="boolean")})
    out = share(df, "f", ["band"], min_n=1)
    assert out["band"].astype(str).tolist() == ["0-4", "20+"] and out["n"].tolist() == [2, 1]


def test_user_trend_ignores_non_users():
    core = pd.DataFrame(
        {
            "year": [2025] * 4,
            "ai_user": pd.array([True, True, False, False], dtype="boolean"),
            "favourable": pd.array([True, True, False, False], dtype="boolean"),
        }
    )
    assert user_trend(core, "favourable", [], min_n=1)["share"].tolist() == [1.0]


def test_user_trend_ignores_unanswered_ai_use():
    core = pd.DataFrame(
        {
            "year": [2025] * 2,
            "ai_user": pd.array([True, pd.NA], dtype="boolean"),
            "distrust": pd.array([False, True], dtype="boolean"),
        }
    )
    assert user_trend(core, "distrust", [], min_n=1)["share"].tolist() == [0.0]


def test_user_trend_accepts_only_attitude_and_trust():
    with pytest.raises(ValueError, match="ai_user"):
        user_trend(pd.DataFrame(), "ai_user", [])


@pytest.mark.parametrize(
    "fn,flag,year,expected",
    [
        ("use", None, 2023, 0.44),
        ("use", None, 2026, 0.83),
        ("trend", "favourable", 2023, 0.85),
        ("trend", "favourable", 2026, 0.62),
        ("trend", "distrust", 2023, 0.24),
        ("trend", "distrust", 2025, 0.37),
    ],
)
def test_headline_numbers_reproduce(core, fn, flag, year, expected):
    t = use_share(core, []) if fn == "use" else user_trend(core, flag, [])
    assert round(t.set_index("year").loc[year, "share"], 2) == expected
