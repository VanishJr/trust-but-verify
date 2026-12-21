"""Shared by every page: one cached loader, the reader's group, and the metric definitions.

A metric is written once here and every page imports it. The functions take data frames and a
group and return data frames, so the tests can check them against plain pandas.
"""

import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import streamlit as st

from trust_but_verify.metrics import MIN_GROUP
from trust_but_verify.palette import BLUE, GREY

PROCESSED = Path(__file__).resolve().parent.parent / "data" / "processed"

# Page titles are the questions each page answers
MONITOR_TITLE = "How are use of and trust in AI changing?"
DIAGNOSE_TITLE = "Why do developers hold back, and how do they check AI output?"
ACT_TITLE = "Which AI tools do developers keep?"
INFO_TITLE = "Where do these numbers come from?"

# --- The reader's group -------------------------------------------------------
# Sidebar filters, keyed by the survey_core column they filter on

FILTERS = {"exp_band": "Years of coding", "age_band": "Age", "role": "Role", "country": "Country"}
EVERYONE = {
    "exp_band": "All years of coding",
    "age_band": "All ages",
    "role": "All roles",
    "country": "All countries",
}
# widget keys, prefixed so they cannot clash with other widgets or session state
WIDGET_KEYS = {key: f"filter_{key}" for key in FILTERS}
YOUR_GROUP = "Your group"
ALL_DEVELOPERS = "All developers"

# filter key -> chosen value; "All ..." choices are left out, so {} is everyone
Group = dict[str, str]


@st.cache_data
def load_data() -> dict[str, pd.DataFrame]:
    """The processed tables the dashboard reads, keyed by file name."""
    names = [
        "survey_core",
        "survey_2026",
        "survey_2026_multi",
        "gh_economy_quarter",
        "gh_topic_world",
    ]
    return {name: pd.read_parquet(PROCESSED / f"{name}.parquet") for name in names}


def filter_options(core: pd.DataFrame) -> dict[str, list[str]]:
    """Choices for each filter, "All ..." first. Roles and countries come from the last survey
    year, the year the 2026-only pages use; countries need at least MIN_GROUP respondents there."""
    latest = core[core["year"] == core["year"].max()]
    counts = latest["country"].value_counts()
    choices = {
        "exp_band": [str(band) for band in core["exp_band"].cat.categories],
        "age_band": [str(band) for band in core["age_band"].cat.categories],
        "role": sorted(latest["role"].dropna().unique()),
        "country": sorted(counts[counts >= MIN_GROUP].index),
    }
    return {key: [EVERYONE[key], *choices[key]] for key in FILTERS}


def sidebar_filters(core: pd.DataFrame) -> Group:
    """Show the filters in the sidebar and return the chosen group.

    Each page calls this at the top. The group is kept in session state under "group", so a
    choice stays when the reader switches pages or visits Info (which has no filters).
    """
    saved = st.session_state.setdefault("group", {})
    options = filter_options(core)
    st.sidebar.header("Your group")
    group = {}
    for key, label in FILTERS.items():
        choice = saved.get(key, EVERYONE[key])
        index = options[key].index(choice) if choice in options[key] else 0
        value = st.sidebar.selectbox(label, options[key], index=index, key=WIDGET_KEYS[key])
        if value != EVERYONE[key]:
            group[key] = value
    st.session_state["group"] = group
    year = core["year"].max()
    n = int(in_group(core[core["year"] == year], group).sum())
    label = group_label(group)
    st.sidebar.caption(f"{label[:1].upper()}{label[1:]}. Respondents in {year}: {n:,}")
    return group


def in_group(df: pd.DataFrame, group: Group) -> pd.Series:
    """True for the rows of `df` that belong to the group (a missing value is not in it)."""
    mask = np.ones(len(df), dtype=bool)
    for key, value in group.items():
        mask &= (df[key] == value).to_numpy(dtype=bool, na_value=False)
    return pd.Series(mask, index=df.index)


def group_ids(core: pd.DataFrame, group: Group, year: int) -> pd.Index:
    """Response ids of the group in one survey year (to filter the 2026 detail tables)."""
    rows = core[(core["year"] == year) & in_group(core, group)]
    return pd.Index(rows["response_id"])


def group_label(group: Group) -> str:
    """The group in words, for captions. Role names hold commas, so the parts are joined with
    semicolons."""
    if not group:
        return ALL_DEVELOPERS
    words = {
        "exp_band": "{} years of coding",
        "age_band": "aged {}",
        "role": "{}",
        "country": "{}",
    }
    return "; ".join(words[key].format(group[key]) for key in FILTERS if key in group)


def series_colours(group: Group) -> dict[str, str]:
    """Your group in blue and all developers in grey; with no filter, everyone in blue."""
    if not group:
        return {ALL_DEVELOPERS: BLUE}
    return {YOUR_GROUP: BLUE, ALL_DEVELOPERS: GREY}


# --- Formatting shared by the cards -------------------------------------------


Tone = Literal["blue", "orange", "off"]


def number(value: Any) -> float | None:
    """`value` as a float, or None when there is no value (None, NaN, pd.NA, infinity)."""
    if value is None or pd.isna(value):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def pct(share: Any) -> str:
    """A share as a whole percent; a dash when there is no value."""
    value = number(share)
    return "—" if value is None else f"{round(value * 100)}%"


def points(change: Any) -> float | None:
    """A change in shares in percentage points, rounded as the card shows it."""
    value = number(change)
    # adding 0.0 turns -0.0 into 0.0
    return None if value is None else round(value * 100, 1) + 0.0


def pts(change: Any, versus: str) -> str | None:
    """A change in shares as percentage points; None (no delta) when there is no value. A
    negative delta must start with a plain minus for Streamlit to draw a down arrow; a change
    that rounds to zero has no sign."""
    value = points(change)
    if value is None:
        return None
    return f"{value:{'+' if value else ''}.1f} pts vs {versus}"


def tone(change: Any, worse: Literal["up", "down"]) -> Tone:
    """Orange when the change goes the worrying way (`worse`), blue otherwise, and grey ("off")
    when it rounds to zero or there is no value."""
    value = points(change)
    if not value:
        return "off"
    worrying = value > 0 if worse == "up" else value < 0
    return "orange" if worrying else "blue"


def delta(change: Any, versus: str, worse: Literal["up", "down"]) -> dict[str, Any]:
    """Keyword arguments for st.metric: the change, its colour and its arrow (none when grey)."""
    colour = tone(change, worse)
    return {
        "delta": pts(change, versus),
        "delta_color": colour,
        "delta_arrow": "off" if colour == "off" else "auto",
    }
