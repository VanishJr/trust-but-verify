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

from trust_but_verify.mappings import load_iso3
from trust_but_verify.metrics import MIN_GROUP, use_share, user_trend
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
    year, the year the 2026-only pages use, and need at least MIN_GROUP respondents there."""
    latest = core[core["year"] == core["year"].max()]
    roles, countries = latest["role"].value_counts(), latest["country"].value_counts()
    choices = {
        "exp_band": [str(band) for band in core["exp_band"].cat.categories],
        "age_band": [str(band) for band in core["age_band"].cat.categories],
        "role": sorted(roles[roles >= MIN_GROUP].index),
        "country": sorted(countries[countries >= MIN_GROUP].index),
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
    st.sidebar.caption(f"{sentence(group_label(group))}. Respondents in {year}: {n:,}")
    return group


def _same_role(roles: pd.Series, role: str) -> np.ndarray:
    """True where `roles` holds `role`; earlier surveys wrote some role names with other
    capitals ("Senior Executive (C-Suite, VP, etc.)"), which are the same role."""
    names = [name for name in roles.dropna().unique() if name.casefold() == role.casefold()]
    return roles.isin(names).to_numpy(dtype=bool, na_value=False)


def in_group(df: pd.DataFrame, group: Group) -> pd.Series:
    """True for the rows of `df` that belong to the group (a missing value is not in it)."""
    mask = np.ones(len(df), dtype=bool)
    for key, value in group.items():
        if key == "role":
            mask &= _same_role(df[key], value)
        else:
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


def counted(n: int, noun: str) -> str:
    """A count with its noun: "1 answer", "1,234 answers"."""
    return f"{n:,} {noun}" if n == 1 else f"{n:,} {noun}s"


def sentence(text: str) -> str:
    """`text` with a capital first letter, to start a sentence ("aged 65+" -> "Aged 65+")."""
    return text[:1].upper() + text[1:]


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
    # half up, as Plotly's ".0%" labels, so a card and a chart show the same whole percent
    return "—" if value is None else f"{math.floor(value * 100 + 0.5)}%"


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


# --- Monitor: use, favourable and distrust ----------------------------------
# Bases as in the notebook: use among everyone who answered the AI-use question; favourable
# and distrust among current AI users who answered those questions.

MEASURES = {"Use AI": "use", "Favourable": "favourable", "Distrust": "distrust"}
MEASURE_TITLES = {
    "use": "Share who use AI tools",
    "favourable": "Share of AI users favourable toward using AI tools",
    "distrust": "Share of AI users who distrust AI output",
}
# the direction of a change that needs attention
WORSE: dict[str, Literal["up", "down"]] = {"use": "down", "favourable": "down", "distrust": "up"}
ISO3 = load_iso3()


def _shares(core: pd.DataFrame, measure: str, by: list[str], min_n: int) -> pd.DataFrame:
    """The measure by year (and `by`) on its notebook base: columns year, *by, n, share."""
    if measure == "use":
        return use_share(core, by, min_n)
    return user_trend(core, measure, by, min_n)


def trend(core: pd.DataFrame, measure: str, group: Group) -> pd.DataFrame:
    """The group's measure by year (columns year, n, share), years with at least MIN_GROUP
    answers only."""
    return _shares(core[in_group(core, group)], measure, [], MIN_GROUP)


def answers(core: pd.DataFrame, measure: str, group: Group, year: int) -> int:
    """How many in the group answered the measure's question in `year` (for the warnings)."""
    counts = _shares(core[in_group(core, group)], measure, [], 0).set_index("year")["n"]
    return int(counts.get(year, 0))


def role_missing(core: pd.DataFrame, group: Group, year: int) -> bool:
    """True when the group's role name was not used in the `year` survey (roles were renamed
    over the years; the role list holds the last year's names)."""
    role = group.get("role")
    return role is not None and not _same_role(core.loc[core["year"] == year, "role"], role).any()


def why_missing(core: pd.DataFrame, measure: str, group: Group, years: list[int]) -> str:
    """Why the group has no value in `years`, for warnings and captions: the survey did not
    use the group's role name, or fewer than MIN_GROUP answered (with the counts)."""
    renamed = [year for year in years if role_missing(core, group, year)]
    small = [year for year in years if year not in renamed]
    reasons = []
    if renamed:
        listed = ", ".join(str(year) for year in renamed)
        reasons.append(f"the survey did not use the role name “{group['role']}” in {listed}")
    if small:
        counts = ", ".join(f"{answers(core, measure, group, year):,} in {year}" for year in small)
        reasons.append(f"fewer than {MIN_GROUP} answers ({counts})")
    return "; ".join(reasons)


def latest_year(core: pd.DataFrame, measure: str) -> int:
    """The last survey year that asked the measure's question."""
    column = "ai_user" if measure == "use" else measure
    return int(core.loc[core[column].notna(), "year"].max())


def by_band(
    core: pd.DataFrame,
    measure: str,
    breakdown: Literal["exp_band", "age_band"],
    group: Group,
) -> pd.DataFrame:
    """The measure in its latest year by band (columns band, n, share, in_group), among
    developers who match the group's other filters. Bands keep their order; bands under
    MIN_GROUP are dropped. in_group marks the group's own band, or every band when the group
    does not filter on `breakdown`."""
    others = {key: value for key, value in group.items() if key != breakdown}
    year = latest_year(core, measure)
    rows = core[(core["year"] == year) & in_group(core, others)]
    out = _shares(rows, measure, [breakdown], MIN_GROUP).drop(columns="year")
    out = out.rename(columns={breakdown: "band"})
    out["band"] = out["band"].astype(str)
    out["in_group"] = out["band"].eq(group[breakdown]) if breakdown in group else True
    return out


def by_country(core: pd.DataFrame, measure: str, group: Group) -> pd.DataFrame:
    """The measure in its latest year by country (columns country, iso3, n, share, chosen),
    among developers who match the group's other filters; countries with at least MIN_GROUP
    answers and an ISO-3 code. chosen marks the group's country."""
    others = {key: value for key, value in group.items() if key != "country"}
    year = latest_year(core, measure)
    rows = core[(core["year"] == year) & in_group(core, others)]
    out = _shares(rows, measure, ["country", "iso2"], MIN_GROUP)
    out["iso3"] = out["iso2"].map(ISO3)
    out = out.dropna(subset=["iso3"]).reset_index(drop=True)
    out["chosen"] = out["country"].eq(group.get("country")).to_numpy(dtype=bool, na_value=False)
    return out[["country", "iso3", "n", "share", "chosen"]]


def topic_trend(
    topics: pd.DataFrame, economies: pd.DataFrame, names: list[str], per_million: bool
) -> pd.DataFrame:
    """World pushers per GitHub topic and quarter (columns topic, period, quarter, value), every
    quarter of the data for each topic in `names` order; a quarter where the topic is not
    listed counts as 0. per_million: pushers per million world git pushes."""
    periods = sorted(topics["period"].unique())
    wide = topics[topics["topic"].isin(names)].pivot_table(
        index="period", columns="topic", values="num_pushers"
    )
    wide = wide.reindex(index=periods, columns=names).fillna(0)
    if per_million:
        pushes = economies.groupby("period")["git_pushes"].sum().astype(float)
        wide = wide.div(pushes.reindex(periods), axis=0) * 1e6
    out = wide.reset_index().melt(id_vars="period", var_name="topic", value_name="value")
    out["quarter"] = pd.PeriodIndex(out["period"], freq="Q").to_timestamp()
    return out[["topic", "period", "quarter", "value"]].reset_index(drop=True)


def side_by_side(mine: pd.DataFrame, everyone: pd.DataFrame, group: Group) -> pd.DataFrame:
    """One frame for a chart: all developers, plus your group when there is one with data."""
    parts = [everyone.assign(series=ALL_DEVELOPERS)]
    if group and not mine.empty:
        parts.append(mine.assign(series=YOUR_GROUP))
    return pd.concat(parts, ignore_index=True)


def quarter_label(period: str) -> str:
    """ "2026Q2" -> "2026 Q2"."""
    return period.replace("Q", " Q")


# --- Diagnose: the last survey's questions on avoiding AI, checking its output and tasks ----
# Asked in the last survey year only. Definitions and bases as in the notebook (Q4, Q5, Q7).

# the main reason to avoid AI (one answer each), with short labels
AVOID_LABELS = {
    "Concern over losing job skills or training an AI to replace you": (
        "Fear of losing skills or being replaced"
    ),
    "I do not avoid using AI at work or school": "I do not avoid AI",
    "Moral or ethical concerns": "Moral or ethical concerns",
    "Issues with privacy or security": "Privacy or security",
    "Environmental concerns": "Environmental concerns",
    "Difficulty or lack of training": "Difficulty or lack of training",
    "Other, please specify:": "Other",
}
# trust levels from least to most trust, with the notebook's short labels; "Not sure" is left
# out of the choices (too few answers) but stays in the base of all levels
TRUST_LEVELS = {
    "I do not trust it for most work tasks": "Do not trust it for most work tasks",
    "I trust it for low-risk work tasks only": "Trust it for low-risk tasks only",
    "I trust it when I can easily verify the output": "Trust it when the output is easy to verify",
    "I trust it for many tasks, but not important work decisions": (
        "Trust it for many tasks, not important decisions"
    ),
    "I trust it for many tasks, including important work decisions": (
        "Trust it for many tasks, incl. important decisions"
    ),
}
ALL_LEVELS = "All levels"
# steps taken before using an AI answer (several each); "I do not use AI tools." is not a step,
# but those who ticked it stay in the base
STEPS = [
    "Run it locally",
    "Compare against codebase context",
    "Inspect tests/security implications",
    "Read official docs",
    "Use as-is",
    "Search Stack Overflow",
    "Ask a coworker",
]
NOT_A_STEP = "I do not use AI tools."
TASKS = {
    "design": "Design",
    "implementation": "Implementation",
    "review": "Review",
    "debugging_refactoring": "Debugging/refactoring",
    "documentation": "Documentation",
    "architecture_exploration": "Architecture exploration",
    "communication": "Communication",
}
TASK_MEASURES = {"Useful": "useful", "Less satisfying": "less satisfying"}
# the answers each task measure counts ("Not applicable" stays in the base of useful);
# "more satisfying" is the other side of the satisfaction question, for the notes
TASK_ANSWERS = {
    "useful": ("impact", ["Useful", "Very useful"]),
    "less satisfying": ("sat", ["Somewhat decreased", "Greatly decreased"]),
    "more satisfying": ("sat", ["Somewhat improved", "Greatly improved"]),
}


def _last_year(data: dict[str, pd.DataFrame], group: Group) -> pd.DataFrame:
    """The group's rows of the last survey's own table (survey_2026)."""
    core = data["survey_core"]
    ids = group_ids(core, group, int(core["year"].max()))
    wide = data["survey_2026"]
    return wide[wide["response_id"].isin(ids)]


def avoid_shares(data: dict[str, pd.DataFrame], group: Group) -> tuple[pd.DataFrame, int]:
    """Share naming each main reason to avoid AI (columns answer, share; short labels, every
    answer listed), among the group's members who answered; and how many answered. Empty
    when fewer than MIN_GROUP answered."""
    answers = _last_year(data, group)["avoid"].dropna().astype(str)
    n = len(answers)
    if n < MIN_GROUP:
        return pd.DataFrame(columns=["answer", "share"]), n
    shares = answers.map(AVOID_LABELS).value_counts(normalize=True)
    shares = shares.reindex(list(AVOID_LABELS.values()), fill_value=0.0)
    return shares.rename_axis("answer").reset_index(name="share"), n


def verify_shares(
    data: dict[str, pd.DataFrame], group: Group, level: str | None
) -> tuple[pd.DataFrame, int]:
    """Share who took each step before using an AI answer (columns step, share), among the
    group's members who answered the trust question and the steps question, at one trust
    level (None: all levels); and how many that is. Empty when fewer than MIN_GROUP."""
    trust = _last_year(data, group)[["response_id", "trust_2026"]].dropna()
    if level is not None:
        trust = trust[trust["trust_2026"].astype(str) == level]
    multi = data["survey_2026_multi"]
    steps = multi[
        (multi["question"] == "verify_steps") & multi["response_id"].isin(trust["response_id"])
    ]
    n = steps["response_id"].nunique()
    if n < MIN_GROUP:
        return pd.DataFrame(columns=["step", "share"]), n
    picked = steps.drop_duplicates(["response_id", "option"])["option"].astype(str)
    shares = (picked.value_counts() / n).reindex(STEPS, fill_value=0.0)
    return shares.rename_axis("step").reset_index(name="share"), n


def task_shares(
    data: dict[str, pd.DataFrame], group: Group, measure: str, min_n: int | None = None
) -> pd.DataFrame:
    """Per task, the share giving the measure's answers (columns task, n, share) among the
    group's members who answered that task's item; tasks with at least `min_n` answers
    (default MIN_GROUP)."""
    min_n = MIN_GROUP if min_n is None else min_n
    prefix, counted = TASK_ANSWERS[measure]
    rows = _last_year(data, group)
    out = []
    for task, name in TASKS.items():
        answers = rows[f"{prefix}_{task}"].dropna().astype(str)
        share = answers.isin(counted).mean() if len(answers) else float("nan")
        out.append({"task": name, "n": len(answers), "share": share})
    out = pd.DataFrame(out)
    return out[out["n"] >= min_n].reset_index(drop=True)


# --- Act: coding agents kept, and AI topics on GitHub ---------------------------------------
# Coding agents: asked in the last survey year only. Definitions as in the notebook (Q6): used =
# the agent's users among those who answered the question; kept = its users who also want to
# use it in the next six months ("admired" in the survey). GitHub topics: all of public GitHub,
# so the filters do not apply (Q10).

AGENT_MEASURES = {"Used": "used", "Want to keep using": "kept"}
# the chart shows the agents all developers used most
TOP_AGENTS = 10
TOPICS = ["chatgpt", "llm", "mcp", "ai-agents", "claude-code"]
DEFAULT_TOPICS = ["claude-code", "chatgpt"]
COUNTS = {"Pushers": False, "Per million git pushes": True}


def topics_start(topics: pd.DataFrame) -> str:
    """The first quarter of the GitHub topics chart: the start of the year before the first of
    TOPICS is listed, as the notebook (the quarters before are all zero)."""
    listed = topics.loc[topics["topic"].isin(TOPICS) & topics["num_pushers"].gt(0), "period"]
    year = pd.Period(listed.min(), freq="Q").year - 1
    periods = sorted(topics["period"].unique())
    return next(period for period in periods if pd.Period(period, freq="Q").year >= year)


def _agent_answers(data: dict[str, pd.DataFrame], group: Group, question: str) -> pd.DataFrame:
    """The group's rows of one coding-agent question in the last survey's multi-select table."""
    core, multi = data["survey_core"], data["survey_2026_multi"]
    ids = group_ids(core, group, int(core["year"].max()))
    return multi[(multi["question"] == question) & multi["response_id"].isin(ids)]


def agent_shares(data: dict[str, pd.DataFrame], group: Group) -> tuple[pd.DataFrame, int]:
    """Per coding agent of the question (columns agent, users, used, kept), most users first:
    its users in the group; used, the share who used it among the group's members who answered
    the question; kept, the share of its users who want to keep using it. Also how many in the
    group answered. Empty when fewer than MIN_GROUP answered; kept is missing for an agent with
    fewer than MIN_GROUP users in the group (its own base)."""
    used = _agent_answers(data, group, "agents_used")
    admired = _agent_answers(data, group, "agents_admired")
    n = used["response_id"].nunique()
    if n < MIN_GROUP:
        return pd.DataFrame(columns=["agent", "users", "used", "kept"]), n
    # every agent of the question, also those nobody in the group used
    every = data["survey_2026_multi"].query("question == 'agents_used'")["option"].astype(str)
    users = used["option"].astype(str).value_counts().reindex(every.unique(), fill_value=0)
    keepers = admired["option"].astype(str).value_counts().reindex(users.index, fill_value=0)
    out = pd.DataFrame(
        {
            "agent": users.index,
            "users": users.to_numpy(),
            "used": (users / n).to_numpy(),
            "kept": (keepers / users).where(users >= MIN_GROUP).to_numpy(),
        }
    )
    out = out.sort_values(["users", "agent"], ascending=[False, True], kind="stable")
    return out.reset_index(drop=True), n


def want_left_empty(data: dict[str, pd.DataFrame], group: Group) -> float | None:
    """Share of the group's members who answered the coding-agents question and left the
    want-to-use question empty (they count as keeping no agent); None when fewer than
    MIN_GROUP answered."""
    answered = set(_agent_answers(data, group, "agents_used")["response_id"])
    if len(answered) < MIN_GROUP:
        return None
    wanted = set(_agent_answers(data, group, "agents_want")["response_id"])
    return len(answered - wanted) / len(answered)


# --- Info: where the numbers come from ------------------------------------------------------

REPO_URL = "https://github.com/VanishJr/trust-but-verify"
NOTEBOOK_URL = f"{REPO_URL}/blob/main/notebooks/analysis.ipynb"
# GitHub lists a topic for an economy and quarter only when it has more than this many pushers
# (data/README.md, "Innovation Graph threshold")
GITHUB_LISTING = 100
