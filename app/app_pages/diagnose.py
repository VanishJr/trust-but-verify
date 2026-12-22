"""Diagnose: why do developers hold back, and how do they check AI output?

Squiggle level 2: the cards compare your group with all developers on one answer of three
questions of the last survey; the tabs show the whole question behind each card.
"""

import pandas as pd
import plotly.express as px
import streamlit as st

# MIN_GROUP from utils, as on Act and Info: the boundary tests that move it then move these
# texts too
from utils import (
    ALL_DEVELOPERS,
    ALL_LEVELS,
    AVOID_LABELS,
    DIAGNOSE_TITLE,
    MIN_GROUP,
    TASK_MEASURES,
    TRUST_LEVELS,
    YOUR_GROUP,
    Group,
    avoid_shares,
    counted,
    delta,
    group_label,
    load_data,
    pct,
    sentence,
    series_colours,
    side_by_side,
    sidebar_filters,
    task_shares,
    verify_shares,
)

FEAR = AVOID_LABELS["Concern over losing job skills or training an AI to replace you"]
AS_IS = "Use as-is"
CARD_TASK = "Implementation"
TASK_TITLES = {
    "useful": "Share of AI users who find AI useful, by task",
    "less satisfying": "Share of AI users less satisfied since using AI, by task",
}

data = load_data()
core = data["survey_core"]
group = sidebar_filters(core)
label = group_label(group)
year = int(core["year"].max())

st.title(DIAGNOSE_TITLE)
who = f"{sentence(label)} compared with all developers" if group else "All developers"
st.caption(
    f"Stack Overflow Developer Survey {year} respondents. These questions were asked in {year} "
    f"only, so there is no change over time. {who}."
)


def share(frame: pd.DataFrame, column: str, key: str) -> float | None:
    """One answer's share, or None when the frame is empty (too few answers)."""
    return None if frame.empty else frame.set_index(column)["share"].get(key)


def too_few(n: int, where: str = "") -> str:
    return (
        f"No bars: your group ({label}) has {counted(n, 'answer')}{where}, fewer than "
        f"{MIN_GROUP}. Only all developers are shown."
    )


def balance(who: Group, name: str) -> str:
    """The other side of the satisfaction question for one group: in how many tasks more said
    their satisfaction improved than decreased, and the two shares for the card's task."""
    more = task_shares(data, who, "more satisfying").set_index("task")["share"]
    less = task_shares(data, who, "less satisfying").set_index("task")["share"]
    text = f"{name}: {(more > less).sum()} of {len(more)} tasks"
    if CARD_TASK in more.index:
        text += f" ({CARD_TASK.lower()}: {pct(more[CARD_TASK])} against {pct(less[CARD_TASK])})"
    return text


def compared(mine: pd.DataFrame) -> str:
    """Who the bars show: your group only when its bars are drawn."""
    return "your group and all developers" if group and not mine.empty else "all developers"


def grouped_bars(mine: pd.DataFrame, everyone: pd.DataFrame, by: str, title: str, subtitle: str):
    """Your group against all developers, a pair of bars per answer (your group on top),
    answers sorted by all developers (largest on top). The title says what and when, the
    subtitle who."""
    order = everyone.sort_values("share", ascending=False)[by].tolist()
    bars = side_by_side(mine, everyone, group)
    pairs = bars["series"].nunique()
    fig = px.bar(
        bars,
        x="share",
        y=by,
        color="series",
        orientation="h",
        barmode="group",
        color_discrete_map=series_colours(group),
        category_orders={by: order, "series": [ALL_DEVELOPERS, YOUR_GROUP]},
        custom_data=["series", "n"],
        title=title,
        template="plotly_white",
    )
    fig.update_traces(
        texttemplate="%{x:.1%}",
        textposition="outside",
        cliponaxis=False,
        marker_line_width=0,
        hovertemplate="%{customdata[0]}, %{y}: %{x:.1%} (%{customdata[1]:,} answers)"
        "<extra></extra>",
    )
    # the height follows the number of bars; a small legend on top when there are two series
    fig.update_layout(
        title_x=0,
        title_subtitle_text=subtitle,
        height=180 + 34 * pairs * len(order),
        margin={"t": 110, "b": 10},
        bargap=0.3,
        bargroupgap=0.05,
        showlegend=pairs > 1,
        legend={
            "title": None,
            "orientation": "h",
            "x": 0,
            "y": 1.0,
            "yanchor": "bottom",
            "traceorder": "reversed",  # your group first, as in the bars
        },
    )
    # room on the right for the labels of the longest bars
    fig.update_xaxes(visible=False, range=[0, bars["share"].max() * 1.15])
    fig.update_yaxes(title=None, showgrid=False)
    return fig


# Cards -- your group against all developers on one answer of each question

avoid_mine, n_avoid = avoid_shares(data, group)
avoid_all, n_avoid_all = avoid_shares(data, {})
steps_mine, n_steps = verify_shares(data, group, None)
steps_all, n_steps_all = verify_shares(data, {}, None)
tasks_n = task_shares(data, group, "less satisfying", min_n=0).set_index("task")["n"]
improved = [
    share(task_shares(data, who, "more satisfying"), "task", CARD_TASK) for who in (group, {})
]
improved_note = (
    f"It improved for {pct(improved[0])} of your group and {pct(improved[1])} of all developers."
    if group
    else f"It improved for {pct(improved[1])}."
)
# card labels break onto a second line ("  \n" in Markdown), so they fit a card in windows
# from about 1180 px wide
cards = [
    (
        "Avoid AI mainly for fear  \nof losing skills",
        share(avoid_mine, "answer", FEAR),
        share(avoid_all, "answer", FEAR),
        n_avoid,
        "Named fear of losing job skills or of training an AI to replace them as the main "
        "reason to avoid AI, among those who answered the question.",
    ),
    (
        "Sometimes use AI output  \nas-is",
        share(steps_mine, "step", AS_IS),
        share(steps_all, "step", AS_IS),
        n_steps,
        'Ticked "Use as-is" among the steps taken before using an AI answer (several '
        "allowed; among all developers, most who ticked it also ticked a checking step). Base: "
        "those who answered the trust and the steps questions.",
    ),
    (
        f"Find {CARD_TASK.lower()} less  \nsatisfying with AI",
        share(task_shares(data, group, "less satisfying"), "task", CARD_TASK),
        share(task_shares(data, {}, "less satisfying"), "task", CARD_TASK),
        int(tasks_n.get(CARD_TASK, 0)),
        f"Satisfaction with {CARD_TASK.lower()} somewhat or greatly decreased since using AI, "
        f"among AI users who answered. {improved_note}",
    ),
]
for col, (title, mine, everyone, n, definition) in zip(st.columns(3), cards, strict=True):
    change = mine - everyone if group and mine is not None and everyone is not None else None
    col.metric(
        title,
        pct(mine),
        # higher than all developers needs attention for all three answers
        **delta(change, ALL_DEVELOPERS.lower(), "up"),
        border=True,
        height="stretch",
        help=definition if mine is not None else f"Fewer than {MIN_GROUP} answers ({n:,}).",
    )

# Tabs -- the whole question behind each card

tab_avoid, tab_steps, tab_tasks = st.tabs(["Reasons to avoid", "Checking by trust", "Tasks"])

with tab_avoid:
    if group and avoid_mine.empty:
        st.warning(too_few(n_avoid))
    fig = grouped_bars(
        avoid_mine.assign(n=n_avoid),
        avoid_all.assign(n=n_avoid_all),
        "answer",
        f"Main reason to avoid AI at work or school, {year}",
        sentence(compared(avoid_mine)),
    )
    st.plotly_chart(fig, width="stretch")
    counts = (
        f"your group {n_avoid:,}, all developers {n_avoid_all:,}" if group else f"{n_avoid_all:,}"
    )
    st.caption(f"One answer each. Base: everyone who answered the question ({counts}).")

with tab_steps:
    choice = st.selectbox("Trust in AI", [ALL_LEVELS, *TRUST_LEVELS.values()], key="trust_level")
    level = next((full for full, short in TRUST_LEVELS.items() if short == choice), None)
    mine, n_mine = verify_shares(data, group, level)
    everyone, n_all = verify_shares(data, {}, level)
    if group and mine.empty:
        st.warning(too_few(n_mine, "" if level is None else " at this trust level"))
    if level is None:
        who_trusts = sentence(compared(mine))
    else:
        who_trusts = f"Developers who {choice[:1].lower()}{choice[1:]}"
        who_trusts += f": {compared(mine)}" if group else ""
    fig = grouped_bars(
        mine.assign(n=n_mine),
        everyone.assign(n=n_all),
        "step",
        f"Steps taken before using AI output, {year}",
        who_trusts,
    )
    st.plotly_chart(fig, width="stretch")
    counts = f"your group {n_mine:,}, all developers {n_all:,}" if group else f"{n_all:,}"
    st.caption(
        "Several steps allowed. Base: those who answered the trust question and the steps "
        f'question ({counts}); those who ticked "I do not use AI tools" stay in the base.'
    )

with tab_tasks:
    name = st.segmented_control(
        "Measure",
        list(TASK_MEASURES),
        default=list(TASK_MEASURES)[0],
        required=True,
        key="task_measure",
    )
    measure = TASK_MEASURES[name]
    mine, everyone = task_shares(data, group, measure), task_shares(data, {}, measure)
    if group and mine.empty:
        st.warning(
            f"No bars for your group ({label}): fewer than {MIN_GROUP} answers for every "
            "task. Only all developers are shown."
        )
    fig = grouped_bars(
        mine, everyone, "task", f"{TASK_TITLES[measure]}, {year}", sentence(compared(mine))
    )
    st.plotly_chart(fig, width="stretch")
    missing = sorted(set(everyone["task"]) - set(mine["task"])) if group and not mine.empty else []
    note = (
        f" No bar for your group for {', '.join(missing)}: fewer than {MIN_GROUP} answers."
        if missing
        else ""
    )
    useful = ' "Not applicable" stays in the base.' if measure == "useful" else ""
    other_side = ""
    if measure == "less satisfying":
        # the other side of the question, as the notebook says: more often it improved
        sides = [balance({}, "all developers")]
        if group and not mine.empty:
            sides.append(balance(group, "your group"))
        other_side = (
            " Tasks where more AI users said their satisfaction improved than decreased, "
            f"{'; '.join(sides)}."
        )
    st.caption(f"Base: AI users who answered the item for each task.{useful}{other_side}{note}")
