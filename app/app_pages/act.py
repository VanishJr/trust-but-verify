"""Act: which AI tools do developers keep?

Squiggle level 3: from use and trust to the tools themselves. The cards name the coding agent
your group uses most and the one it keeps best; the tabs compare the agents with all
developers, and show how AI topics grew on GitHub (all of public GitHub, not filtered).
"""

import pandas as pd
import plotly.express as px
import streamlit as st

from trust_but_verify.palette import BLUE, GREY, GREY_TEXT

# MIN_GROUP from utils: the page's text and checks then follow the same line as the utils
# functions (the boundary tests move it there)
from utils import (
    ACT_TITLE,
    AGENT_MEASURES,
    ALL_DEVELOPERS,
    COUNTS,
    DEFAULT_TOPICS,
    MIN_GROUP,
    TOP_AGENTS,
    TOPICS,
    YOUR_GROUP,
    agent_shares,
    group_label,
    load_data,
    pct,
    quarter_label,
    sentence,
    series_colours,
    side_by_side,
    sidebar_filters,
    topic_trend,
    topics_start,
    want_left_empty,
)

AGENT_TITLES = {
    "used": "Share who used each coding agent",
    "kept": "Share of each agent's users who want to keep using it",
}
CARD_TOPIC = "ai-agents"
TOPICS_NOTE = "Public GitHub, world total; the sidebar filters do not apply"

data = load_data()
core = data["survey_core"]
group = sidebar_filters(core)
label = group_label(group)
year = int(core["year"].max())

topics, economies = data["gh_topic_world"], data["gh_economy_quarter"]
pushers = topic_trend(topics, economies, [CARD_TOPIC], per_million=False)
pushers = pushers.set_index("period")["value"]
last = pushers.index[-1]
year_before = str(pd.Period(last, freq="Q") - 4)  # the same quarter a year before

st.title(ACT_TITLE)
who = f"{sentence(label)} compared with all developers" if group else "All developers"
st.caption(
    f"Stack Overflow Developer Survey {year} respondents: coding agents used in the past year "
    f"and wanted for the next six months, asked in {year} only. {who}. GitHub Innovation "
    f"Graph: pushers to AI topics on all of public GitHub up to {quarter_label(last)}, not "
    "filtered."
)

# Cards -- the agent your group uses most and the one it keeps best (neutral, grey), and the
# growth of the ai-agents topic on GitHub

mine, n = agent_shares(data, group)
everyone, n_all = agent_shares(data, {})
# a used share needs MIN_GROUP answers in the group, a kept share MIN_GROUP users of the agent
most = None if mine.empty else mine.iloc[0]  # most users first
keepers = mine.dropna(subset=["kept"])
best = None if keepers.empty else keepers.loc[keepers["kept"].idxmax()]
in_your_group = " in your group" if group else ""
# the second agent in each card's help, so a near tie does not read as a clear winner
runner_up_used = runner_up_kept = ""
if len(mine) > 1:
    first, second = mine.iloc[0], mine.iloc[1]
    runner_up_used = (
        f" {first['agent']}: {first['users']:,} users. Next: {second['agent']}, "
        f"{second['users']:,} users ({pct(second['used'])})."
    )
if len(keepers) > 1:
    ranked = keepers.sort_values("kept", ascending=False, kind="stable")
    first, second = ranked.iloc[0], ranked.iloc[1]
    runner_up_kept = (
        f" {first['agent']}: {pct(first['kept'])} of {first['users']:,} users. Next: "
        f"{second['agent']}, {pct(second['kept'])} of {second['users']:,} users."
    )
few = f"Fewer than {MIN_GROUP} answers ({n:,})."
# the same agent among all developers, for comparison; this short text fits beside the delta
all_developers = everyone.set_index("agent")
leader = everyone.iloc[0]
compare = (
    " All: the same share among all developers, who used "
    f"{leader['agent']} most ({pct(leader['used'])})."
    if group
    else ""
)
used_title, kept_title = "Most used coding agent", f"Kept best (agents with {MIN_GROUP}+ users)"
cols = st.columns(3)
if most is None:
    cols[0].metric(used_title, "—", delta_color="off", border=True, height="stretch", help=few)
else:
    cols[0].metric(
        used_title,
        most["agent"],
        f"{pct(most['used'])} used it",
        delta_color="off",
        delta_arrow="off",
        delta_description=f"all: {pct(all_developers.loc[most['agent'], 'used'])}"
        if group
        else None,
        border=True,
        height="stretch",
        help=f"The agent with the most users in the past year, among the {n:,}{in_your_group} "
        f"who answered the question.{runner_up_used}{compare}",
    )
if best is None:
    if n < MIN_GROUP:
        why = few
    else:
        why = (
            f"No agent has at least {MIN_GROUP} users in your group ({n:,} answered the question)."
        )
    cols[1].metric(kept_title, "—", delta_color="off", border=True, height="stretch", help=why)
else:
    cols[1].metric(
        kept_title,
        best["agent"],
        f"{pct(best['kept'])} want to keep it",
        delta_color="off",
        delta_arrow="off",
        delta_description=f"all: {pct(all_developers.loc[best['agent'], 'kept'])}"
        if group
        else None,
        border=True,
        height="stretch",
        help="The agent whose users most often also want to use it in the next six months, "
        f"among agents with at least {MIN_GROUP} users{in_your_group}. An empty answer counts "
        f"as not keeping, so the share is a lower bound.{runner_up_kept}"
        + (" All: the same share among all developers." if group else ""),
    )

# grey: all of GitHub is context, not your group (as Monitor's claude-code card)
listed = pushers.loc[pushers.gt(0).idxmax() :]  # from the first listed quarter
rates = topic_trend(topics, economies, [CARD_TOPIC], per_million=True)
rates = rates.set_index("period")["value"]
pushes = economies.groupby("period")["git_pushes"].sum() / 1e6
growth = pushers[last] / pushers[year_before] if pushers[year_before] else None
rise = (
    f"; per million git pushes the rise is ×{rates[last] / rates[year_before]:.0f}"
    if rates[year_before]
    else ""
)
cols[2].metric(
    f"{CARD_TOPIC}, {quarter_label(last)}",
    f"{pushers[last]:,.0f}",
    None if growth is None else f"×{growth:.0f} vs {quarter_label(year_before)}",
    delta_color="off",
    delta_arrow="off",
    delta_description="not filtered",
    border=True,
    height="stretch",
    chart_data=listed.tolist(),
    chart_type="area",
    help=f"Developers who pushed to public repositories with the {CARD_TOPIC} topic, world "
    f"total per quarter since {quarter_label(listed.index[0])} (GitHub Innovation Graph). An "
    "economy counts only when enough of its developers use the topic, so the total is a lower "
    f"bound. World git pushes grew from {pushes[year_before]:,.0f} to {pushes[last]:,.0f} "
    f"million in the same year{rise}. The filters do not apply.",
)

# Tabs -- the agents behind the cards, and the AI topics on GitHub

tab_agents, tab_topics = st.tabs(["Coding agents", "GitHub topics"])

with tab_agents:
    name = st.segmented_control(
        "Measure",
        list(AGENT_MEASURES),
        default="Want to keep using",
        required=True,
        key="agent_measure",
    )
    measure = AGENT_MEASURES[name]
    # the agents all developers used most, and your group's kept-best agent when it is not
    # among them, so the card's agent has its bars too
    rows = everyone.head(TOP_AGENTS)["agent"].tolist()
    extra = best is not None and best["agent"] not in rows
    if extra:
        rows.append(best["agent"])
    shown = everyone[everyone["agent"].isin(rows)]
    yours = mine[mine["agent"].isin(rows)].dropna(subset=[measure])
    drawn = bool(group) and not yours.empty
    if group and not drawn:
        if n < MIN_GROUP:
            reason = f"{n:,} answered the question, fewer than {MIN_GROUP}"
        else:
            reason = (
                f"no agent has at least {MIN_GROUP} users in your group ({n:,} answered the "
                "question)"
            )
        st.warning(f"No bars for your group ({label}): {reason}. Only all developers are shown.")
    order = shown.sort_values(measure, ascending=False)["agent"].tolist()
    bars = side_by_side(yours.assign(n=n), shown.assign(n=n_all), group)
    pairs = bars["series"].nunique()
    height, top_margin, bottom_margin, bargap = 180 + 34 * pairs * len(order), 110, 10, 0.3
    fig = px.bar(
        bars,
        x=measure,
        y="agent",
        color="series",
        orientation="h",
        barmode="group",
        color_discrete_map=series_colours(group),
        category_orders={"agent": order, "series": [ALL_DEVELOPERS, YOUR_GROUP]},
        custom_data=["series", "users", "n"],
        title=f"{AGENT_TITLES[measure]}, {year}",
        template="plotly_white",
    )
    hover = {
        "used": "%{customdata[0]}, %{y}: %{x:.1%} (%{customdata[1]:,} of %{customdata[2]:,} "
        "who answered)",
        "kept": "%{customdata[0]}, %{y}: %{x:.1%} of %{customdata[1]:,} users",
    }
    fig.update_traces(
        texttemplate="%{x:.1%}",
        textposition="outside",
        cliponaxis=False,
        marker_line_width=0,
        hovertemplate=hover[measure] + "<extra></extra>",
    )
    fig.update_layout(
        title_x=0,
        title_subtitle_text="Your group and all developers" if drawn else "All developers",
        height=height,
        margin={"t": top_margin, "b": bottom_margin},
        bargap=bargap,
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
    # a short note in the place of each missing bar of your group (the upper bar of a pair)
    band = (height - top_margin - bottom_margin) / len(order)
    for agent in rows if drawn else []:
        if agent not in set(yours["agent"]):
            fig.add_annotation(
                x=0,
                y=agent,
                text=f"fewer than {MIN_GROUP} users in your group",
                xanchor="left",
                yshift=band * (1 - bargap) / 4,
                showarrow=False,
                font={"color": GREY_TEXT},
            )
    # room on the right for the labels of the longest bars
    fig.update_xaxes(visible=False, range=[0, bars[measure].max() * 1.15])
    fig.update_yaxes(title=None, showgrid=False)
    st.plotly_chart(fig, width="stretch")

    # whose figures the caption gives: your group's only when its bars are drawn
    if drawn:
        counts = f"your group {n:,}, all developers {n_all:,}"
    else:
        counts = f"all developers {n_all:,}" if group else f"{n_all:,}"
    if measure == "used":
        base = (
            f"Base: everyone who answered the question on coding agents ({counts}), including "
            "those who do not use AI tools at work."
        )
    else:
        left_all = pct(want_left_empty(data, {}))
        if drawn:
            left = f"{pct(want_left_empty(data, group))} of your group and {left_all} of all "
            left += "developers"
        else:
            left = f"{left_all} of all developers" if group else f"{left_all} of those"
        base = (
            "Base: each agent's users. Want to keep: also ticked the agent for the next six "
            "months. An empty answer to that question counts as not keeping, so the shares are "
            f"lower bounds ({left} who answered the agents question left it empty)."
        )
    agents = f"The {TOP_AGENTS} agents all developers used most"
    agents += f", and {best['agent']}, kept best in your group." if extra else "."
    rule = (
        f" A bar for your group needs at least {MIN_GROUP} users of the agent in it."
        if drawn and measure == "kept"
        else ""
    )
    st.caption(f"{base} {agents}{rule}")

with tab_topics:
    chosen = st.multiselect("Topics", TOPICS, default=DEFAULT_TOPICS, key="topics")
    count = st.segmented_control(
        "Count", list(COUNTS), default=list(COUNTS)[0], required=True, key="count"
    )
    per_million = COUNTS[count]
    lines = topic_trend(topics, economies, TOPICS, per_million)
    # from the start of the year before the first of these topics was listed, as the notebook
    lines = lines[lines["period"] >= topics_start(topics)].copy()
    lines["label"] = lines["period"].map(quarter_label)
    first = lines["period"].min()
    what = (
        "Pushers to AI topics per million git pushes"
        if per_million
        else "Pushers to AI topics on GitHub"
    )
    # chosen topics blue and drawn last, on top; the others grey
    order = [t for t in TOPICS if t not in chosen] + [t for t in TOPICS if t in chosen]
    fig = px.line(
        lines,
        x="quarter",
        y="value",
        color="topic",
        color_discrete_map={t: BLUE if t in chosen else GREY for t in TOPICS},
        category_orders={"topic": order},
        custom_data=["label"],
        title=f"{what}, by quarter, {quarter_label(first)}–{quarter_label(last)}",
        template="plotly_white",
    )
    number = "%{y:,.1f}" if per_million else "%{y:,.0f}"
    fig.update_traces(
        line_width=1.5,
        hovertemplate="%{fullData.name}, %{customdata[0]}: " + number + "<extra></extra>",
    )
    for topic in chosen:
        fig.update_traces(line_width=3, selector={"name": topic})  # thicker chosen lines

    # topic names at the line ends; labels of lines that end close together are moved up
    # until they are at least 16 px apart
    height, top_margin, bottom_margin = 520, 90, 40
    high = lines["value"].max() * 1.08
    gap = 16 * high / (height - top_margin - bottom_margin)
    ends = lines[lines["period"] == last].sort_values("value")
    placed = []
    for value in ends["value"]:
        placed.append(max(value, placed[-1] + gap) if placed else value)
    for row, y in zip(ends.itertuples(), placed, strict=True):
        fig.add_annotation(
            x=row.quarter,
            y=y,
            text=row.topic,
            xanchor="left",
            xshift=8,
            showarrow=False,
            font={"color": BLUE if row.topic in chosen else GREY_TEXT},
        )
    fig.update_layout(
        showlegend=False,
        title_x=0,
        title_subtitle_text=TOPICS_NOTE,
        height=height,
        margin={"t": top_margin, "b": bottom_margin, "r": 110},
    )
    # the axis ends at the last quarter; the labels sit in the right margin (Plotly would
    # otherwise stretch the axis to make room for them)
    fig.update_xaxes(
        title=None,
        showgrid=False,
        dtick="M12",
        tickformat="%Y",
        range=[lines["quarter"].min(), lines["quarter"].max()],
    )
    fig.update_yaxes(
        title=None, showgrid=False, tickformat=",", range=[0, max(high, placed[-1] * 1.02)]
    )
    st.plotly_chart(fig, width="stretch")

    st.caption(
        "Not filtered: the GitHub data has no developer groups. GitHub lists a topic for an "
        "economy and quarter only above a size threshold, so the lines are lower bounds; a "
        "quarter where a topic is not listed counts as zero. World git pushes grew from "
        f"{pushes[year_before]:,.0f} million in {quarter_label(year_before)} to "
        f"{pushes[last]:,.0f} million in {quarter_label(last)}, so part of the rise is the "
        "growth of GitHub itself."
    )
