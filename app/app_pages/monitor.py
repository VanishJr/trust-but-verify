"""Monitor: how are use of and trust in AI changing?

Squiggle level 1: the cards say what changed for your group; the tabs are sideways views of
the same measure (over time, by group, by country).
"""

import plotly.express as px
import streamlit as st

from trust_but_verify.palette import BLUE, GREY, GREY_TEXT, LIGHT_BLUE, LIGHT_GREY

# MIN_GROUP from utils, as on Act and Info: the boundary tests that move it then move these
# texts too
from utils import (
    ALL_DEVELOPERS,
    FILTERS,
    MEASURE_TITLES,
    MEASURES,
    MIN_GROUP,
    MONITOR_TITLE,
    WORSE,
    YOUR_GROUP,
    by_band,
    by_country,
    delta,
    group_label,
    latest_year,
    load_data,
    pct,
    quarter_label,
    role_missing,
    sentence,
    series_colours,
    side_by_side,
    sidebar_filters,
    topic_trend,
    trend,
    why_missing,
)

# card labels are the switch names (short, so they fit the card); the help gives the definition
CARD_HELP = {
    "use": "Share who use AI tools now, among those who answered the AI-use question.",
    "favourable": "Among current AI users: favourable or very favourable toward using AI tools "
    "in their work (in the new wording, somewhat or very favourable).",
    "distrust": "Among current AI users: somewhat or highly distrust the accuracy of the "
    "output of AI tools.",
}

data = load_data()
core = data["survey_core"]
group = sidebar_filters(core)
label = group_label(group)
year = latest_year(core, "use")
trust_year = latest_year(core, "distrust")

pushers = topic_trend(
    data["gh_topic_world"], data["gh_economy_quarter"], ["claude-code"], per_million=False
)
listed = pushers.loc[pushers["value"].gt(0).idxmax() :]  # from the first listed quarter
listed_last = listed["period"].iloc[-1]

st.title(MONITOR_TITLE)
who = f"{sentence(label)} against all developers" if group else "All developers"
st.caption(
    f"Stack Overflow Developer Survey respondents. {who}: {year} compared with {year - 1}; "
    f"distrust {trust_year} with {trust_year - 1}, as the {year} survey did not ask the trust "
    f"question. The {year} survey worded the use and attitude questions differently, so their "
    "latest step crosses a change in the question. The small charts in the cards show each "
    f"measure by year, and claude-code pushers by quarter up to {quarter_label(listed_last)} "
    "(public GitHub, not filtered)."
)

# Cards -- the 5-second test: the group's latest value, its change and its trend

cols = st.columns(4)
for col, (name, measure) in zip(cols, MEASURES.items(), strict=False):
    last = latest_year(core, measure)
    shares = trend(core, measure, group).set_index("year")["share"]
    now, before = shares.get(last), shares.get(last - 1)
    change = None if now is None or before is None else now - before
    if now is None:
        note = f"{sentence(why_missing(core, measure, group, [last]))}."
    else:
        note = CARD_HELP[measure]
    col.metric(
        f"{name}, {last}",
        pct(now),
        **delta(change, str(last - 1), WORSE[measure]),
        border=True,
        height="stretch",
        # a single point would read as "no change"
        chart_data=shares.tolist() if now is not None and len(shares) > 1 else None,
        chart_type="area",
        help=note,
    )

# grey: all of GitHub is context, not your group
cols[-1].metric(
    f"claude-code, {quarter_label(listed_last)}",
    f"{listed['value'].iloc[-1]:,.0f}",
    delta_color="off",
    border=True,
    height="stretch",
    chart_data=listed["value"].tolist(),
    chart_type="area",
    help="Developers who pushed to public repositories with the claude-code topic, world total "
    "per quarter (GitHub Innovation Graph). An economy counts only when enough of its "
    "developers use the topic, so the total is a lower bound. The filters do not apply.",
)

# Tabs -- one measure, three sideways views

choice = st.segmented_control(
    "Measure", list(MEASURES), default=list(MEASURES)[0], required=True, key="measure"
)
measure = MEASURES[choice]
last = latest_year(core, measure)
title = MEASURE_TITLES[measure]
tab_time, tab_group, tab_country = st.tabs(["Over time", "By group", "By country"])

with tab_time:
    mine, everyone = trend(core, measure, group), trend(core, measure, {})
    missing = sorted(set(everyone["year"]) - set(mine["year"])) if group else []
    if group and mine.empty:
        st.warning(
            f"No line for your group ({label}): {why_missing(core, measure, group, missing)}. "
            "Only all developers are shown."
        )
    lines = side_by_side(mine, everyone, group)
    focus = YOUR_GROUP if group else ALL_DEVELOPERS
    first, end = everyone["year"].min(), everyone["year"].max()
    both = "your group and all developers" if group and not mine.empty else "all developers"
    fig = px.line(
        lines,
        x="year",
        y="share",
        color="series",
        color_discrete_map=series_colours(group),
        category_orders={"series": [ALL_DEVELOPERS, YOUR_GROUP]},  # your group on top
        markers=True,
        custom_data=["series", "n"],
        title=f"{title}, {first}–{end}",
        template="plotly_white",
    )
    fig.update_traces(
        line_width=1.5,
        hovertemplate="%{customdata[0]}, %{x}: %{y:.1%} (%{customdata[1]:,} answers)"
        "<extra></extra>",
    )
    fig.update_traces(line_width=3, selector={"name": focus})  # thicker focus line
    # end labels; the higher line's label is nudged up and the lower one's down, so two lines
    # that end close together keep readable labels
    ends = lines.sort_values("year").groupby("series").tail(1).sort_values("share")
    for shift, (_, end_point) in zip([-7, 7], ends.iterrows(), strict=False):
        fig.add_annotation(
            x=end_point["year"],
            y=end_point["share"],
            text=end_point["series"],
            showarrow=False,
            xanchor="left",
            xshift=8,
            yshift=shift if len(ends) > 1 else 0,
            font={"color": BLUE if end_point["series"] == focus else GREY_TEXT},
        )
    fig.update_layout(
        showlegend=False, title_x=0, title_subtitle_text=sentence(both), margin={"r": 120, "t": 90}
    )
    fig.update_xaxes(title=None, showgrid=False, tickvals=everyone["year"].tolist())
    fig.update_yaxes(title=None, showgrid=False, tickformat=".0%", rangemode="tozero")
    st.plotly_chart(fig, width="stretch")
    if missing and not mine.empty:
        why = why_missing(core, measure, group, missing)
        st.caption(f"Some years have no point for your group: {why}.")

with tab_group:
    name = st.segmented_control(
        "Breakdown",
        [FILTERS["exp_band"], FILTERS["age_band"]],
        default=FILTERS["exp_band"],
        required=True,
        key="breakdown",
    )
    breakdown = "exp_band" if name == FILTERS["exp_band"] else "age_band"
    others = {key: value for key, value in group.items() if key != breakdown}
    among = group_label(others) if others else "all developers"
    population = f"Developers who match your other filters: {among}" if others else "All developers"
    bars = by_band(core, measure, breakdown, group)
    if bars.empty:
        if role_missing(core, others, last):
            why = why_missing(core, measure, others, [last])
        else:
            why = f"fewer than {MIN_GROUP} answers in every band in {last}"
        st.warning(f"No bars for developers who match your other filters ({among}): {why}.")
    else:
        # your band (every band when you do not filter on it) blue, the other bands grey
        bars["focus"] = bars["in_group"].map({True: YOUR_GROUP, False: "Other bands"})
        fig = px.bar(
            bars,
            x="share",
            y="band",
            orientation="h",
            color="focus",
            color_discrete_map={YOUR_GROUP: BLUE, "Other bands": GREY},
            category_orders={"band": bars["band"].tolist()},
            custom_data=["n"],
            title=f"{title}, by {name.lower()}, {last}",
            template="plotly_white",
        )
        fig.update_traces(
            texttemplate="%{x:.0%}",
            textposition="outside",
            cliponaxis=False,
            marker_line_width=0,
            hovertemplate="%{y}: %{x:.1%} (%{customdata[0]:,} answers)<extra></extra>",
        )
        # the height follows the number of bars, so a lone bar stays a bar
        fig.update_layout(
            showlegend=False,
            title_x=0,
            title_subtitle_text=population,
            bargap=0.35,
            height=160 + 70 * len(bars),
            margin={"t": 90, "b": 10},
        )
        fig.update_xaxes(visible=False)
        fig.update_yaxes(title=None, showgrid=False, type="category")
        st.plotly_chart(fig, width="stretch")
        # every band without a bar, the group's own band too
        bands = [str(band) for band in core[breakdown].cat.categories]
        left_out = [band for band in bands if band not in set(bars["band"])]
        if left_out:
            st.caption(
                f"No bar for {', '.join(left_out)}: fewer than {MIN_GROUP} answers in {last}."
            )

with tab_country:
    others = {key: value for key, value in group.items() if key != "country"}
    among = group_label(others) if others else "all developers"
    population = f"Developers who match your other filters: {among}" if others else "All developers"
    # the chosen country last, so its outline is drawn on top
    countries = by_country(core, measure, group).sort_values("chosen", kind="stable")
    if countries.empty:
        if role_missing(core, others, last):
            why = why_missing(core, measure, others, [last])
        else:
            why = f"no country has {MIN_GROUP} answers in {last}"
        st.warning(f"No map for developers who match your other filters ({among}): {why}.")
    else:
        fig = px.choropleth(
            countries,
            locations="iso3",
            locationmode="ISO-3",
            color="share",
            color_continuous_scale=[LIGHT_BLUE, BLUE],
            hover_name="country",
            custom_data=["n"],
            title=f"{title}, by country, {last}",
            template="plotly_white",
        )
        fig.update_traces(
            hovertemplate="%{hovertext}: %{z:.1%} (%{customdata[0]:,} answers)<extra></extra>",
            marker_line_color=[GREY_TEXT if c else LIGHT_GREY for c in countries["chosen"]],
            marker_line_width=[2 if c else 0.5 for c in countries["chosen"]],
        )
        fig.update_geos(
            showframe=False,
            projection_type="natural earth",
            landcolor="white",
            showcountries=True,
            countrycolor=LIGHT_GREY,
            showcoastlines=False,
            lataxis_range=[-60, 90],
        )
        # a colour scale needs a few countries to mean anything; with one or two, name them
        few = len(countries) < 3
        fig.update_layout(
            title_x=0,
            title_subtitle_text=population,
            height=520,
            margin={"l": 0, "r": 0, "b": 0},
            coloraxis_showscale=not few,
            coloraxis_colorbar={"title": None, "tickformat": ".0%", "thickness": 15, "len": 0.6},
        )
        st.plotly_chart(fig, width="stretch")
        if few:
            shown = ", ".join(f"{row.country} {pct(row.share)}" for row in countries.itertuples())
            note = f"Countries with at least {MIN_GROUP} answers: {shown}."
        else:
            note = f"Countries with at least {MIN_GROUP} answers: {len(countries)}."
        if "country" in group:
            chosen = group["country"]
            if countries["chosen"].any():
                note += f" {chosen} is outlined."
            else:
                note += f" {chosen} has fewer than {MIN_GROUP} answers here."
        st.caption(note)
