"""Info: where do these numbers come from?

The about page: the two sources, how to read the colours and the filters, the definitions, and
what the numbers do not say. No cards, tabs or filters; every number on it comes from the data
or a constant.
"""

import streamlit as st

# MIN_GROUP from utils: the page's text then follows the same line as the other pages (the
# boundary tests move it there)
from utils import (
    GITHUB_LISTING,
    INFO_TITLE,
    MIN_GROUP,
    NOTEBOOK_URL,
    REPO_URL,
    TOP_AGENTS,
    latest_year,
    load_data,
    quarter_label,
    topics_start,
)

# the attribution the survey's licence asks for, and the two licences (as data/README.md)
SURVEY = "Stack Overflow Developer Survey, Stack Exchange Inc."
ODBL = "[ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/)"
CC0 = "[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)"

data = load_data()
core, topics = data["survey_core"], data["gh_topic_world"]
respondents = core.groupby("year").size()
first, last = respondents.index.min(), respondents.index.max()
quarters = sorted(topics["period"].unique())
distrust_first = core.loc[core["distrust"].notna(), "year"].min()
distrust_last = latest_year(core, "distrust")

st.title(INFO_TITLE)
st.caption("Two public sources, pinned snapshots. Analysis and dashboard by Ivan Logutov.")

# The two sources side by side, in boxes of the same height
survey, github = st.columns(2)
with survey.container(border=True, height="stretch"):
    st.markdown(f"**Stack Overflow Developer Survey, {first}–{last}**")
    st.markdown(
        "What developers say: AI use, attitude to AI, trust in AI output, reasons to avoid AI, "
        "checking AI output, usefulness and satisfaction by task, and coding agents."
    )
    per_year = " · ".join(f"{n:,} ({year})" for year, n in respondents.items())
    st.caption(f"Respondents: {per_year}.")
    # the licence lines in normal text: grey caption links would be hard to read
    st.markdown(f"Attribution: {SURVEY} Licence: {ODBL}.")
with github.container(border=True, height="stretch"):
    st.markdown(
        f"**GitHub Innovation Graph, {quarter_label(quarters[0])}–{quarter_label(quarters[-1])}**"
    )
    st.markdown(
        "What developers do: how many developers push to public repositories with an AI topic, "
        "and all git pushes, by quarter."
    )
    st.caption(
        "Public activity only. GitHub lists a topic for an economy (a country or region) and "
        f"quarter only when it has more than {GITHUB_LISTING} pushers, so the totals are lower "
        "bounds. The topics chart "
        f"on Act starts in {quarter_label(topics_start(topics))}, a year before the first of its "
        "topics is listed."
    )
    st.markdown(f"Licence: {CC0}.")

st.subheader("How to read the dashboard")
st.markdown(
    "- :blue[**Blue**] is your group: the developers who match the filters in the sidebar, or "
    "all developers when no filter is set. On the GitHub topics chart, blue marks the topics "
    "you choose.\n"
    "- :gray[**Grey**] is all developers, shown for comparison, or context such as the other "
    "bands, the other topics and the GitHub cards.\n"
    "- :orange[**Orange**] marks what needs attention. On Monitor it is a change the worrying "
    "way, for example distrust going up. On Diagnose it is a share above all developers. The "
    "other way is blue. The cards on Act and the GitHub card on Monitor are grey because they "
    "do not mark anything as good or bad.\n"
    "- The filters work on Monitor, Diagnose and Act. Your choice stays when you switch pages. "
    f"The role and country lists have the roles and countries with at least {MIN_GROUP} "
    f"respondents in {last}.\n"
    f"- A share is shown only when at least {MIN_GROUP} people in the group answered the "
    "question. On Act, the share who want to keep an agent also needs at least "
    f"{MIN_GROUP} users of that agent in the group. Otherwise a card shows “—” and a chart "
    "shows a warning or a short note.\n"
    "- The claude-code card on Monitor, the ai-agents card on Act and the GitHub topics chart "
    "show all of public GitHub. The filters do not apply to them."
)

st.subheader("Definitions")
st.markdown(
    "- **AI user**: uses AI tools in their development work now. **Use AI** is the share of AI "
    "users among everyone who answered the AI-use question.\n"
    "- **Favourable**: favourable or very favourable toward using AI tools, among AI users "
    f"(in {last}: somewhat or very favourable).\n"
    "- **Distrust**: somewhat or highly distrusts the accuracy of AI output, among AI users. It "
    f"is only available for {distrust_first}–{distrust_last}, because the {last} survey did not "
    "ask this question. It asked a different trust question, which Diagnose uses.\n"
    f"- The {last} survey worded the use and attitude questions differently, so part of the "
    f"change from {last - 1} to {last} may come from the new wording.\n"
    "- Attitude and trust are compared across years among AI users only, because each year the "
    "survey showed these questions to different people.\n"
    "- **Used** (Act): used the coding agent in the past year, among everyone who answered the "
    "question on coding agents.\n"
    "- **Want to keep using** (Act): of the agent's users, the share who also chose it for the "
    f"next six months. The chart shows the {TOP_AGENTS} agents all developers used most, and "
    "the agent your group keeps best, if it is not among them."
)

st.subheader("What the numbers do not say")
st.markdown(
    "- The respondents chose to take the survey. They are not a random sample of all "
    "developers.\n"
    "- The shares describe groups. They do not show what causes what.\n"
    "- An empty answer to the question about the next six months counts as not keeping an "
    "agent, so the shares who want to keep an agent are lower bounds.\n"
    f"- Diagnose and the coding agents on Act use one survey year ({last}), so they show no "
    "change over time."
)

st.subheader("More")
st.markdown(f"- [Full analysis (notebook)]({NOTEBOOK_URL})\n- [Source code and data]({REPO_URL})")
