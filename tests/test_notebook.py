"""Tests on the committed analysis notebook: its stored outputs, and a fresh run of it."""

import ast
import math
import re

import nbformat
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.io as pio
import pytest

from notebook_io import NOTEBOOK, PLOTLY_MIME, ROOT, figure_texts, plain, tagged
from trust_but_verify.mappings import load_iso3, load_languages
from trust_but_verify.metrics import MIN_GROUP, MIN_GROUP_LANGUAGE, share, use_share, user_trend
from trust_but_verify.palette import (
    BLUE,
    GREY,
    GREY_TEXT,
    LIGHT_BLUE,
    LIGHT_GREY,
    ORANGE,
    PALE_GREY,
)
from trust_but_verify.survey import AGE_BANDS, EXP_BANDS, TASKS
from verify_notebook import numbers

ALLOWED_COLOURS = {BLUE, ORANGE, GREY, LIGHT_GREY, PALE_GREY, LIGHT_BLUE, GREY_TEXT}
# Figures that must carry a percentage label at their data points.
PERCENT_LABELLED = {"fig-q1", "fig-q2", "fig-q3", "fig-q4", "fig-q5", "fig-q7"}


def comparable(cell) -> list:
    """What a reader sees in a code cell, without the PNG copy of each figure."""
    seen = []
    for output in cell.outputs:
        if output.output_type == "stream":
            seen.append((output.name, output.text))
        elif output.output_type in ("display_data", "execute_result"):
            data = output.data
            item = {key: data[key] for key in ("text/plain", "text/html") if key in data}
            if PLOTLY_MIME in data:
                item["plotly"] = (data[PLOTLY_MIME]["data"], data[PLOTLY_MIME]["layout"])
            seen.append(item)
        else:
            seen.append(output.output_type)
    return seen


def colours_used(fig) -> set[str]:
    """Every colour on a figure: trace lines and markers, annotation text, coloured words,
    the continuous colour scale."""
    colours = set()
    for trace in fig.data:
        for part in ("line", "marker"):
            colour = getattr(getattr(trace, part, None), "color", None)
            if colour is not None:
                colours.update(colour if isinstance(colour, (list, tuple)) else [colour])
    colours |= {a.font.color for a in fig.layout.annotations if a.font.color is not None}
    texts = [fig.layout.title.text or "", *(a.text or "" for a in fig.layout.annotations)]
    for text in texts:
        colours |= {c.strip() for c in re.findall(r"color:\s*([^;\"'>]+)", text)}
    colours |= {colour for _, colour in fig.layout.coloraxis.colorscale or []}
    return colours


def value_labels(fig) -> list[tuple[str, bool]]:
    """Every label on a figure that shows one percentage at a data point, and whether the
    share at that point, rounded the same way, is that percentage. A heatmap cell's point is
    its value z."""
    placed = [
        (plain(a.text or ""), [a.x, a.y])
        for a in fig.layout.annotations
        if a.xref in (None, "x") and a.yref in (None, "y")
    ]
    for trace in fig.data:
        if trace.type == "heatmap" and trace.text is not None:
            placed += [
                (plain(str(t)), [z])
                for texts, values in zip(trace.text, trace.z, strict=True)
                for t, z in zip(texts, values, strict=True)
            ]
        elif trace.text is not None and not isinstance(trace.text, str):
            placed += [
                (plain(str(t)), [x, y])
                for t, x, y in zip(trace.text, trace.x, trace.y, strict=True)
            ]
    labels = []
    for text, point in placed:
        found = numbers(text)
        if len(found) != 1 or not found[0].endswith("%"):
            continue
        decimals = len(found[0].rstrip("%").partition(".")[2])
        shares = [v for v in point if isinstance(v, (int, float)) and 0 <= v <= 1]
        labels.append((text, any(f"{v:.{decimals}%}" == found[0] for v in shares)))
    return labels


def points_by_name(fig) -> dict[str, tuple[float, float]]:
    """Every scatter point by the name in its hover text; a point's label, when it has one,
    must be that name."""
    points = {}
    for trace in fig.data:
        if trace.type != "scatter":
            continue
        for name, label, x, y in zip(trace.hovertext, trace.text, trace.x, trace.y, strict=True):
            assert label in ("", name), f"the label {label!r} sits on the point of {name!r}"
            points[name] = (x, y)
    return points


def assert_points(shown: dict, want: dict) -> None:
    assert sorted(shown) == sorted(want)
    names = sorted(want)
    assert np.array([shown[k] for k in names]) == pytest.approx(np.array([want[k] for k in names]))


def test_notebook_is_valid_and_run_top_to_bottom(notebook):
    nbformat.validate(notebook)
    counts = [c.execution_count for c in notebook.cells if c.cell_type == "code"]
    assert counts == list(range(1, len(counts) + 1))


def test_notebook_runs_clean(executed):
    outputs = [o for c in executed.cells if c.cell_type == "code" for o in c.outputs]
    assert not [o for o in outputs if o.output_type == "error"]
    assert not [o for o in outputs if o.output_type == "stream" and o.name == "stderr"]


def test_stored_outputs_are_fresh(notebook, executed):
    assert len(notebook.cells) == len(executed.cells)
    for stored, fresh in zip(notebook.cells, executed.cells, strict=True):
        if stored.cell_type == "code":
            assert comparable(stored) == comparable(fresh), stored.metadata.get("tags")


def test_notebook_has_no_local_traces(notebook):
    raw = NOTEBOOK.read_text(encoding="utf-8")
    assert "/Users/" not in raw and "/home/" not in raw
    assert set(notebook.metadata) <= {"kernelspec", "language_info"}
    assert notebook.metadata.kernelspec.name == "python3"
    assert all("execution" not in c.metadata for c in notebook.cells)


def test_code_follows_the_course_conventions(notebook):
    code = "\n".join(c.source for c in notebook.cells if c.cell_type == "code")
    for banned in ("matplotlib", "seaborn", "graph_objects", "\ndef ", "data/raw", "http"):
        assert banned not in code, banned


def test_setup_cell_loads_the_core_table(notebook):
    out = tagged(notebook)["setup"].outputs[0].text
    assert out.strip() == "Loaded: 234,715 respondents, 4 survey years"


def test_subtitle_claims_only_what_the_figures_show(notebook):
    title = next(c for c in notebook.cells if c.get("id") == "title").source
    assert "every day" not in title  # no figure measures daily use; Q1 counts any current use
    assert "**How developers came to use AI tools and trust them only on conditions**" in title
    # the README and the package description make the same claim
    for path in ("README.md", "pyproject.toml"):
        text = (ROOT / path).read_text(encoding="utf-8")
        assert "every day" not in text and "trust them only on conditions" in text, path


PARTS = [
    "Use",
    "Cooling and distrust",
    "Trust that depends on checking",
    "What developers use, keep and build",
]


def test_intro_and_conclusion_tell_the_same_parts(notebook):
    cells = {c.get("id"): c.source for c in notebook.cells}
    intro_parts = re.findall(r"^- \*\*(.+?)\.\*\*", cells["intro"], flags=re.MULTILINE)
    conclusion_parts = re.findall(r"^\*\*(.+?)\.\*\*", cells["conclusion"], flags=re.MULTILINE)
    # Q3 is about distrust by experience, not cooling by age, so the second part names both
    assert intro_parts == conclusion_parts == PARTS
    # the sections run by source and year, not by part; the intro says so, as the part cells do
    assert "Q4 to Q7" in cells["part-2026"] and "Q8 to Q10" in cells["part-github"]
    for sections in ("Q1 to Q3", "Q4 to Q7", "Q8 to Q10"):
        assert sections in cells["intro"], sections
    # the conclusion sets cooling (youngest, Q2) against distrust (most experienced, Q3)
    assert "The youngest users are the least favourable" in cells["conclusion"]


def test_conclusion_makes_the_claims_of_the_titles(notebook):
    text = tagged(notebook)["text-conclusion"].source
    assert "highest in Western countries and lowest in Africa and Asia" in text  # Q8a
    assert "tended to be lower where the developer base grew faster" in text  # Q8b
    assert "not stable" in text  # Q8b, as the reading
    assert "but only weakly" in text and "moderate" not in text  # Q9


def test_conclusion_claims_no_more_than_the_questions_asked(notebook):
    text = tagged(notebook)["text-conclusion"].source
    # Q6 asks what users want to use next, not what they kept
    assert "kept the largest share" not in text and "want to keep using it" in text
    # Q7 counts a decrease, not a net loss
    assert "lost satisfaction" not in text
    # Q10 shows one topic of 2023, not the whole first wave of AI on GitHub
    assert "first AI wave" not in text and "`chatgpt` wave of 2023" in text


def test_q1_title_states_the_computed_values(figures, core):
    t = use_share(core, ["exp_band"]).set_index(["exp_band", "year"])["share"]
    title = plain(figures["fig-q1"].layout.title.text)
    assert title == (
        f"The experience gap in AI use closed: veterans rose from {t['20+', 2023]:.0%} "
        f"to {t['20+', 2026]:.0%}, level with novices at {t['0-4', 2026]:.0%}"
    )
    assert numbers(title) == ["33%", "83%", "82%"]  # pinned: a data change must fail here
    assert t["0-4", 2023] - t["20+", 2023] > 0.20  # there was a gap
    assert abs(t["20+", 2026] - t["0-4", 2026]) < 0.02  # "closed", "level"


def test_q1_plots_every_band_in_every_year(figures, core):
    expected = use_share(core, ["exp_band"])
    lines = {tr.name: tr for tr in figures["fig-q1"].data if tr.mode == "lines"}
    assert set(lines) == set(EXP_BANDS) and expected["n"].min() >= MIN_GROUP
    for band, tr in lines.items():
        want = expected[expected["exp_band"] == band]
        assert list(tr.x) == [2023, 2024, 2025, 2026]
        assert list(tr.y) == pytest.approx(want["share"].tolist())


def test_q1_gap_was_still_open_before_the_question_changed(core):
    t = use_share(core, ["exp_band"]).set_index(["exp_band", "year"])["share"]
    assert t["0-4", 2025] - t["20+", 2025] > 0.10  # the last step to "level" came in 2026
    answered = core[core["year"] == 2026].groupby("exp_band", observed=True)["ai_user"]
    answered = answered.agg(lambda s: s.notna().mean())
    assert answered["0-4"] < answered["20+"]  # "fewer novices than veterans answered"


def test_q2_title_states_the_computed_values(figures, core):
    t = user_trend(core, "favourable", ["age_band"]).set_index(["age_band", "year"])["share"]
    title = plain(figures["fig-q2"].layout.title.text)
    assert title == (
        f"The young cooled most on AI: {t['18-24', 2026]:.0%} of 18–24s were favourable in 2026, "
        f"against {t['65+', 2026]:.0%} of those 65+"
    )
    assert numbers(title) == ["49%", "75%"]  # pinned: a data change must fail here
    drop = t.xs(2023, level="year") - t.xs(2026, level="year")
    assert drop.idxmax() == "18-24"  # "cooled most"
    assert t.xs(2026, level="year").is_monotonic_increasing  # older bands stayed warmer
    first = t.xs(2023, level="year")
    assert first.max() - first.min() < 0.02  # "every age band at"


def test_q2_uses_ai_users_only_and_every_band(figures, core):
    expected = user_trend(core, "favourable", ["age_band"])
    lines = {tr.name: tr for tr in figures["fig-q2"].data if tr.mode == "lines"}
    assert set(lines) == set(AGE_BANDS) and expected["n"].min() >= MIN_GROUP
    for band, tr in lines.items():
        want = expected[expected["age_band"] == band]
        assert list(tr.x) == [2023, 2024, 2025, 2026]
        assert list(tr.y) == pytest.approx(want["share"].tolist())
    everyone = share(core, "favourable", ["year", "age_band"])
    everyone = everyone.set_index(["age_band", "year"])["share"]
    assert abs(everyone["18-24", 2025] - lines["18-24"].y[2]) > 0.02  # the wrong base would show


def test_q2_young_were_cooler_before_the_question_changed(core):
    t = user_trend(core, "favourable", ["age_band"]).set_index(["age_band", "year"])["share"]
    young = t.xs("18-24", level="age_band")
    assert young.diff().idxmin() == 2026  # "the biggest drop came with this change"
    assert t["18-24", 2025] < t["65+", 2025]  # "already less favourable before it"


def test_q3_title_states_the_computed_values(figures, core):
    t = user_trend(core, "distrust", ["exp_band"]).set_index(["exp_band", "year"])["share"]
    title = plain(figures["fig-q3"].layout.title.text)
    assert title == (
        f"Distrust of AI output rose at every experience level; veterans distrust most "
        f"({t['20+', 2025]:.0%} vs {t['0-4', 2025]:.0%} of novices)"
    )
    assert numbers(title) == ["41%", "25%"]  # pinned: a data change must fail here
    for band in EXP_BANDS:  # "rose at every experience level"
        assert t[band, 2023] < t[band, 2024] < t[band, 2025]
    assert t.xs(2025, level="year").is_monotonic_increasing  # "veterans distrust most"


def test_q3_shows_2023_and_2025_for_ai_users_and_no_2026(figures, core):
    expected = user_trend(core, "distrust", ["exp_band"])
    assert set(expected["year"]) == {2023, 2024, 2025} and expected["n"].min() >= MIN_GROUP
    want = expected[expected["year"].isin([2023, 2025])]["share"]
    dots = [tr for tr in figures["fig-q3"].data if "markers" in tr.mode]
    assert len(dots) == 8  # four bands × two years
    assert sorted(x for tr in dots for x in tr.x) == pytest.approx(sorted(want))
    assert {tr.marker.symbol for tr in dots} == {"circle-open", "circle"}
    assert "2026" not in " ".join(figure_texts(figures["fig-q3"]))


FEAR = "Concern over losing job skills or training an AI to replace you"
NOT_AVOIDING = "I do not avoid using AI at work or school"


def avoid_by_age(core, survey_2026):
    ages = core.loc[core["year"] == 2026, ["response_id", "age_band"]]
    d = survey_2026[["response_id", "avoid"]].merge(ages, on="response_id", validate="one_to_one")
    d = d.dropna().astype({"avoid": str, "age_band": str})
    return pd.crosstab(d["age_band"], d["avoid"], normalize="index"), d["age_band"].value_counts()


def test_q4_title_states_the_computed_values(figures, core, survey_2026):
    t, n = avoid_by_age(core, survey_2026)
    title = plain(figures["fig-q4"].layout.title.text)
    assert title == (
        f"The young most often name fear for their skills: {t.loc['18-24', FEAR]:.0%} of 18–24s, "
        f"against {t.loc['65+', FEAR]:.0%} of those 65+"
    )
    assert numbers(title) == ["29%", "4%"]  # pinned: a data change must fail here
    assert t.loc[AGE_BANDS, FEAR].is_monotonic_decreasing  # "the young most often"
    assert t.loc[AGE_BANDS, NOT_AVOIDING].is_monotonic_increasing
    assert n.min() >= MIN_GROUP
    # the conclusion: the young who avoid AI most often name the fear for their skills
    assert t.loc["18-24"].drop(NOT_AVOIDING).idxmax() == FEAR


def test_q4_reads_no_cause_into_a_stated_reason(notebook, figures):
    # a stated reason for avoiding AI; the young do not use AI less (Q1), so nothing "holds
    # them back"
    cells = {c.get("id"): c.source for c in notebook.cells}
    texts = [
        cells["q4"],
        cells["text-q4"],
        cells["conclusion"],
        figures["fig-q4"].layout.title.text,
    ]
    assert not [text for text in texts if re.search(r"\bhold", text)]


# Q4 segments as typed in the figure cell; every other answer is one of the "Other reasons"
SEGMENTS = {
    FEAR: "Fear of losing skills or being replaced",
    "Moral or ethical concerns": "Ethical concerns",
    NOT_AVOIDING: "I do not avoid AI",
}


def test_q4_stacks_four_segments_with_fear_on_the_baseline(figures, core, survey_2026):
    t, _ = avoid_by_age(core, survey_2026)
    bars = [tr for tr in figures["fig-q4"].data if tr.type == "bar"]
    assert [tr.name for tr in bars] == [
        "Fear of losing skills or being replaced",
        "Ethical concerns",
        "Other reasons",
        "I do not avoid AI",
    ]
    assert [tr.marker.color for tr in bars] == [ORANGE, GREY, LIGHT_GREY, PALE_GREY]
    # each segment of each band at its own value, the unlabelled ones too
    segment = t.columns.map(lambda answer: SEGMENTS.get(answer, "Other reasons"))
    want = t.T.groupby(segment).sum().T
    for tr in bars:
        assert dict(zip(tr.y, tr.x, strict=True)) == pytest.approx(
            {band.replace("-", "–"): want.loc[band, tr.name] for band in AGE_BANDS}
        ), tr.name
    assert not [s for tr in bars[1:] for s in (tr.text or []) if numbers(str(s))]  # accent only


LEVELS = [
    "I do not trust it for most work tasks",
    "I trust it for low-risk work tasks only",
    "I trust it when I can easily verify the output",
    "I trust it for many tasks, but not important work decisions",
    "I trust it for many tasks, including important work decisions",
]


def steps_by_trust(survey_2026, survey_2026_multi):
    steps = survey_2026_multi[survey_2026_multi["question"] == "verify_steps"]
    steps = steps.astype({"option": str})
    picked = pd.crosstab(steps["response_id"], steps["option"]).clip(upper=1)
    trust = survey_2026[["response_id", "trust_2026"]].dropna().astype({"trust_2026": str})
    d = trust.merge(picked, left_on="response_id", right_index=True)
    return d.drop(columns="response_id").groupby("trust_2026").mean(), d[
        "trust_2026"
    ].value_counts()


def test_q5_title_states_the_computed_values(figures, survey_2026, survey_2026_multi):
    t, _ = steps_by_trust(survey_2026, survey_2026_multi)
    asis = t.loc[LEVELS, "Use as-is"]
    title = plain(figures["fig-q5"].layout.title.text)
    assert title == (
        f"The most trusting use AI output as-is far more often: {asis.iloc[-1]:.0%} do, "
        f"against {asis.iloc[0]:.0%} of those who distrust it"
    )
    assert numbers(title) == ["34%", "3%"]  # pinned: a data change must fail here
    assert asis.idxmax() == LEVELS[-1] and asis.idxmin() == LEVELS[0]
    assert asis.iloc[-1] - asis.iloc[:-1].max() > 0.10  # "far more often"
    assert t.loc[LEVELS, "Read official docs"].is_monotonic_decreasing
    # the reading and the conclusion: running it locally is the most common step at every level
    assert set(t.loc[LEVELS].idxmax(axis=1)) == {"Run it locally"}


# The heatmap's shorter row labels, as typed in the figure cell
SHORT_LEVELS = dict(
    zip(
        [
            "Do not trust it for most work tasks",
            "Trust it for low-risk tasks only",
            "Trust it when the output is easy to verify",
            "Trust it for many tasks, not important decisions",
            "Trust it for many tasks, incl. important decisions",
        ],
        LEVELS,
        strict=True,
    )
)


def test_q5_heatmap_shows_five_levels_by_seven_steps(figures, survey_2026, survey_2026_multi):
    t, n = steps_by_trust(survey_2026, survey_2026_multi)
    shown = t.loc[LEVELS].drop(columns="I do not use AI tools.")
    steps = shown.mean().sort_values(ascending=False).index
    heat = next(tr for tr in figures["fig-q5"].data if tr.type == "heatmap")
    assert (len(heat.y), len(heat.x)) == (5, 7)
    assert np.array(heat.z) == pytest.approx(t.loc[LEVELS, steps].to_numpy())  # approx: no nesting
    assert n[LEVELS].min() >= MIN_GROUP > n.drop(LEVELS).max()  # "Not sure" (63) left out
    # each cell sits in the row and the column of its own trust level and step
    rows = [SHORT_LEVELS[plain(label)] for label in heat.y]
    columns = [plain(label).replace("/ ", "/") for label in heat.x]
    assert rows == LEVELS and columns == list(steps)


def agents(survey_2026_multi):
    used = survey_2026_multi[survey_2026_multi["question"] == "agents_used"]
    admired = survey_2026_multi[survey_2026_multi["question"] == "agents_admired"]
    n = used["option"].astype(str).value_counts()
    kept = admired["option"].astype(str).value_counts().reindex(n.index, fill_value=0)
    return pd.DataFrame({"n": n, "used": n / used["response_id"].nunique(), "kept": kept / n})


def test_q6_title_states_the_computed_values(figures, survey_2026_multi):
    t = agents(survey_2026_multi)
    shown = t[t["n"] >= MIN_GROUP]
    title = plain(figures["fig-q6"].layout.title.text)
    assert title == (
        f"Claude Code keeps its users best: {t.loc['Claude Code', 'kept']:.0%} want to keep "
        f"using it, against {t.loc['GitHub Copilot', 'kept']:.0%} for GitHub Copilot"
    )
    assert numbers(title) == ["46%", "28%"]  # pinned: a data change must fail here
    assert shown["used"].nlargest(2).index.tolist() == ["Claude Code", "GitHub Copilot"]
    assert shown["kept"].idxmax() == "Claude Code"  # "keeps its users best"


def test_q6_plots_every_agent_with_100_users(figures, survey_2026_multi):
    t = agents(survey_2026_multi)
    shown = t[t["n"] >= MIN_GROUP]
    assert len(shown) == 27
    points = points_by_name(figures["fig-q6"])  # each name at its own point
    assert_points(points, {a: (r["used"], r["kept"]) for a, r in shown.iterrows()})
    grey = next(tr for tr in figures["fig-q6"].data if tr.name == "other")
    opacity = 1 if grey.marker.opacity is None else grey.marker.opacity
    assert grey.marker.color == GREY and opacity < 1  # the grey cluster overlaps
    pairs = survey_2026_multi.astype({"question": str, "option": str})
    columns = ["response_id", "option"]
    used = set(map(tuple, pairs.loc[pairs["question"] == "agents_used", columns].to_numpy()))
    admired = set(map(tuple, pairs.loc[pairs["question"] == "agents_admired", columns].to_numpy()))
    assert admired <= used  # "keep" is a share of the agent's own users


def test_q6_says_that_an_empty_answer_counts_as_not_keeping(figures, notebook, survey_2026_multi):
    def answered(question):
        return set(survey_2026_multi.loc[survey_2026_multi["question"] == question, "response_id"])

    users = answered("agents_used")
    empty = len(users - answered("agents_want")) / len(users)
    assert f"{empty:.0%}" == "39%"  # pinned: many users, so the keep shares are lower bounds
    assert "an empty answer counts as no" in " ".join(figure_texts(figures["fig-q6"]))
    text = tagged(notebook)["text-q6"].source
    assert "of the agent users left that question empty" in text and "lower bounds" in text


def task_shares(survey_2026):
    rows = {}
    for task in TASKS:
        useful = survey_2026[f"impact_{task}"].dropna().astype(str)
        sat = survey_2026[f"sat_{task}"].dropna().astype(str)
        rows[task] = {
            "useful": useful.isin(["Useful", "Very useful"]).mean(),
            "less": sat.isin(["Somewhat decreased", "Greatly decreased"]).mean(),
            "more": sat.isin(["Somewhat improved", "Greatly improved"]).mean(),
        }
    return pd.DataFrame(rows).T


def test_q7_title_states_the_computed_values(figures, survey_2026):
    t = task_shares(survey_2026)
    title = plain(figures["fig-q7"].layout.title.text)
    assert title == (
        f"Implementation gains most and leaves the most users less satisfied: "
        f"{t.loc['implementation', 'useful']:.0%} useful, "
        f"{t.loc['implementation', 'less']:.0%} less satisfying"
    )
    assert numbers(title) == ["75%", "20%"]  # pinned: a data change must fail here
    assert t["useful"].idxmax() == t["less"].idxmax() == "implementation"
    # the reading: communication is the least useful, and second in lost satisfaction
    assert t["useful"].idxmin() == "communication"
    assert t["less"].nlargest(2).index.tolist() == ["implementation", "communication"]


def test_q7_reading_tells_both_sides_of_the_satisfaction_question(notebook, survey_2026):
    t = task_shares(survey_2026)
    # the caveat: for every task more users said their satisfaction improved than decreased
    assert (t["more"] > t["less"]).all()
    cells = {c.get("id"): c.source for c in notebook.cells}
    assert "improved" in cells["text-q7"]
    # a decrease for some users is not a cost of the task
    for cell in ("q7", "text-q7", "conclusion"):
        assert not re.search(r"\bcost|lost satisfaction", cells[cell]), cell


# The task names on the Q7 bars, as typed in the figure cell
TASK_NAMES = {
    "design": "Design",
    "implementation": "Implementation",
    "review": "Review",
    "debugging_refactoring": "Debugging/refactoring",
    "documentation": "Documentation",
    "architecture_exploration": "Architecture exploration",
    "communication": "Communication",
}


def test_q7_shows_two_bars_for_each_of_seven_tasks(figures, survey_2026):
    t = task_shares(survey_2026)
    bars = {tr.name: tr for tr in figures["fig-q7"].data if tr.type == "bar"}
    assert list(bars) == ["useful", "less satisfying"]
    assert (bars["useful"].marker.color, bars["less satisfying"].marker.color) == (BLUE, ORANGE)
    assert set(TASK_NAMES) == set(TASKS)
    for name, column in (("useful", "useful"), ("less satisfying", "less")):
        shown = dict(zip(bars[name].y, bars[name].x, strict=True))  # each task at its own bar
        assert shown == pytest.approx({TASK_NAMES[k]: v for k, v in t[column].items()}), name


# Western Europe, and the United States, Canada, Australia and New Zealand
WEST = {"AT", "BE", "CH", "DE", "DK", "ES", "FI", "FR", "GB", "IE", "IT", "NL", "NO", "PT", "SE",
        "US", "CA", "AU", "NZ"}  # fmt: skip
AFRICA_ASIA = {"BD", "CN", "EG", "ID", "IL", "IN", "IR", "JP", "KE", "NG", "PH", "PK", "TW", "VN",
               "ZA"}  # fmt: skip
# Europe in two parts, as in the Q8 map reading
NORTH_WEST = {"AT", "BE", "CH", "DE", "DK", "FI", "FR", "GB", "IE", "NL", "NO", "SE"}
EAST_SOUTH = {"BG", "CZ", "ES", "GR", "HU", "IT", "PL", "PT", "RO", "RS", "RU", "SK", "UA"}
AFRICA = {"AO", "BF", "BI", "BJ", "BW", "CD", "CF", "CG", "CI", "CM", "CV", "DJ", "DZ", "EG", "EH",
          "ER", "ET", "GA", "GH", "GM", "GN", "GQ", "GW", "KE", "KM", "LR", "LS", "LY", "MA", "MG",
          "ML", "MR", "MU", "MW", "MZ", "NA", "NE", "NG", "RW", "SC", "SD", "SL", "SN", "SO", "SS",
          "ST", "SZ", "TD", "TG", "TN", "TZ", "UG", "ZA", "ZM", "ZW"}  # fmt: skip


def distrust_by_country(core, gh_economy_quarter):
    t = user_trend(core, "distrust", ["iso2"])
    t = t[t["year"] == 2025].set_index("iso2")
    dev = gh_economy_quarter.pivot_table(index="iso2", columns="period", values="developers")
    return t.assign(growth=dev["2025Q2"] / dev["2022Q4"])


def test_q8_titles_state_the_computed_values(figures, core, gh_economy_quarter):
    t = distrust_by_country(core, gh_economy_quarter)
    names = core[core["year"] == 2025].drop_duplicates("iso2").set_index("iso2")["country"]
    hi, lo = t["share"].idxmax(), t["share"].idxmin()
    title_a = plain(figures["fig-q8a"].layout.title.text)
    assert title_a == (
        f"Western countries distrust AI output most, Africa and Asia least: "
        f"{t.loc[hi, 'share']:.0%} in {names[hi]}, {t.loc[lo, 'share']:.0%} in {names[lo]}"
    )
    assert numbers(title_a) == ["54%", "9%"] and (names[hi], names[lo]) == ("Finland", "Nigeria")
    # "Western countries": the top ten, not only the top five (the US, Canada and Australia
    # are as high as most of Western Europe; eastern and southern Europe are lower)
    assert set(t["share"].nlargest(10).index) <= WEST
    assert set(t["share"].nsmallest(5).index) <= AFRICA_ASIA
    # the reading names them
    assert t["share"].nlargest(5).index.tolist() == ["FI", "SE", "DE", "NO", "AT"]
    assert t["share"].nsmallest(5).index.tolist() == ["NG", "BD", "KE", "PK", "VN"]
    rho = t["share"].rank().corr(t["growth"].rank())
    title_b = plain(figures["fig-q8b"].layout.title.text)
    minus = f"{rho:.2f}".replace("-", "−")  # the typographic minus, as in the reading
    assert title_b == (
        f"Faster-growing developer bases tend to distrust AI less: rank correlation {minus} "
        f"across {len(t)} countries"
    )
    assert numbers(title_b) == ["-0.51", "49"] and rho < -0.4 and "−0.51" in title_b


def test_q8_reading_says_where_the_pattern_is_thin(notebook, core, gh_economy_quarter):
    t = distrust_by_country(core, gh_economy_quarter)
    cells = tagged(notebook)
    # "not stable": with a higher minimum of answers per country the link nearly disappears
    stricter = {m: t[t["n"] >= m] for m in (150, 200, 300)}
    rhos = {m: s["share"].rank().corr(s["growth"].rank()) for m, s in stricter.items()}
    assert abs(rhos[200]) < 0.1 and "not stable" in cells["text-q8b"].source
    # "on average": north and west against east and south of Europe, as in the reading
    by_area = [t["share"].reindex(sorted(area)).dropna() for area in (NORTH_WEST, EAST_SOUTH)]
    assert by_area[0].mean() > by_area[1].mean() and by_area[1].max() > by_area[0].min()
    text = cells["text-q8a"].source
    assert "On average, it is higher in the north and west" in text
    # "Africa" rests on four countries, and South Africa is in the middle
    assert set(t.index) & AFRICA == {"EG", "KE", "NG", "ZA"}
    rank = t["share"].rank(ascending=False)["ZA"] / len(t)
    assert 0.4 < rank < 0.6 and "South Africa" in text


def test_q8_map_and_scatter_show_every_country_with_100_answers(figures, core, gh_economy_quarter):
    t = distrust_by_country(core, gh_economy_quarter)
    assert t["growth"].notna().all() and t["n"].min() >= MIN_GROUP
    iso3 = load_iso3()
    geo = next(tr for tr in figures["fig-q8a"].data if tr.type == "choropleth")
    assert dict(zip(geo.locations, geo.z, strict=True)) == pytest.approx(
        {iso3[c]: s for c, s in t["share"].items()}
    )
    names = core[core["year"] == 2025].drop_duplicates("iso2").set_index("iso2")["country"]
    points = points_by_name(figures["fig-q8b"])  # each name at its own point
    assert_points(points, {names[c]: (r["growth"], r["share"]) for c, r in t.iterrows()})


def test_q8_map_leaves_countries_without_data_white(figures):
    fig = figures["fig-q8a"]
    geo = fig.layout.geo
    # white, so that the lightest blue (Nigeria, Kenya) stands apart from "no data"
    assert geo.landcolor == "white" and geo.showcountries and geo.countrycolor == LIGHT_GREY
    assert "other countries in white" in " ".join(figure_texts(fig))
    # Antarctica, south of 60° S, has no data and only takes room
    assert geo.lataxis.range is not None and geo.lataxis.range[0] >= -60


def test_scatter_points_in_grey_are_see_through(figures):
    # a cluster of grey points shows every point
    for tag in ("fig-q6", "fig-q8b", "fig-q9"):
        grey = next(tr for tr in figures[tag].data if tr.name == "other")
        opacity = 1 if grey.marker.opacity is None else grey.marker.opacity
        assert grey.marker.color == GREY and opacity < 1, tag


def language_table(survey_2026_multi, gh_language_world):
    worked = survey_2026_multi[survey_2026_multi["question"] == "languages_worked"]
    ai = survey_2026_multi[survey_2026_multi["question"] == "languages_ai"]
    both = ai.merge(worked, on=["response_id", "option"])
    t = pd.DataFrame(
        {
            "n": worked["option"].astype(str).value_counts(),
            "ai": both["option"].astype(str).value_counts(),
        }
    ).fillna(0)
    t["github"] = t.index.map(load_languages())
    t = t[(t["n"] >= MIN_GROUP_LANGUAGE) & t["github"].notna()]
    pushers = gh_language_world.pivot_table(
        index="language", columns="period", values="num_pushers"
    )
    return t.assign(
        share=t["ai"] / t["n"], growth=t["github"].map(pushers["2026Q2"] / pushers["2022Q4"])
    )


def test_q9_title_states_the_computed_values(figures, survey_2026_multi, gh_language_world):
    t = language_table(survey_2026_multi, gh_language_world)
    rho = t["share"].rank().corr(t["growth"].rank())
    title = plain(figures["fig-q9"].layout.title.text)
    assert title == (
        "Languages used more with AI tended to grow faster on GitHub, but only weakly: "
        f"rank correlation {rho:.2f}"
    )
    # "only weakly": with 33 languages a correlation this size could also come by chance
    assert numbers(title) == ["0.34"] and 0.2 <= rho < 0.4
    # the reading: the two highest and the lowest share, and the fastest growth
    assert t["share"].nlargest(2).index.tolist() == ["TypeScript", "Python"]
    assert t["share"].idxmin() == "Assembly"
    assert t["growth"].idxmax() == "Zig" and t.loc["Zig", "share"] < t["share"].median()


def test_q9_plots_33_languages_on_a_log_growth_axis(figures, survey_2026_multi, gh_language_world):
    t = language_table(survey_2026_multi, gh_language_world)
    assert len(t) == 33 and t["growth"].notna().all() and "SQL" not in t.index
    points = points_by_name(figures["fig-q9"])  # each name at its own point
    assert_points(points, {lang: (r["share"], r["growth"]) for lang, r in t.iterrows()})
    yaxis = figures["fig-q9"].layout.yaxis
    assert yaxis.type == "log" and yaxis.range is not None
    # the axis runs from the doubling below the slowest language to the one above the fastest,
    # so every point sits between two ticks
    low, high = (10**end for end in yaxis.range)
    assert low <= t["growth"].min() and t["growth"].max() <= high
    assert all(round(math.log2(end), 9).is_integer() for end in (low, high))
    assert low * 2 > t["growth"].min() and high / 2 < t["growth"].max()


def test_q9_reading_calls_the_link_weak(notebook):
    text = tagged(notebook)["text-q9"].source
    assert "a weak link" in text and "moderate" not in text
    assert "could also appear by chance" in text


def test_q9_says_only_what_the_survey_asked(notebook):
    # the survey asks which languages were used with AI tools, not how much one leans on AI
    cells = {c.get("id"): c.source for c in notebook.cells}
    for cell in ("intro", "q9", "text-q9", "conclusion"):
        assert "lean on" not in cells[cell], cell
    assert "listing it in more countries" in cells["text-q9"]


def test_zig_was_listed_in_more_countries(raw_root):
    # the Q9 caveat: part of the growth of a small language is GitHub listing it in more
    # countries (the processed table holds world sums only)
    languages = pd.read_csv(
        raw_root / "ig/languages.csv", keep_default_na=False, dtype={"iso2_code": str}
    )
    zig = languages[(languages["language"] == "Zig") & (languages["iso2_code"] != "EU")]
    listed = zig.groupby(["year", "quarter"]).size()
    assert listed[2026, 2] > 2 * listed[2022, 4]


TOPICS = ["chatgpt", "llm", "ai-agents", "mcp", "claude-code"]


def topic_table(gh_topic_world):
    t = gh_topic_world[gh_topic_world["topic"].isin(TOPICS)]
    t = t.pivot_table(index="period", columns="topic", values="num_pushers")
    periods = sorted(p for p in gh_topic_world["period"].unique() if p >= "2022Q1")
    return t.reindex(periods).fillna(0)


def test_q10_title_states_the_computed_values(figures, gh_topic_world):
    t = topic_table(gh_topic_world)
    title = plain(figures["fig-q10"].layout.title.text)
    assert title == (
        "Agent topics dwarf the ChatGPT wave: claude-code reached "
        f"{t['claude-code'].iloc[-1]:,.0f} pushers, chatgpt peaked at {t['chatgpt'].max():,.0f}"
    )
    assert numbers(title) == ["24,141", "3,090"]  # pinned: a data change must fail here
    assert t["chatgpt"].idxmax().startswith("2023")
    for topic in ("ai-agents", "mcp", "claude-code"):  # "dwarf"
        assert t[topic].iloc[-1] > 5 * t["chatgpt"].max()


def test_q10_reading_holds(gh_topic_world, gh_economy_quarter):
    t = topic_table(gh_topic_world)
    llm = t.loc[t["llm"] > 0, "llm"]
    assert llm.is_monotonic_increasing and llm.index[0] == "2023Q1"  # "grew every quarter"
    after_peak = t.loc[t["chatgpt"].idxmax() :, "chatgpt"]
    assert (
        after_peak.idxmin() == "2025Q4" and after_peak.iloc[-1] > after_peak.min()
    )  # "rose again"
    pushes = gh_economy_quarter.groupby("period")["git_pushes"].sum()
    assert 1.8 < pushes["2026Q2"] / pushes["2025Q2"] < 2  # "almost doubled in the last year"
    # "dwarf" still holds per world git push: the caveat quotes these ratios
    peak = t["chatgpt"].max() / pushes[t["chatgpt"].idxmax()]
    ratios = t.loc["2026Q2", ["ai-agents", "mcp", "claude-code"]] / pushes["2026Q2"] / peak
    assert 2 < ratios.min() and ratios.max() < 3


def test_q10_does_not_call_chatgpt_the_first_ai_topic(notebook, gh_topic_world):
    # GitHub listed `ai` and `machine-learning` long before, and `llm` came with `chatgpt`
    first = {topic: (t := topic_table(gh_topic_world)[topic])[t > 0].index[0] for topic in TOPICS}
    assert first["chatgpt"] == first["llm"] == "2023Q1" == min(first.values())
    assert gh_topic_world.loc[gh_topic_world["topic"] == "ai", "period"].min() < "2023Q1"
    cells = {c.get("id"): c.source for c in notebook.cells}
    for cell in ("text-q10", "fig-q10"):
        assert "first AI topic" not in cells[cell], cell
    # the chart starts a year before any of the five topics is listed
    assert "a year before any of these topics is listed" in cells["fig-q10"]


def test_q10_plots_every_topic_in_every_quarter(figures, gh_topic_world):
    t = topic_table(gh_topic_world)
    lines = {tr.name: tr for tr in figures["fig-q10"].data if tr.mode == "lines"}
    assert set(lines) == set(TOPICS) and len(t) == 18
    for topic, tr in lines.items():
        assert list(tr.y) == pytest.approx(t[topic].tolist()), topic


def test_every_question_has_its_parts(notebook):
    cells = {c.get("id"): c for c in notebook.cells}
    for q in ["q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9", "q10"]:
        text = cells[q].source
        assert text.startswith(f"## {q.upper()} — ") and "**Intended chart:**" in text, q
        assert "**Why:**" in text, q
    tags = tagged(notebook)
    figures_and_readings = [t for t in tags if t.startswith(("fig-q", "text-q"))]
    assert len([t for t in figures_and_readings if t.startswith("fig-")]) == 11


def test_notebook_ends_with_conclusion_and_limitations(notebook):
    headings = [c.source.splitlines()[0] for c in notebook.cells if c.cell_type == "markdown"]
    assert headings[-2:] == ["## What the data shows", "## Limitations"]


def test_every_figure_follows_the_house_style(figures):
    assert figures
    for tag, fig in figures.items():
        lay = fig.layout
        assert (lay.width, lay.height) == (960, 540), tag
        plotly_white = pio.templates["plotly_white"].layout.to_plotly_json()
        assert lay.template.layout.to_plotly_json() == plotly_white, tag
        assert (lay.font.family, lay.font.size) == ("Arial", 13), tag
        assert lay.showlegend is False and lay.title.x == 0.01, tag
        assert len(plain(lay.title.text)) <= 100, tag
        if any(trace.type == "choropleth" for trace in fig.data):
            assert lay.geo.showframe is False, tag
        else:
            assert lay.xaxis.showgrid is False and lay.yaxis.showgrid is False, tag
        assert colours_used(fig) <= ALLOWED_COLOURS, tag


def title_baseline(fig) -> float:
    """Pixels from the top of the figure to the title's baseline. Plotly puts the baseline of
    an unplaced title in the middle of the top margin; a placed one sits at its y."""
    title, layout = fig.layout.title, fig.layout
    if title.y is None:
        return layout.margin.t / 2
    assert title.yanchor == "bottom" and title.yref in (None, "container")
    return (1 - title.y) * layout.height


def test_every_title_sits_at_the_same_height(figures):
    # a taller top margin, for column labels or names above the bars, would open a blank band
    # above the title
    heights = {tag: round(title_baseline(fig), 6) for tag, fig in figures.items()}
    assert set(heights.values()) == {35}, heights


def line_labels(fig) -> list[tuple[str, bool]]:
    """Every label at a point of the chart that starts with the name of a line, and whether
    that line passes through the point."""

    def same(a, b) -> bool:
        if isinstance(a, str) or isinstance(b, str):
            return pd.Timestamp(str(a)) == pd.Timestamp(str(b))
        return a == pytest.approx(b)

    lines = {tr.name: tr for tr in fig.data if "lines" in (getattr(tr, "mode", None) or "")}
    found = []
    for a in fig.layout.annotations:
        if a.xref not in (None, "x") or a.yref not in (None, "y"):
            continue
        text = plain(a.text or "").replace("–", "-")
        names = [name for name in lines if text == name or text.startswith(name + " ")]
        if names:
            line = lines[max(names, key=len)]
            on_line = any(
                same(x, a.x) and same(y, a.y) for x, y in zip(line.x, line.y, strict=True)
            )
            found.append((plain(a.text), on_line))
    return found


def test_a_line_label_on_another_line_is_found():
    fig = px.line(x=[1, 2, 1, 2], y=[1, 2, 3, 4], color=["a-b", "a-b", "c", "c"])
    fig.add_annotation(x=2, y=2, text="a–b  20%")
    fig.add_annotation(x=2, y=2, text="c")  # the name of one line on the other
    fig.add_annotation(x=1, y=4, text="Both lines")
    assert line_labels(fig) == [("a–b  20%", True), ("c", False)]


def test_line_labels_sit_on_their_own_lines(figures):
    labelled = {tag: line_labels(fig) for tag, fig in figures.items()}
    for tag, labels in labelled.items():
        assert [text for text, on_line in labels if not on_line] == [], tag
    for tag in ("fig-q1", "fig-q2", "fig-q10"):
        assert labelled[tag], tag  # these charts name their lines


def hover_axis_words(fig) -> list[tuple[str, str]]:
    """The first word of each "Label: ...%{x}" (or y) in a hover template, with the title of
    that axis, both in lower case."""
    pairs = []
    for trace in fig.data:
        template = plain(trace.hovertemplate or "")
        for label, axis in re.findall(r"([A-Z][\w ]*): [^%:]*%\{([xy])[:}]", template):
            title = plain(fig.layout[f"{axis}axis"].title.text or "")
            pairs.append((label.split()[0].lower(), title.lower()))
    return pairs


def test_hover_labels_name_their_own_axis(figures):
    pairs = {tag: hover_axis_words(fig) for tag, fig in figures.items()}
    for tag, words in pairs.items():
        assert [(w, t) for w, t in words if not re.search(rf"\b{w}", t)] == [], tag
    for tag in ("fig-q6", "fig-q8b", "fig-q9"):
        assert len(set(pairs[tag])) == 2, tag  # both axes named on hover, on every trace


def test_a_label_away_from_its_value_is_found():
    fig = px.line(x=[2023, 2026], y=[0.583, 0.824])
    fig.add_annotation(x=2023, y=0.583, text="0–4 years  58%")
    fig.add_annotation(x=2023, y=0.330, text="20+ years  58%")
    fig.add_annotation(x=2026, y=0.824, text="All bands 82%–85%")  # a range is not one value
    fig.add_annotation(text="n = 1,281", xref="paper", yref="paper", x=0, y=-0.1)
    assert value_labels(fig) == [("0–4 years  58%", True), ("20+ years  58%", False)]
    dots = px.scatter(x=[0.169, 0.41], y=["0–4 years", "20+ years"], text=["17%", "17%"])
    assert value_labels(dots) == [("17%", True), ("17%", False)]


def test_a_heatmap_label_away_from_its_value_is_found():
    fig = px.imshow([[0.034, 0.336]], x=["a", "b"], y=["c"])
    fig.update_traces(text=[["3%", "3%"]], texttemplate="%{text}")
    assert value_labels(fig) == [("3%", True), ("3%", False)]


def test_value_labels_sit_at_their_values(figures):
    for tag, fig in figures.items():
        assert [text for text, right in value_labels(fig) if not right] == [], tag
    for tag in PERCENT_LABELLED & figures.keys():
        assert value_labels(figures[tag]), tag  # these figures must carry their values


def test_figures_show_values_only_through_text(figures):
    for tag, fig in figures.items():
        assert all(getattr(t, "texttemplate", None) in (None, "%{text}") for t in fig.data), tag


def test_attitude_and_trust_charts_use_user_trend(notebook):
    # The notebook says every cross-year attitude or trust chart is computed with user_trend.
    columns = re.compile(r"[\"'](favourable|distrust|attitude|trust)[\"']")
    for tag, cell in tagged(notebook).items():
        if tag.startswith("fig-") and columns.search(cell.source):
            assert "user_trend(" in cell.source and ".groupby(" not in cell.source, tag


def test_figure_cells_type_no_data_values(notebook):
    for tag, cell in tagged(notebook).items():
        if tag.startswith("fig-"):
            literals = [
                n.value
                for n in ast.walk(ast.parse(cell.source))
                if isinstance(n, ast.Constant) and isinstance(n.value, str)
            ]
            assert [s for s in literals if numbers(s)] == [], tag


def test_figure_cells_follow_the_three_step_pattern(notebook):
    parts = (
        "# ── Data prep ──",
        "# Step 1: Plotly Express base chart",
        "# Step 2: Customisation",
        "px.",
        'template="plotly_white"',
    )
    for tag, cell in tagged(notebook).items():
        if tag.startswith("fig-"):
            for part in parts:
                assert part in cell.source, (tag, part)
            assert cell.source.rstrip().endswith("fig.show()"), tag
            titles = [
                k.value
                for n in ast.walk(ast.parse(cell.source))
                if isinstance(n, ast.Call)
                for k in n.keywords
                if k.arg == "title"
            ]
            assert titles and all(isinstance(v, ast.JoinedStr) for v in titles), tag  # f-string
