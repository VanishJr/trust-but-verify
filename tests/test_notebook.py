"""Tests on the committed analysis notebook: its stored outputs, and a fresh run of it."""

import ast
import re

import nbformat
import plotly.io as pio
import pytest

from notebook_io import NOTEBOOK, PLOTLY_MIME, figure_texts, plain, tagged
from trust_but_verify.metrics import MIN_GROUP, share, use_share, user_trend
from trust_but_verify.palette import BLUE, GREY, GREY_TEXT, ORANGE
from trust_but_verify.survey import AGE_BANDS, EXP_BANDS
from verify_notebook import numbers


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
    """Every colour on a figure: trace lines and markers, annotation text, coloured words."""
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
    return colours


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
        assert lay.xaxis.showgrid is False and lay.yaxis.showgrid is False, tag
        assert colours_used(fig) <= {BLUE, ORANGE, GREY, GREY_TEXT}, tag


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
