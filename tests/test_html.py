"""Tests on the HTML report, built from the committed notebook's stored outputs."""

import copy

from export_html import REPORT, build
from notebook_io import tagged


def test_committed_html_is_built_from_the_current_notebook(notebook):
    assert REPORT.read_text(encoding="utf-8") == build(notebook), "run make html"


def test_html_shows_each_figure_once_as_an_interactive_plot(notebook):
    html = REPORT.read_text(encoding="utf-8")
    tags = [t for t in tagged(notebook) if t.startswith("fig-")]
    assert all(html.count(f'id="{tag}"') == 1 for tag in tags)
    assert html.count('src="https://cdn.plot.ly/plotly-') == 1
    # no figure as a picture (the theme's CSS carries one tiny PNG background, not a figure)
    assert "<img" not in html


def test_html_has_no_local_traces():
    html = REPORT.read_text(encoding="utf-8")
    assert "/Users/" not in html and "/home/" not in html


def test_building_the_html_leaves_the_notebook_alone(notebook):
    before = copy.deepcopy(notebook)
    build(notebook)
    assert notebook == before
