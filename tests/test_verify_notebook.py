import json
import subprocess
import sys

import nbformat
import pandas as pd
import plotly.express as px

from notebook_io import PLOTLY_MIME, ROOT
from verify_notebook import check, numbers


def nb(*cells):
    return nbformat.v4.new_notebook(cells=list(cells))


def md(text, tag=None):
    return nbformat.v4.new_markdown_cell(text, metadata={"tags": [tag]} if tag else {})


def fig_cell(fig, tag):
    output = nbformat.v4.new_output("display_data", data={PLOTLY_MIME: json.loads(fig.to_json())})
    return nbformat.v4.new_code_cell("fig.show()", metadata={"tags": [tag]}, outputs=[output])


def table_cell(df, tag):
    data = {"text/html": df.to_html(), "text/plain": df.to_string()}
    output = nbformat.v4.new_output("execute_result", data=data, execution_count=1)
    return nbformat.v4.new_code_cell("shown", metadata={"tags": [tag]}, outputs=[output])


def test_untagged_prose_with_a_number_is_a_problem():
    assert check(nb(md("Distrust reached 37% in 2025.")), {}) == [
        "markdown cell 0: unverified numbers ['37%']"
    ]


def test_tagged_prose_must_match_the_recomputed_numbers():
    cell = md("Distrust rose from 24% to 37% (n = 1,281).", tag="text-x")
    assert check(nb(cell), {"text-x": ["1,281", "37%", "24%"]}) == []
    assert check(nb(cell), {"text-x": ["24%", "38%", "1,281"]}) != []
    assert check(nb(cell), {"text-x": ["24%", "37%"]}) != []  # 1,281 is unverified


def test_labels_code_and_links_are_not_data():
    text = (
        "In 2023–2026, Q3 covers the 18–24 and 20+ bands; see `share(min_n=100)` "
        "and [the pin](https://x.test/9dd5c163)."
    )
    assert numbers(text) == []


def test_a_band_label_in_the_plural_is_not_data():
    assert numbers("favourable among 18–24s and 0-4s") == []
    assert numbers("49% of 18–24s, against 75% of those 65+") == ["49%", "75%"]
    assert numbers("18–245 and 18–24s1") != []


def test_html_and_format_specs_are_not_data():
    assert numbers('<span style="color:#E07B39"><b>veterans</b></span> rose to 83%<br>') == ["83%"]
    assert numbers(".0%") == [] and numbers("%{y:.1%}") == []


def test_figure_title_annotations_and_labels_are_checked():
    fig = px.scatter(x=[1], y=[2], text=["41%"], title="Veterans distrust most: 41%")
    fig.add_annotation(text="n = 2,472")
    cell = fig_cell(fig, "fig-x")
    assert check(nb(cell), {"fig-x": ["41%", "41%", "2,472"]}) == []
    assert check(nb(cell), {"fig-x": ["41%", "2,472"]}) != []


def test_table_must_equal_the_recomputed_table():
    shown = pd.DataFrame({"2023": ["98.6%"]}, index=["ai_user"])
    assert check(nb(table_cell(shown, "eda-x")), {"eda-x": shown}) == []
    wrong = shown.replace("98.6%", "98.7%")
    assert check(nb(table_cell(shown, "eda-x")), {"eda-x": wrong}) != []


def test_expected_tag_missing_from_the_notebook_is_a_problem():
    assert check(nb(md("No numbers here.")), {"text-gone": ["5%"]}) != []


def test_figure_cell_without_output_is_a_problem():
    cell = nbformat.v4.new_code_cell("fig.show()", metadata={"tags": ["fig-x"]})
    assert check(nb(cell), {"fig-x": []}) != []


def test_script_is_independent_of_the_package():
    assert "trust_but_verify" not in (ROOT / "scripts/verify_notebook.py").read_text()


def test_the_real_notebook_passes():
    script = ROOT / "scripts/verify_notebook.py"
    assert subprocess.run([sys.executable, str(script)]).returncode == 0
