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


def printed(text, tag=None):
    output = nbformat.v4.new_output("stream", name="stdout", text=text)
    metadata = {"tags": [tag]} if tag else {}
    return nbformat.v4.new_code_cell("print(text)", metadata=metadata, outputs=[output])


def test_untagged_prose_with_a_number_is_a_problem():
    assert check(nb(md("Distrust reached 37% in 2025.")), {}) == [
        "markdown cell 0: unverified numbers ['37%']"
    ]


def test_a_raw_cell_is_read_like_prose():
    # a raw cell is not run, but the HTML report shows it
    raw = nbformat.v4.new_raw_cell("The top agent was used by 90% of all developers.")
    assert check(nb(raw), {}) == ["raw cell 0: unverified numbers ['90%']"]


def test_a_number_in_a_code_comment_is_a_problem():
    # comments show in the notebook and the HTML report, so they quote no data
    cell = nbformat.v4.new_code_cell("# The top agent keeps 90% of its users\nx = 1")
    assert check(nb(cell), {}) == [
        "code cell 0: numbers in code comments ['90%']; a comment quotes no data"
    ]
    labels = "# Step 1: Plotly Express base chart\n# from 2022 Q4, as in Q8, for 18–24s\nx = 1"
    assert check(nb(nbformat.v4.new_code_cell(labels)), {}) == []


def test_footnote_numbers_are_read_in_order():
    fig = px.scatter(x=[1], y=[2], title="The top agent keeps 46% of its users")
    fig.add_annotation(
        text="27 of 33 agents shown. Smallest group n = 114.",
        xref="paper",
        yref="paper",
        x=0,
        y=-0.1,
    )
    cell = fig_cell(fig, "fig-x")
    # a figure's entry lists its footnote's numbers last, in the order shown
    assert check(nb(cell), {"fig-x": ["46%", "27", "33", "114"]}) == []
    assert check(nb(cell), {"fig-x": ["46%", "33", "27", "114"]}) == [
        "fig-x: footnote numbers in the wrong order: shown ['27', '33', '114'], "
        "expected ['33', '27', '114']"
    ]


def test_tagged_prose_must_match_the_recomputed_numbers():
    cell = md("Distrust rose from 24% to 37% (n = 1,281).", tag="text-x")
    assert check(nb(cell), {"text-x": ["24%", "37%", "1,281"]}) == []
    assert check(nb(cell), {"text-x": ["24%", "38%", "1,281"]}) != []
    assert check(nb(cell), {"text-x": ["24%", "37%"]}) != []  # 1,281 is unverified


def test_swapped_numbers_in_prose_are_a_problem():
    cell = md("In 2023, 33% of novices used AI tools, against 58% of veterans.", tag="text-x")
    assert check(nb(cell), {"text-x": ["58%", "33%"]}) == [
        "text-x: numbers in the wrong order: shown ['33%', '58%'], expected ['58%', '33%']"
    ]


def test_labels_code_and_links_are_not_data():
    text = (
        "In 2023–2026, Q3 covers the 18–24 and 20+ bands; see `share(min_n=100)` "
        "and [the pin](https://x.test/9dd5c163)."
    )
    assert numbers(text) == []


def test_a_chart_type_name_is_not_data():
    assert numbers("**Intended chart:** 100% stacked bar chart") == []
    assert numbers("all bars reach 100% of respondents") == ["100%"]
    assert numbers('locationmode="ISO-3"') == [] and numbers("ISO-31 codes") != []


def test_a_band_label_in_the_plural_is_not_data():
    assert numbers("favourable among 18–24s and 0-4s") == []
    assert numbers("49% of 18–24s, against 75% of those 65+") == ["49%", "75%"]
    assert numbers("18–245 and 18–24s1") != []


def test_years_back_to_2020_and_quarters_are_labels():
    assert numbers("From 2020 Q1 to 2026Q2, and 2022–2025") == []


def test_a_negative_number_keeps_its_sign():
    assert numbers("rank correlation −0.51 across 49 countries") == ["-0.51", "49"]
    assert numbers("ρ = -0.51 (n = 49)") == ["-0.51", "49"]
    assert numbers("82%-85%, - 29% of 18–24s, 2023-2025") == ["82%", "85%", "29%"]


def test_an_html_entity_is_read_as_the_character_it_shows():
    assert numbers("&#53;&#48;% of veterans, 18&ndash;24s") == ["50%"]


def test_html_and_format_specs_are_not_data():
    assert numbers('<span style="color:#E07B39"><b>veterans</b></span> rose to 83%<br>') == ["83%"]
    assert numbers(".0%") == [] and numbers("%{y:.1%}") == []
    assert numbers("%{fullData.name}, %{customdata[0]}: %{y:,.0f}") == []


def test_a_less_than_sign_does_not_hide_the_numbers_after_it():
    # only a real tag is removed: "<" before a digit is text up to the next ">"
    assert numbers("<5% in most of Africa and 95% in Scandinavia ->") == ["5%", "95%"]


def test_an_x_before_a_number_is_a_times_sign():
    assert numbers("x9.9 in Nigeria, X15 in Kenya, ×2.4 in China") == ["9.9", "15", "2.4"]
    assert numbers("max9, v2x3") == []  # inside a word it is not a sign


def test_html_in_prose_is_a_problem():
    # the HTML report renders it: a form field or a comment could hold a number
    cell = md('Distrust rose. <input value="92%"> <!-- 50% -->')
    assert check(nb(cell), {}) == [
        "markdown cell 0: HTML in prose ['<input value=\"92%\">', '<!-- 50% -->']; "
        "write it in markdown"
    ]


def test_figure_title_annotations_and_labels_are_checked():
    fig = px.scatter(x=[1], y=[2], text=["41%"], title="Veterans distrust most: 41%")
    fig.add_annotation(text="n = 2,472")
    cell = fig_cell(fig, "fig-x")
    assert check(nb(cell), {"fig-x": ["41%", "41%", "2,472"]}) == []
    assert check(nb(cell), {"fig-x": ["41%", "2,472"]}) != []


def test_a_number_after_a_line_break_is_checked():
    fig = px.scatter(x=[1], y=[2])
    fig.add_annotation(text="Source: survey.<br>27 of 33 agents shown<br>51%")
    assert check(nb(fig_cell(fig, "fig-x")), {"fig-x": ["27", "33"]}) == [
        "fig-x: unverified numbers ['51%']"
    ]


def test_axis_titles_and_hover_text_are_checked():
    fig = px.line(x=[1, 2], y=[1, 2], labels={"y": "Share using AI tools (mean 78%)"})
    fig.update_traces(hovertemplate="%{x}: 51%")
    assert check(nb(fig_cell(fig, "fig-x")), {"fig-x": []}) == [
        "fig-x: unverified numbers ['78%', '51%']"
    ]


def test_heatmap_cells_and_colour_bar_title_are_checked():
    fig = px.imshow([[0.034, 0.336]], x=["a", "b"], y=["c"])
    fig.update_traces(text=[["3%", "34%"]], texttemplate="%{text}")
    # not via labels: px copies those into the hover
    fig.update_layout(coloraxis_colorbar_title_text="Share (max 34%)")
    assert check(nb(fig_cell(fig, "fig-x")), {"fig-x": ["3%", "34%"]}) == [
        "fig-x: unverified numbers ['34%']"
    ]


def test_output_of_a_cell_no_check_reads_is_a_problem():
    untagged = printed("Veterans who distrust AI output in 2025: 52%\n")
    assert check(nb(untagged), {}) == [
        "code cell 0: shows output that no check reads (stream); "
        "tag it setup, eda-* or fig-*, or remove the output"
    ]
    other_tag = table_cell(pd.DataFrame({"2025": ["46.0%"]}, index=["20+"]), "tbl-q3")
    assert check(nb(other_tag), {}) != []


def test_a_print_in_a_figure_or_table_cell_is_a_problem():
    figure_cell = fig_cell(px.line(x=[1], y=[1]), "fig-x")
    figure_cell.outputs.insert(0, printed("51%\n").outputs[0])
    assert check(nb(figure_cell), {"fig-x": []}) != []
    table = pd.DataFrame({"2023": ["98.6%"]}, index=["ai_user"])
    shown = table_cell(table, "eda-x")
    shown.outputs.append(printed("51%\n").outputs[0])
    assert check(nb(shown), {"eda-x": table}) != []


def test_a_figure_output_holds_only_the_figure_and_its_png():
    # a static viewer shows another copy, such as text/markdown, instead of the checked figure
    cell = fig_cell(px.line(x=[1], y=[1]), "fig-x")
    cell.outputs[0].data["image/png"] = "iVBORw0KGgo="
    assert check(nb(cell), {"fig-x": []}) == []
    cell.outputs[0].data["text/markdown"] = "Distrust reached 92%"
    assert check(nb(cell), {"fig-x": []}) == [
        "fig-x: output holds unchecked copies ['text/markdown']; keep the figure and its PNG only"
    ]
    table = pd.DataFrame({"2023": ["98.6%"]}, index=["ai_user"])
    shown = table_cell(table, "eda-x")
    shown.outputs[0].data["text/markdown"] = "| 2023 |\n| 99.9% |"
    assert check(nb(shown), {"eda-x": table}) != []


def test_setup_output_must_match_the_recomputed_numbers():
    cell = printed("Loaded: 234,715 respondents, 4 survey years\n", tag="setup")
    assert check(nb(cell), {"setup": ["234,715", "4"]}) == []
    assert check(nb(cell), {"setup": ["234,716", "4"]}) != []
    assert check(nb(cell), {}) != []  # the setup numbers must be registered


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


def test_script_explains_its_rules_without_outside_labels():
    # a label from a planning note means nothing to a reader of the repository
    assert "definition A" not in (ROOT / "scripts/verify_notebook.py").read_text()


def test_the_real_notebook_passes():
    script = ROOT / "scripts/verify_notebook.py"
    assert subprocess.run([sys.executable, str(script)]).returncode == 0
