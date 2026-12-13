"""Tests on the committed analysis notebook: its stored outputs, and a fresh run of it."""

import nbformat

from notebook_io import NOTEBOOK, PLOTLY_MIME, tagged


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
