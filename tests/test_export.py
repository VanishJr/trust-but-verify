"""Tests for the static export of the notebook's figures (PNG, 1920x1080, for the deck)."""

import base64
import json
from pathlib import Path

import nbformat
import plotly.express as px
import plotly.io as pio
import pytest
from choreographer.browsers import chromium
from plotly.offline import get_plotlyjs_version

from export_figures import (
    FIGURES,
    MANIFEST,
    MAP_SHAPES,
    export,
    figure_hash,
    file_hash,
    pinned_chrome,
    png_size,
)
from notebook_io import NOTEBOOK, PLOTLY_MIME, figure, load, tagged


def notebook_file(tmp_path, **figs):
    """A notebook with one cell per figure, tagged `fig-<name>`, the figure as stored output."""
    cells = []
    for name, fig in figs.items():
        output = nbformat.v4.new_output(
            "display_data", data={PLOTLY_MIME: json.loads(fig.to_json())}
        )
        cells.append(
            nbformat.v4.new_code_cell(
                "fig.show()", metadata={"tags": [f"fig-{name}"]}, outputs=[output]
            )
        )
    path = tmp_path / "notebook.ipynb"
    nbformat.write(nbformat.v4.new_notebook(cells=cells), path)
    return path


@pytest.mark.chrome
def test_export_writes_one_1920x1080_png_per_figure(tmp_path, chrome):
    path = notebook_file(tmp_path, demo=px.line(x=[1, 2], y=[1, 2], width=960, height=540))
    written = export(path, tmp_path / "out")
    assert [p.name for p in written] == ["demo.png"] and png_size(written[0]) == (1920, 1080)


@pytest.mark.chrome
def test_export_removes_pngs_without_a_figure(tmp_path, chrome):
    out = tmp_path / "out"
    out.mkdir()
    (out / "old.png").write_bytes(b"x")
    export(notebook_file(tmp_path, demo=px.line(x=[1], y=[1], width=960, height=540)), out)
    assert sorted(p.name for p in out.iterdir()) == ["demo.png", MANIFEST]


@pytest.mark.chrome
def test_export_records_what_each_png_was_made_from(tmp_path, chrome):
    path = notebook_file(tmp_path, demo=px.line(x=[1, 2], y=[1, 2], width=960, height=540))
    out = tmp_path / "out"
    export(path, out)
    cell = tagged(load(path))["fig-demo"]
    recorded = json.loads((out / MANIFEST).read_text())
    assert recorded == {"demo": {"figure": figure_hash(cell), "png": file_hash(out / "demo.png")}}


def test_chrome_tests_run_only_with_the_downloaded_chrome(monkeypatch, tmp_path):
    # the committed PNGs are renders of the Chrome that `make chrome` downloads; Kaleido hung
    # on a CI runner's own Chrome, and another browser would render other bytes
    missing = tmp_path / "chrome"
    monkeypatch.setattr(chromium, "get_chrome_download_path", lambda mkdir=False: missing)
    monkeypatch.setattr(chromium, "get_old_chrome_download_path", lambda: tmp_path / "old")
    monkeypatch.setenv("BROWSER_PATH", "/usr/bin/true")  # another browser on the machine
    assert pinned_chrome() is None
    missing.write_text("")
    assert pinned_chrome() == str(missing)


def test_static_renders_use_the_pinned_map_shapes(tmp_path, monkeypatch):
    # Plotly loads the shapes of a map from its CDN at every render, and that file changes (it
    # did on 2026-12-22, and q8a.png went stale). The shapes released with the plotly.js that
    # renders the figures are fixed.
    tag = f"v{get_plotlyjs_version()}"
    assert MAP_SHAPES == f"https://cdn.jsdelivr.net/gh/plotly/plotly.js@{tag}/topojson/dist/"
    monkeypatch.setattr(pio.defaults, "topojson", None)
    seen = []

    def write_image(fig, path, **kwargs):
        seen.append(pio.defaults.topojson)
        Path(path).write_bytes(b"png")

    monkeypatch.setattr(pio, "write_image", write_image)
    export(notebook_file(tmp_path, demo=px.line(x=[1], y=[1], width=960, height=540)), tmp_path)
    assert seen == [MAP_SHAPES]
    # only for the export: other renders keep their own setting
    assert pio.defaults.topojson is None


@pytest.mark.chrome
def test_chrome_tests_render_with_the_pinned_map_shapes(chrome):
    # the notebook's own PNGs are checked with pio.to_image, outside export()
    assert pio.defaults.topojson == MAP_SHAPES


def test_export_refuses_a_figure_that_is_not_16_9(tmp_path):
    path = notebook_file(tmp_path, tall=px.line(x=[1], y=[1], width=700, height=700))
    with pytest.raises(ValueError, match="fig-tall.*960x540"):
        export(path, tmp_path / "out")


def test_committed_pngs_match_the_notebook_figures(notebook):
    names = sorted(
        t.removeprefix("fig-") + ".png" for t in tagged(notebook) if t.startswith("fig-")
    )
    assert sorted(p.name for p in FIGURES.glob("*.png")) == names
    assert all(png_size(FIGURES / name) == (1920, 1080) for name in names)


@pytest.mark.chrome
def test_the_notebook_png_of_each_figure_is_a_fresh_render(chrome):
    # static viewers (GitHub, an editor) show this copy instead of the checked figure
    for tag, cell in tagged(load(NOTEBOOK)).items():
        if tag.startswith("fig-"):
            (png,) = [o.data["image/png"] for o in cell.outputs if "image/png" in o.get("data", {})]
            assert base64.b64decode(png) == pio.to_image(figure(cell), format="png"), tag


@pytest.mark.chrome
def test_committed_pngs_are_fresh_renders_of_the_figures(tmp_path, chrome):
    # the manifest only checks itself; a fresh render catches a PNG swapped with its hash
    for path in export(NOTEBOOK, tmp_path):
        assert path.read_bytes() == (FIGURES / path.name).read_bytes(), f"{path.name}: stale"


def test_committed_pngs_were_made_from_the_current_figures(notebook):
    recorded = json.loads((FIGURES / MANIFEST).read_text())
    cells = {t.removeprefix("fig-"): c for t, c in tagged(notebook).items() if t.startswith("fig-")}
    assert sorted(recorded) == sorted(cells)
    for name, cell in cells.items():
        assert recorded[name]["figure"] == figure_hash(cell), f"{name}: run make figures"
        assert recorded[name]["png"] == file_hash(FIGURES / f"{name}.png"), f"{name}.png changed"
