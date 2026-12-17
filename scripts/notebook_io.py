"""Read the executed analysis notebook: tagged cells, stored figures, stored tables.

Cell tags are the interface between the notebook, the tests and the scripts:
`setup`, `eda-*` (tables), `fig-*` (figures), `text-*` (markdown that quotes data).
"""

import base64
import re
from pathlib import Path

import nbformat
import numpy as np
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "notebooks/analysis.ipynb"
PLOTLY_MIME = "application/vnd.plotly.v1+json"


def load(path: Path = NOTEBOOK) -> nbformat.NotebookNode:
    return nbformat.read(path, as_version=4)


def tagged(nb: nbformat.NotebookNode) -> dict[str, nbformat.NotebookNode]:
    """Tag -> cell. A tag on two cells is an error."""
    cells: dict[str, nbformat.NotebookNode] = {}
    for cell in nb.cells:
        for tag in cell.metadata.get("tags", []):
            if tag in cells:
                raise ValueError(f"tag {tag!r} is on more than one cell")
            cells[tag] = cell
    return cells


def _name(cell: nbformat.NotebookNode) -> str:
    tags = cell.metadata.get("tags", [])
    return tags[0] if tags else "untagged cell"


def bundle(cell: nbformat.NotebookNode) -> dict:
    """The stored Plotly JSON of a figure cell."""
    for output in cell.get("outputs", []):
        if PLOTLY_MIME in output.get("data", {}):
            return output["data"][PLOTLY_MIME]
    raise ValueError(f"{_name(cell)}: no figure output, run make notebook")


def _decode(value):
    """Plotly stores numeric arrays as base64 typed arrays; turn them back into numbers."""
    if isinstance(value, dict):
        if "bdata" in value and "dtype" in value:
            dtype = np.dtype("<" + value["dtype"].removesuffix("c"))
            array = np.frombuffer(base64.b64decode(value["bdata"]), dtype=dtype)
            if "shape" in value:
                shape = value["shape"]
                shape = [int(s) for s in shape.split(",")] if isinstance(shape, str) else shape
                array = array.reshape(shape)
            return array.tolist()
        return {key: _decode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode(item) for item in value]
    return value


def figure(cell: nbformat.NotebookNode) -> go.Figure:
    stored = _decode(bundle(cell))
    return go.Figure(data=stored["data"], layout=stored["layout"])


def table_html(cell: nbformat.NotebookNode) -> str:
    """The stored HTML of a table cell."""
    for output in cell.get("outputs", []):
        if "text/html" in output.get("data", {}):
            return output["data"]["text/html"]
    raise ValueError(f"{_name(cell)}: no table output, run make notebook")


def plain(text: str) -> str:
    """Text with HTML tags removed; a line break becomes a space, so the words on either side
    of it stay apart ("months.<br>27" reads "months. 27")."""
    return re.sub(r"<[^>]*>", "", re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE))


def _items(value) -> list[str]:
    """A text property that holds one string or an array of them (nested in a heatmap), as a
    flat list of strings."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [text for item in value for text in _items(item)]
    return [] if value in (None, "") else [str(value)]


def footnotes(fig: go.Figure) -> list[str]:
    """The texts placed on the figure as a whole (paper coordinates on both axes), such as the
    source and base note under a chart, in order."""
    return [
        plain(annotation.text or "")
        for annotation in fig.layout.annotations
        if annotation.xref == "paper" and annotation.yref == "paper"
    ]


def figure_texts(fig: go.Figure) -> list[str]:
    """Every text a reader sees on a figure, in this order: title, annotations, trace labels
    (heatmap cells row by row), axis titles and tick texts, the colour bar title, hover text
    of the traces that show any."""
    texts = [fig.layout.title.text or ""]
    texts += [annotation.text or "" for annotation in fig.layout.annotations]
    for trace in fig.data:
        texts += _items(getattr(trace, "text", None))
    for key in fig.layout.to_plotly_json():
        if re.fullmatch(r"[xy]axis\d*", key):
            axis = fig.layout[key]
            texts += _items(axis.title.text) + _items(axis.ticktext)
    texts += _items(fig.layout.coloraxis.colorbar.title.text)
    for trace in fig.data:
        if getattr(trace, "hoverinfo", None) != "skip":
            texts += _items(getattr(trace, "hovertemplate", None))
            texts += _items(getattr(trace, "hovertext", None))
    return [plain(text) for text in texts]
