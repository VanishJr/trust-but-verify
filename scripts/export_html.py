"""Export the executed notebook as `reports/analysis.html`, with interactive figures.

Works on the stored outputs, nothing is run again. Each figure output gets an HTML version made
from its stored Plotly JSON and loses its PNG copy, so the report shows interactive plots.
plotly.js is loaded once, from the CDN, by the first figure. The notebook itself is not changed.

Usage: `make html` (after `make notebook`).
"""

import copy
import sys

import nbformat
import plotly.io as pio
from nbconvert import HTMLExporter

from notebook_io import PLOTLY_MIME, ROOT, figure, load, tagged

REPORT = ROOT / "reports/analysis.html"
TITLE = "Trust, but Verify"  # the browser tab's title; the notebook's own title is its first cell


def with_html_figures(nb: nbformat.NotebookNode) -> nbformat.NotebookNode:
    """A copy of the notebook in which every figure output shows as an interactive plot."""
    nb = copy.deepcopy(nb)
    figures = [(tag, cell) for tag, cell in tagged(nb).items() if tag.startswith("fig-")]
    for index, (tag, cell) in enumerate(figures):
        html = pio.to_html(
            figure(cell),
            full_html=False,
            include_plotlyjs="cdn" if index == 0 else False,
            div_id=tag,
            config={"displaylogo": False},
        )
        for output in cell.outputs:
            data = output.get("data", {})
            if PLOTLY_MIME in data:
                data["text/html"] = html
                data.pop("image/png", None)
    return nb


def build(nb: nbformat.NotebookNode) -> str:
    """The HTML report of a notebook, as text."""
    resources = {"metadata": {"name": TITLE}}
    exporter = HTMLExporter(template_name="lab")
    return exporter.from_notebook_node(with_html_figures(nb), resources=resources)[0]


def main() -> int:
    html = build(load())
    REPORT.write_text(html, encoding="utf-8")
    print(f"exported {REPORT.relative_to(ROOT)} ({len(html.encode('utf-8')) // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
