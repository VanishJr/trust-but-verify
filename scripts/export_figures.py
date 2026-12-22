"""Export every figure of the executed notebook as a PNG at slide proportions (16:9).

Works on the stored outputs: one PNG per `fig-*` cell, named after the tag without `fig-`,
1920x1080 (the 960x540 notebook figure at scale 2, so the slide shows the same layout).
PNGs in the output folder that no longer have a figure are deleted. `manifest.json` records,
per PNG, a hash of the stored figure it was made from and a hash of the PNG itself, so a test
without Chrome can tell when a PNG is stale or was replaced.

Usage: `make figures` (after `make notebook`; needs Chrome, see `make chrome`).
"""

import hashlib
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import nbformat
import plotly.io as pio
from choreographer.browsers.chromium import Chromium
from plotly.offline import get_plotlyjs_version

from notebook_io import NOTEBOOK, PLOTLY_MIME, ROOT, figure, load, tagged

SIZE = (960, 540)
SCALE = 2
FIGURES = ROOT / "reports/figures"
MANIFEST = "manifest.json"

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

# Plotly loads the shapes of a map from its CDN at every render, and that file changes (it did
# on 2026-12-22). The shapes released with the plotly.js that renders the figures stay the same.
MAP_SHAPES = (
    f"https://cdn.jsdelivr.net/gh/plotly/plotly.js@v{get_plotlyjs_version()}/topojson/dist/"
)


def pinned_chrome() -> str | None:
    """The Chrome that `make chrome` downloads, or None. The committed PNGs are its renders:
    another browser renders other bytes, and Kaleido hung on a CI runner's own Chrome."""
    try:
        return Chromium.find_browser(skip_local=False, verify_local=True)
    except RuntimeError:  # not downloaded
        return None


@contextmanager
def pinned_map_shapes() -> Iterator[None]:
    """Render maps with MAP_SHAPES inside the block, so a PNG made today is made again
    tomorrow; the setting before is restored after it."""
    before = pio.defaults.topojson
    pio.defaults.topojson = MAP_SHAPES
    try:
        yield
    finally:
        pio.defaults.topojson = before


def png_size(path: Path) -> tuple[int, int]:
    """Width and height of a PNG, read from its header."""
    with path.open("rb") as file:
        header = file.read(24)
    if header[:8] != _PNG_SIGNATURE or header[12:16] != b"IHDR":
        raise ValueError(f"{path.name}: not a PNG file")
    return int.from_bytes(header[16:20], "big"), int.from_bytes(header[20:24], "big")


def figure_hash(cell: nbformat.NotebookNode) -> str:
    """SHA-256 of everything a figure cell stores: the Plotly JSON and the notebook's PNG copy."""
    for output in cell.get("outputs", []):
        if PLOTLY_MIME in output.get("data", {}):
            stored = json.dumps(output["data"], sort_keys=True, ensure_ascii=False)
            return hashlib.sha256(stored.encode("utf-8")).hexdigest()
    raise ValueError("no figure output, run make notebook")


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(notebook: Path = NOTEBOOK, out: Path = FIGURES) -> list[Path]:
    """Write one PNG per figure cell and return their paths, in notebook order."""
    figures = {
        tag.removeprefix("fig-"): (tag, cell, figure(cell))
        for tag, cell in tagged(load(notebook)).items()
        if tag.startswith("fig-")
    }
    for tag, _, fig in figures.values():
        size = (fig.layout.width, fig.layout.height)
        if size != SIZE:
            raise ValueError(f"{tag}: figure is {size[0]}x{size[1]}, expected 960x540")

    out.mkdir(parents=True, exist_ok=True)
    written, manifest = [], {}
    for name, (_, cell, fig) in figures.items():
        path = out / f"{name}.png"
        with pinned_map_shapes():
            pio.write_image(fig, path, width=SIZE[0], height=SIZE[1], scale=SCALE)
        written.append(path)
        manifest[name] = {"figure": figure_hash(cell), "png": file_hash(path)}
    for stale in out.glob("*.png"):
        if stale not in written:
            stale.unlink()
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return written


def main() -> int:
    written = export()
    if not written:
        print("nothing to export")
    for path in written:
        width, height = png_size(path)
        print(f"exported {path.relative_to(ROOT)} ({width}x{height})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
