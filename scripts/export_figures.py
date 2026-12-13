"""Export every figure of the executed notebook as a PNG at slide proportions (16:9).

Works on the stored outputs: one PNG per `fig-*` cell, named after the tag without `fig-`,
1920x1080 (the 960x540 notebook figure at scale 2, so the slide shows the same layout).
PNGs in the output folder that no longer have a figure are deleted.

Usage: `make figures` (after `make notebook`; needs Chrome, see `make chrome`).
"""

import sys
from pathlib import Path

import plotly.io as pio

from notebook_io import NOTEBOOK, ROOT, figure, load, tagged

SIZE = (960, 540)
SCALE = 2
FIGURES = ROOT / "reports/figures"

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def png_size(path: Path) -> tuple[int, int]:
    """Width and height of a PNG, read from its header."""
    with path.open("rb") as file:
        header = file.read(24)
    if header[:8] != _PNG_SIGNATURE or header[12:16] != b"IHDR":
        raise ValueError(f"{path.name}: not a PNG file")
    return int.from_bytes(header[16:20], "big"), int.from_bytes(header[20:24], "big")


def export(notebook: Path = NOTEBOOK, out: Path = FIGURES) -> list[Path]:
    """Write one PNG per figure cell and return their paths, in notebook order."""
    figures = {
        tag.removeprefix("fig-"): (tag, figure(cell))
        for tag, cell in tagged(load(notebook)).items()
        if tag.startswith("fig-")
    }
    for tag, fig in figures.values():
        size = (fig.layout.width, fig.layout.height)
        if size != SIZE:
            raise ValueError(f"{tag}: figure is {size[0]}x{size[1]}, expected 960x540")

    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, (_, fig) in figures.items():
        path = out / f"{name}.png"
        pio.write_image(fig, path, width=SIZE[0], height=SIZE[1], scale=SCALE)
        written.append(path)
    for stale in out.glob("*.png"):
        if stale not in written:
            stale.unlink()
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
