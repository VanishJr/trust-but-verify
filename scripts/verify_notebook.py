"""Recompute every number a reader sees in the notebook and compare it with what is shown.

Works on the stored outputs of the executed notebook. The expected numbers are recomputed
here from the processed survey table with plain pandas; this script does not import the
project package, so a bug there cannot hide itself.

Rules:
- A markdown cell's numbers must equal the numbers registered under its tag
  (no tag, or no entry: it must contain none).
- A `fig-*` cell's numbers (title, annotations, trace labels) must equal its entry.
- An `eda-*` cell's displayed table must equal its entry, cell by cell, as text.
- Every registered tag must exist in the notebook.

Usage: `make verify` (after `make notebook`).
"""

import re
import sys
from collections import Counter
from io import StringIO

import nbformat
import pandas as pd

from notebook_io import ROOT, figure, figure_texts, load, table_html

Expected = dict[str, list[str] | pd.DataFrame]

_RANGES = ["18-24", "25-34", "35-44", "45-54", "55-64", "25-64", "0-4", "5-9", "10-19"]
_OPEN_ENDED = ["65+", "20+"]

# Things that look like numbers but are labels, not data.
CONSTANTS = [
    r"(?<![\w.,#])202[3-6](?![\d%])",  # survey years
    r"\bQ(?:10|[1-9])\b",  # question numbers
    *[rf"(?<![\w.,]){a}[-–]{b}(?![\w%])" for a, b in (r.split("-") for r in _RANGES)],
    *[rf"(?<![\w.,]){label[:-1]}\+" for label in _OPEN_ENDED],
    r"ODbL 1\.0",
    r"CC0 1\.0",
    r"16:9",
]
_REMOVED_FIRST = [
    r"```.*?```",  # fenced code
    r"`[^`]*`",  # code spans
    r"\]\([^)]*\)",  # link targets
    r"https?://\S+",  # bare URLs
    r"<[^>]*>",  # HTML tags
]
_NUMBER = re.compile(r"(?<![\w.#])\d+(?:,\d{3})*(?:\.\d+)?%?")


def numbers(text: str) -> list[str]:
    """The data numbers in a text, in order."""
    for pattern in [*_REMOVED_FIRST, *CONSTANTS]:
        text = re.sub(pattern, " ", text, flags=re.DOTALL)
    return _NUMBER.findall(text)


def _compare(name: str, found: list[str], want: list[str]) -> list[str]:
    """Problems when `found` and `want` differ as multisets."""
    remaining = Counter(want)
    unverified = []
    for number in found:
        if remaining[number] > 0:
            remaining[number] -= 1
        else:
            unverified.append(number)
    missing = list(remaining.elements())
    problems = []
    if unverified:
        problems.append(f"{name}: unverified numbers {unverified}")
    if missing:
        problems.append(f"{name}: expected numbers not shown {missing}")
    return problems


def _read_table(html: str) -> pd.DataFrame:
    """A displayed table read back as text, exactly as the reader sees it."""
    options = {"thousands": None, "keep_default_na": False}
    width = len(pd.read_html(StringIO(html), **options)[0].columns)
    as_text = {column: str for column in range(width)}
    return pd.read_html(StringIO(html), converters=as_text, **options)[0]


def _compare_table(tag: str, html: str, want: pd.DataFrame) -> list[str]:
    shown, expected = _read_table(html), _read_table(want.to_html())
    if list(shown.columns) != list(expected.columns) or shown.shape != expected.shape:
        return [
            f"{tag}: table shape differs: shown {list(shown.columns)} x {len(shown)} rows, "
            f"expected {list(expected.columns)} x {len(expected)} rows"
        ]
    return [
        f"{tag}: table differs at {shown.iat[r, 0]!r} / {column!r}: "
        f"shown {shown.iat[r, c]!r}, expected {expected.iat[r, c]!r}"
        for r in range(len(shown))
        for c, column in enumerate(shown.columns)
        if shown.iat[r, c] != expected.iat[r, c]
    ]


def _review(nb: nbformat.NotebookNode, expected: Expected) -> tuple[list[str], dict[str, int]]:
    """Problems, and the count of verified numbers per cell that shows any."""
    problems: list[str] = []
    verified: dict[str, int] = {}
    present = set()
    for index, cell in enumerate(nb.cells):
        tags = cell.metadata.get("tags", [])
        tag = tags[0] if tags else None
        present.update(tags)
        name = tag or f"{cell.cell_type} cell {index}"
        want = expected.get(tag, []) if tag else []

        if cell.cell_type == "markdown" or (tag or "").startswith("fig-"):
            if isinstance(want, pd.DataFrame):
                problems.append(f"{name}: a table is registered, but the cell shows text")
                continue
            if cell.cell_type == "markdown":
                found = numbers(cell.source)
            else:
                try:
                    found = [n for text in figure_texts(figure(cell)) for n in numbers(text)]
                except ValueError as error:
                    problems.append(str(error))
                    continue
            cell_problems = _compare(name, found, want)
        elif (tag or "").startswith("eda-"):
            if not isinstance(want, pd.DataFrame):
                problems.append(f"{name}: no expected table registered")
                continue
            try:
                html = table_html(cell)
            except ValueError as error:
                problems.append(str(error))
                continue
            cell_problems = _compare_table(name, html, want)
            found = [n for value in _read_table(html).to_numpy().ravel() for n in numbers(value)]
        else:
            continue

        problems += cell_problems
        if found and not cell_problems:
            verified[name] = len(found)

    problems += [
        f"{tag}: registered, but no cell has this tag" for tag in expected if tag not in present
    ]
    return problems, verified


def check(nb: nbformat.NotebookNode, expected: Expected) -> list[str]:
    """Problems found in the notebook; empty when every shown number is verified."""
    return _review(nb, expected)[0]


def expected_from_data(core: pd.DataFrame) -> Expected:
    """Every number the notebook shows, recomputed from `survey_core` and formatted as shown."""
    expected: Expected = {}
    return expected


def main() -> int:
    core = pd.read_parquet(ROOT / "data/processed/survey_core.parquet")
    problems, verified = _review(load(), expected_from_data(core))
    if problems:
        print("\n".join(problems))
        return 1
    print(f"verified: {sum(verified.values())} numbers in {len(verified)} cells")
    return 0


if __name__ == "__main__":
    sys.exit(main())
