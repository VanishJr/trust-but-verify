from collections.abc import Iterator
from pathlib import Path

import nbformat
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import pytest
from nbclient import NotebookClient

from export_figures import pinned_chrome, pinned_map_shapes
from notebook_io import NOTEBOOK, figure, load, tagged
from trust_but_verify.build import PROCESSED, RAW
from trust_but_verify.sources import SOURCES


@pytest.fixture(scope="session")
def raw_root() -> Path:
    # Every pinned file must be there: a failed first `make data` can leave empty folders.
    if not all((RAW / source.dest).is_file() for source in SOURCES):
        pytest.skip("run make data first")
    return RAW


def _processed(name: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / f"{name}.parquet")


@pytest.fixture(scope="session")
def core() -> pd.DataFrame:
    return _processed("survey_core")


@pytest.fixture(scope="session")
def survey_2026() -> pd.DataFrame:
    return _processed("survey_2026")


@pytest.fixture(scope="session")
def survey_2026_multi() -> pd.DataFrame:
    return _processed("survey_2026_multi")


@pytest.fixture(scope="session")
def gh_economy_quarter() -> pd.DataFrame:
    return _processed("gh_economy_quarter")


@pytest.fixture(scope="session")
def gh_language_world() -> pd.DataFrame:
    return _processed("gh_language_world")


@pytest.fixture(scope="session")
def gh_topic_world() -> pd.DataFrame:
    return _processed("gh_topic_world")


@pytest.fixture(scope="session")
def data(core, survey_2026, survey_2026_multi, gh_economy_quarter, gh_topic_world):
    """The tables of load_data(), from the conftest fixtures."""
    return {
        "survey_core": core,
        "survey_2026": survey_2026,
        "survey_2026_multi": survey_2026_multi,
        "gh_economy_quarter": gh_economy_quarter,
        "gh_topic_world": gh_topic_world,
    }


@pytest.fixture(scope="session")
def nb_data(data, gh_language_world):
    """The tables keyed as the notebook checker expects them."""
    return {**data, "gh_language_world": gh_language_world}


@pytest.fixture(scope="session")
def notebook() -> nbformat.NotebookNode:
    """The committed notebook with its stored outputs."""
    return load()


@pytest.fixture(scope="session")
def figures(notebook) -> dict[str, go.Figure]:
    return {tag: figure(cell) for tag, cell in tagged(notebook).items() if tag.startswith("fig-")}


@pytest.fixture(scope="session")
def executed() -> nbformat.NotebookNode:
    """A fresh in-memory run of the notebook; figures as Plotly JSON only, so no Chrome needed."""
    nb = load()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("PLOTLY_RENDERER", "plotly_mimetype")
        NotebookClient(
            nb,
            timeout=300,
            kernel_name="python3",
            record_timing=False,
            resources={"metadata": {"path": str(NOTEBOOK.parent)}},
        ).execute()
    return nb


@pytest.fixture(scope="session")
def chrome() -> Iterator[None]:
    """Skip unless the Chrome that `make chrome` downloads is there and starts (a 16x9 test
    image). Any other browser is not used: it renders other bytes, or hangs on a CI runner."""
    if pinned_chrome() is None:
        pytest.skip("run make chrome first")
    try:
        pio.to_image(go.Figure(), format="png", width=16, height=9)
    except RuntimeError:  # Plotly's "Chrome not found", or the browser failed to start
        pytest.skip("run make chrome first")
    # the committed PNGs and the notebook's own PNGs are renders of the pinned map shapes
    with pinned_map_shapes():
        yield
