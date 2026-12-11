from pathlib import Path

import pytest

RAW_ROOT = Path(__file__).resolve().parents[1] / "data" / "raw"


@pytest.fixture(scope="session")
def raw_root() -> Path:
    if not (RAW_ROOT / "so").is_dir():
        pytest.skip("run make data first")
    return RAW_ROOT
