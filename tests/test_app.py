from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_app_starts_and_shows_respondents():
    at = AppTest.from_file(str(APP)).run(timeout=60)
    assert not at.exception
    assert at.metric[0].value == "234,715"
    assert at.metric[1].value == "83%"
