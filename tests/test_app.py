"""Smoke test: the Streamlit app runs without errors (uses Streamlit's AppTest)."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def test_app_runs():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert at.metric[3].value in {"RISING", "FALLING", "STABLE"}


def test_app_other_region():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.selectbox[0].select("California").run()
    at.radio[0].set_value("organic").run()
    assert not at.exception
