import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"


def test_app_renders_form():
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    assert len(at.title) >= 1
    assert len(at.number_input) >= 4
    assert len(at.slider) >= 3
    assert len(at.button) >= 1


def test_app_predicts_on_submit():
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    at.button[0].click().run()
    assert not at.exception
    assert len(at.metric) >= 1