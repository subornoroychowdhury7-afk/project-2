"""End-to-end headless tests for the Streamlit deployment app using Streamlit AppTest."""

from __future__ import annotations

from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_streamlit_app_renders_all_tabs_without_errors() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=60)
    at.run()

    assert not at.exception, f"Streamlit app raised exceptions: {at.exception}"
    assert not at.error, f"Streamlit app rendered error elements: {at.error}"
    assert len(at.tabs) == 4

    # Click "Load Happy Fast Outcall" preset button and verify clean rerun
    happy_btn = [b for b in at.button if "Happy Fast Outcall" in b.label][0]
    happy_btn.click().run()
    assert not at.exception
    assert not at.error

    # Toggle Dark mode button and verify clean rerun
    dark_btn = [b for b in at.button if "Dark" in b.label][0]
    dark_btn.click().run()
    assert not at.exception
    assert not at.error
