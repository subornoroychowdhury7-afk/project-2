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
    assert at.session_state["w_remarks"].startswith("Not resolved at all")
    assert "1 / 5" in at.markdown[2].value or any("1 / 5" in m.value for m in at.markdown)

    # Click "Load Happy Fast Outcall" preset button and verify prediction updates to 5 / 5
    happy_btn = [b for b in at.button if "Happy Fast Outcall" in b.label][0]
    happy_btn.click().run()
    assert not at.exception
    assert not at.error
    assert at.session_state["w_channel"] == "Outcall"
    assert any("5 / 5" in m.value for m in at.markdown)

    # Simulate user manually mutating remarks text area, then re-clicking Happy preset resets it
    at.text_area[0].input("Terrible broken experience never resolved").run()
    assert at.session_state["w_remarks"] == "Terrible broken experience never resolved"
    happy_btn = [b for b in at.button if "Happy Fast Outcall" in b.label][0]
    happy_btn.click().run()
    assert at.session_state["w_remarks"] == "Very good and quick support, thank you!"
    assert any("5 / 5" in m.value for m in at.markdown)

    # Switch back to High-Risk Angry Email preset and verify prediction returns to 1 / 5
    angry_btn = [b for b in at.button if "High-Risk Angry Email" in b.label][0]
    angry_btn.click().run()
    assert at.session_state["w_channel"] == "Email"
    assert any("1 / 5" in m.value for m in at.markdown)
    assert any("E[CSAT]" in m.value for m in at.markdown)

    # Switch Category selectbox directly and verify Sub-category updates without error
    cat_sb = [sb for sb in at.selectbox if sb.label == "Category"][0]
    cat_sb.select("Returns").run()
    assert not at.exception
    assert not at.error
    assert at.session_state["w_category"] == "Returns"

    # Toggle Dark mode button and verify clean rerun
    dark_btn = [b for b in at.button if "Dark" in b.label][0]
    dark_btn.click().run()
    assert not at.exception
    assert not at.error
