"""End-to-end Streamlit AppTest verification for fraudscope/demo/midsem_app.py."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest


def test_midsem_streamlit_app_renders_without_errors() -> None:
    at = AppTest.from_file("fraudscope/demo/midsem_app.py", default_timeout=60)
    at.run()
    assert not at.exception, f"Streamlit app raised exception: {at.exception}"
    assert len(at.title) >= 1
    assert len(at.dataframe) >= 5
    assert len(at.metric) == 5

    # Switch typology filter to APP and rerun to verify interactive inspection
    at.selectbox[0].set_value("APP").run()
    assert not at.exception, f"Streamlit rerun raised exception: {at.exception}"
    assert len(at.metric) == 5
