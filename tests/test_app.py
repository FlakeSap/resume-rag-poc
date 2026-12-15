"""Headless UI tests with Streamlit's AppTest (no browser, no API calls)."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

APP = "../app.py"


def test_password_gate_blocks_until_correct_password():
    at = AppTest.from_file(APP, default_timeout=60)
    at.secrets["APP_PASSWORD"] = "letmein"
    at.run()
    assert not at.exception
    assert at.text_input[0].label == "Password"
    assert len(at.tabs) == 0 and len(at.info) == 0

    at.text_input[0].input("wrong")
    at.button[0].click()
    at.run()
    assert any("Wrong password" in e.value for e in at.error)

    at.text_input[0].input("letmein")
    at.button[0].click()
    at.run()
    assert not at.exception
    assert any("Upload a resume" in i.value for i in at.info)


def test_no_password_shows_upload_prompt_and_settings():
    at = AppTest.from_file(APP, default_timeout=60)
    at.secrets["APP_PASSWORD"] = ""
    at.run()
    assert not at.exception
    assert any("Upload a resume" in i.value for i in at.info)
    assert at.sidebar.slider[0].value == 4
    assert at.sidebar.selectbox[0].value == "medium"
