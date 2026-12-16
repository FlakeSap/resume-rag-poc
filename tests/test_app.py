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


def llm_caption(anthropic_key: str, groq_key: str) -> str:
    at = AppTest.from_file(APP, default_timeout=60)
    at.secrets["APP_PASSWORD"] = ""
    at.secrets["ANTHROPIC_API_KEY"] = anthropic_key
    at.secrets["RAG_GROQ_API_KEY"] = groq_key
    at.run()
    assert not at.exception
    return next(c.value for c in at.sidebar.caption if c.value.startswith("LLM:"))


def test_groq_is_used_when_only_its_key_is_set():
    assert "Groq openai/gpt-oss-120b" in llm_caption("", "gsk_test")


def test_claude_wins_when_both_keys_are_set():
    assert "Claude claude-opus-5-5" in llm_caption("sk-ant-test", "gsk_test")
    assert "Claude" in llm_caption("", "")
