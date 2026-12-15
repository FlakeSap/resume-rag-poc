"""stream_answer tests with a fake client: no network, no API key."""

from __future__ import annotations

from types import SimpleNamespace

from rag.llm import FALLBACK_BETA, MODEL, StreamResult, stream_answer


class FakeStream:
    def __init__(self, texts, final):
        self.text_stream = iter(texts)
        self._final = final

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self._final


class FakeClient:
    def __init__(self, texts, final):
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))
        self._texts, self._final = texts, final

    def _stream(self, **kwargs):
        self.calls.append(kwargs)
        return FakeStream(self._texts, self._final)


def test_stream_answer_yields_text_and_sends_expected_params():
    final = SimpleNamespace(stop_reason="end_turn", content=["block"], model=MODEL)
    client = FakeClient(["Hello ", "world"], final)
    result = StreamResult()
    messages = [{"role": "user", "content": "hi"}]

    text = "".join(stream_answer(client, "system prompt", messages, "low", result))

    assert text == "Hello world"
    assert result.final is final and result.error is None and result.notice is None
    call = client.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["betas"] == [FALLBACK_BETA]
    assert call["fallbacks"] == "default"
    assert call["output_config"] == {"effort": "low"}
    assert call["system"] == "system prompt"
    assert call["messages"] == messages
    assert "thinking" not in call and "temperature" not in call


def test_refusal_and_truncation_notices():
    refused = StreamResult(final=SimpleNamespace(stop_reason="refusal"))
    truncated = StreamResult(final=SimpleNamespace(stop_reason="max_tokens"))
    assert "declined" in refused.notice
    assert "cut off" in truncated.notice
