"""groq_llm.stream_answer tests with a fake client: no network, no API key."""

from __future__ import annotations

from types import SimpleNamespace

import groq
import httpx

from rag import groq_llm
from rag.llm import StreamResult


def chunk(content=None, finish=None, usage=None):
    delta = SimpleNamespace(content=content)
    return SimpleNamespace(
        model=groq_llm.MODEL,
        choices=[SimpleNamespace(delta=delta, finish_reason=finish)],
        usage=usage,
        x_groq=None,
    )


class FakeClient:
    def __init__(self, chunks=None, error=None):
        self.calls = []
        self._chunks, self._error = chunks or [], error
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self._error:
            raise self._error
        return iter(self._chunks)


def history(turns: int) -> list:
    messages = []
    for i in range(turns):
        messages += [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]
    return messages + [{"role": "user", "content": "current"}]


def test_streams_text_and_sends_expected_params():
    usage = SimpleNamespace(prompt_tokens=120, completion_tokens=30)
    client = FakeClient([chunk("Hello "), chunk("world"), chunk(finish="stop", usage=usage)])
    result = StreamResult()

    text = "".join(groq_llm.stream_answer(client, "system prompt", history(0), "high", result))

    assert text == "Hello world"
    assert result.error is None and result.notice is None
    final = result.final
    assert (final.content, final.stop_reason, final.model) == ("Hello world", "end_turn", groq_llm.MODEL)
    assert (final.usage.input_tokens, final.usage.output_tokens) == (120, 30)
    call = client.calls[0]
    assert call["model"] == "openai/gpt-oss-120b"
    assert call["reasoning_effort"] == "high"
    assert call["max_completion_tokens"] == groq_llm.MAX_TOKENS
    assert call["stream"] is True
    assert call["messages"][0] == {"role": "system", "content": "system prompt"}


def test_sends_only_the_last_exchange_of_history():
    client = FakeClient([chunk("ok", finish="stop")])
    list(groq_llm.stream_answer(client, "sys", history(3), "low", StreamResult()))
    sent = [m["content"] for m in client.calls[0]["messages"][1:]]
    assert sent == ["q2", "a2", "current"]


def test_length_finish_reports_truncation():
    client = FakeClient([chunk("partial", finish="length")])
    result = StreamResult()
    list(groq_llm.stream_answer(client, "sys", history(0), "low", result))
    assert result.final.stop_reason == "max_tokens"
    assert "cut off" in result.notice


def _status_error(cls, status: int, message: str):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(status, request=request)
    return cls(message, response=response, body={"error": {"message": message}})


def test_api_errors_become_friendly_messages():
    cases = [
        (groq.AuthenticationError, 401, "bad key", "RAG_GROQ_API_KEY"),
        (groq.RateLimitError, 429, "Limit 8000, try again in 7s", "Limit 8000"),
        (groq.APIStatusError, 413, "Request too large", "per-minute token limit"),
    ]
    for cls, status, message, expected in cases:
        result = StreamResult()
        client = FakeClient(error=_status_error(cls, status, message))
        assert list(groq_llm.stream_answer(client, "sys", history(0), "low", result)) == []
        assert result.final is None
        assert expected in result.error
