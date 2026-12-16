"""Groq calls, used when RAG_GROQ_API_KEY is set and ANTHROPIC_API_KEY is not.

Same contract as rag.llm: `stream_answer` yields text and fills a StreamResult whose
`final` exposes the fields app.py reads (model, stop_reason, content, usage).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import groq

from rag.llm import StreamResult

PROVIDER = "Groq"
MODEL = "openai/gpt-oss-120b"  # supports reasoning_effort low / medium / high
# Groq counts max_completion_tokens against the per-minute token limit (8K on the
# free plan), so the cap and the history window together keep a request under it.
MAX_TOKENS = 3000
HISTORY_MESSAGES = 2  # earlier messages sent along: the last question and answer

# Groq finish reasons, in the names StreamResult.notice understands
STOP_REASONS = {"stop": "end_turn", "length": "max_tokens"}


@dataclass
class Usage:
    input_tokens: int
    output_tokens: int


@dataclass
class FinalMessage:
    model: str
    stop_reason: str
    content: str
    usage: Usage


def make_client(api_key: str | None) -> groq.Groq:
    return groq.Groq(api_key=api_key) if api_key else groq.Groq()


def _detail(exc: groq.APIError) -> str:
    """The API's own error message, without the SDK's 'Error code: ...' wrapper."""
    body = exc.body if isinstance(exc.body, dict) else {}
    error = body.get("error", body)
    if isinstance(error, dict) and error.get("message"):
        return str(error["message"])
    return exc.message


def stream_answer(
    client: groq.Groq,
    system: str,
    messages: list,
    effort: str,
    result: StreamResult,
) -> Iterator[str]:
    """Stream the model's text. On exit, `result.final` or `result.error` is set."""
    recent = messages[-(HISTORY_MESSAGES + 1) :]  # starts on a user turn: HISTORY_MESSAGES is even
    try:
        stream = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": system}, *recent],
            max_completion_tokens=MAX_TOKENS,
            reasoning_effort=effort,
            stream=True,
        )
        parts: list[str] = []
        finish, usage, model = None, None, MODEL
        for chunk in stream:
            model = chunk.model or model
            if chunk.choices:
                choice = chunk.choices[0]
                if choice.delta.content:
                    parts.append(choice.delta.content)
                    yield choice.delta.content
                finish = choice.finish_reason or finish
            usage = chunk.usage or (chunk.x_groq.usage if chunk.x_groq else None) or usage
        result.final = FinalMessage(
            model=model,
            stop_reason=STOP_REASONS.get(finish, finish or "end_turn"),
            content="".join(parts),
            usage=Usage(
                usage.prompt_tokens if usage else 0,
                usage.completion_tokens if usage else 0,
            ),
        )
    except groq.AuthenticationError:
        result.error = "The Groq API key was rejected. Check RAG_GROQ_API_KEY in your Streamlit secrets."
    except groq.PermissionDeniedError:
        result.error = f"This Groq key isn't allowed to use {MODEL}. Check the key in the Groq console."
    except groq.RateLimitError as exc:
        result.error = f"Groq rate limit reached: {_detail(exc)}"
    except groq.BadRequestError as exc:
        result.error = f"Groq rejected the request: {_detail(exc)}"
    except groq.APIStatusError as exc:
        if exc.status_code == 413:
            result.error = (
                "This request is larger than your Groq plan's per-minute token limit. "
                "Lower 'Excerpts per question', shorten the text you pasted, or press Clear chat."
            )
        else:
            result.error = f"Groq API error ({exc.status_code}). Try again shortly."
    except groq.APIConnectionError:
        result.error = "Couldn't reach the Groq API. Check the network connection."
    except groq.APIError as exc:  # e.g. an error event in the middle of the stream
        result.error = f"Groq error: {_detail(exc)}"
