"""Claude calls: prompts, context formatting and a streaming helper."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from html import escape
from typing import Any

import anthropic

from rag.ingest import Chunk

PROVIDER = "Claude"
MODEL = "claude-opus-5-5"
MAX_TOKENS = 16000  # cost cap for a public demo; answers are short
FALLBACK_BETA = "server-side-fallback-2026-07-01"

CHAT_SYSTEM = """\
You are a resume assistant. You answer questions about one candidate using only \
the resume excerpts sent with each question inside <resume_excerpts>.

- Base every statement on the excerpts. If they don't contain the answer, say the \
resume doesn't mention it. Don't guess, and don't use outside knowledge about the candidate.
- Cite the excerpts you used by id in square brackets, such as [S2], after the \
sentence they support. Use only ids from the excerpts sent with the current question.
- Refer to the candidate by name if the excerpts give it, otherwise as "the candidate".
- Keep answers concise: a short paragraph or a few bullets, in Markdown."""

JOB_MATCH_SYSTEM = """\
You assess how well a candidate fits a job, using only the resume excerpts in \
<resume_excerpts> and the job description in <job_description>. Cite excerpts by id, \
such as [S3]. Never invent experience.

Reply in Markdown with exactly these sections:
### Fit score
A score from 0 to 100, then one sentence explaining it.
### Matched requirements
Bullets of the form: **requirement** - evidence from the resume [S#].
### Gaps
Requirements with no supporting evidence in the excerpts. Add one line noting that \
you saw excerpts, not the whole resume.
### Suggested resume tweaks
3 to 5 concrete edits that would present the existing experience better for this role."""

INTERVIEW_SYSTEM = """\
You help a candidate prepare for interviews, using only the resume excerpts in \
<resume_excerpts> and the target role in <target_role> when one is given.

Write 8 to 10 likely interview questions as a numbered Markdown list, mixing \
technical, project-based and behavioural questions. Under each question, give a \
suggested answer of 2 to 4 sentences in the first person, built only from facts in \
the excerpts, with citations such as [S2]. Where a strong answer needs something the \
excerpts don't show, add a short "Prepare:" note saying what to be ready to explain."""


def make_client(api_key: str | None) -> anthropic.Anthropic:
    """Use the given key, else the SDK's own lookup (ANTHROPIC_API_KEY or `ant auth login`)."""
    return anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()


def build_context(hits: list[tuple[Chunk, float]]) -> str:
    sources = [
        f'<source id="S{i}" section="{escape(chunk.section)}">\n{chunk.text}\n</source>'
        for i, (chunk, _score) in enumerate(hits, start=1)
    ]
    return "<resume_excerpts>\n" + "\n".join(sources) + "\n</resume_excerpts>"


@dataclass
class StreamResult:
    """Filled in by stream_answer once the generator is exhausted."""

    final: Any = None  # a Claude BetaMessage, or rag.groq_llm.FinalMessage
    error: str | None = None

    @property
    def notice(self) -> str | None:
        """A user-facing note for answers that ended abnormally."""
        if self.final is None:
            return None
        if self.final.stop_reason == "refusal":
            return "Claude declined to answer this request."
        if self.final.stop_reason == "max_tokens":
            return "The answer hit the length limit and was cut off."
        return None


def stream_answer(
    client: anthropic.Anthropic,
    system: str,
    messages: list,
    effort: str,
    result: StreamResult,
) -> Iterator[str]:
    """Stream Claude's text. On exit, `result.final` or `result.error` is set."""
    try:
        with client.beta.messages.stream(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            betas=[FALLBACK_BETA],
            fallbacks="default",  # re-run a declined request on the recommended fallback model
            output_config={"effort": effort},
            system=system,
            messages=messages,
        ) as stream:
            yield from stream.text_stream
            result.final = stream.get_final_message()
    except anthropic.AuthenticationError:
        result.error = "The Anthropic API key was rejected. Check ANTHROPIC_API_KEY in your Streamlit secrets."
    except anthropic.PermissionDeniedError:
        result.error = "This API key isn't allowed to use the model. Check the key's workspace in the Claude Console."
    except anthropic.RateLimitError:
        result.error = "Rate limited by the Anthropic API. Wait a moment and try again."
    except anthropic.BadRequestError as exc:
        result.error = f"The request was rejected: {exc.message}"
    except anthropic.APIStatusError as exc:
        result.error = f"Anthropic API error ({exc.status_code}). Try again shortly."
    except anthropic.APIConnectionError:
        result.error = "Couldn't reach the Anthropic API. Check the network connection."
    except TypeError as exc:
        # The SDK raises TypeError when it finds no credential at all.
        if "authentication method" not in str(exc):
            raise
        result.error = "No Anthropic credentials found. Add ANTHROPIC_API_KEY to .streamlit/secrets.toml."
