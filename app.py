"""Resume RAG Assistant: Streamlit UI over a .docx resume, answered by Claude or Groq."""

from __future__ import annotations

import hashlib
import hmac
import io
from zipfile import BadZipFile

import streamlit as st
from docx.opc.exceptions import PackageNotFoundError
from streamlit.errors import StreamlitSecretNotFoundError

from rag import groq_llm, llm
from rag.index import EMBED_MODEL, ResumeIndex, load_embedder, split_requirements
from rag.ingest import chunk_sections, load_docx
from rag.llm import CHAT_SYSTEM, INTERVIEW_SYSTEM, JOB_MATCH_SYSTEM, StreamResult, build_context

BACKENDS = {llm.PROVIDER: llm, groq_llm.PROVIDER: groq_llm}

INTERVIEW_QUERIES = [
    "key projects, achievements and measurable impact",
    "technical skills, tools and platforms",
    "leadership, teamwork and working with stakeholders",
    "certifications and education",
]

st.set_page_config(page_title="Resume RAG Assistant", page_icon="📄", layout="wide")


# ---------- helpers ----------

def secret(name: str) -> str | None:
    try:
        value = st.secrets.get(name)
    except StreamlitSecretNotFoundError:  # no secrets.toml at all
        return None
    return str(value) if value else None


@st.cache_resource(show_spinner="Loading the embedding model (downloaded once on first start)...")
def get_embedder():
    return load_embedder()


def choose_backend() -> tuple[str, str | None]:
    """Claude when ANTHROPIC_API_KEY is set, else Groq when RAG_GROQ_API_KEY is set.

    With neither key, Claude's SDK looks for credentials itself (`ant auth login`).
    """
    anthropic_key, groq_key = secret("ANTHROPIC_API_KEY"), secret("RAG_GROQ_API_KEY")
    if groq_key and not anthropic_key:
        return groq_llm.PROVIDER, groq_key
    return llm.PROVIDER, anthropic_key


@st.cache_resource
def get_client(provider: str, api_key: str | None):
    return BACKENDS[provider].make_client(api_key)


def require_password() -> None:
    """Block the app until APP_PASSWORD is entered (skipped when none is set)."""
    expected = secret("APP_PASSWORD")
    if not expected or st.session_state.get("authenticated"):
        return
    st.title("Resume RAG Assistant")
    with st.form("login"):
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Enter")
    if submitted:
        if hmac.compare_digest(password.encode(), expected.encode()):
            st.session_state.authenticated = True
            st.rerun()
        st.error("Wrong password.")
    st.stop()


def reset_conversation() -> None:
    st.session_state.api_messages = []  # exactly what was sent to the LLM; append-only
    st.session_state.chat_log = []  # what the chat tab displays
    st.session_state.job_match = None
    st.session_state.interview = None


def init_state(provider: str) -> None:
    if "index" not in st.session_state:
        st.session_state.index = None
        st.session_state.doc_digest = None
        st.session_state.doc_name = None
        reset_conversation()
    # Chat history is kept in the provider's own message format.
    if st.session_state.get("provider") != provider:
        st.session_state.provider = provider
        reset_conversation()


def index_upload(uploaded) -> None:
    """Parse, chunk and embed a new upload; keep it in this session only."""
    if uploaded is None:
        if st.session_state.index is not None:
            st.session_state.update(index=None, doc_digest=None, doc_name=None)
            reset_conversation()
        return
    data = uploaded.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    if digest == st.session_state.doc_digest:
        return
    try:
        chunks = chunk_sections(load_docx(io.BytesIO(data)))
        embedder = get_embedder()
        with st.spinner("Indexing the resume..."):
            index = ResumeIndex.build(chunks, embedder)
    except (PackageNotFoundError, BadZipFile, KeyError, ValueError) as exc:
        st.sidebar.error(f"Couldn't read this file as a .docx resume: {exc}")
        return
    st.session_state.update(index=index, doc_digest=digest, doc_name=uploaded.name)
    reset_conversation()


def render_sources(hits) -> None:
    with st.expander(f"Sources ({len(hits)})"):
        for i, (chunk, score) in enumerate(hits, start=1):
            st.markdown(f"**[S{i}] {chunk.section.title()}** · similarity {score:.2f}")
            st.caption(chunk.text.replace("\n", "  \n"))


def usage_caption(result: StreamResult, model: str) -> str:
    final = result.final
    if final is None:
        return ""
    note = f"{final.usage.input_tokens:,} input · {final.usage.output_tokens:,} output tokens"
    if final.model != model:
        note += f" · answered by fallback model {final.model}"
    return note


def _with_indicator(chunks, placeholder):
    """Show 'Thinking...' until the first token arrives."""
    placeholder.caption("Thinking...")
    try:
        for i, text in enumerate(chunks):
            if i == 0:
                placeholder.empty()
            yield text
    finally:
        placeholder.empty()


def run_llm(system: str, messages: list, effort: str) -> tuple[str, StreamResult, str]:
    """Stream an answer into the current container; return text, result and caption."""
    provider, api_key = choose_backend()
    backend = BACKENDS[provider]
    client = get_client(provider, api_key)
    result = StreamResult()
    placeholder = st.empty()
    text = st.write_stream(
        _with_indicator(backend.stream_answer(client, system, messages, effort, result), placeholder)
    )
    text = text if isinstance(text, str) else ""
    if result.error:
        st.error(result.error)
    elif result.notice:
        st.warning(result.notice)
    caption = usage_caption(result, backend.MODEL)
    if caption:
        st.caption(caption)
    return text, result, caption


def show_saved(saved: dict | None, show_sources: bool) -> None:
    if not saved:
        return
    st.markdown(saved["text"])
    if saved["caption"]:
        st.caption(saved["caption"])
    if show_sources:
        render_sources(saved["sources"])


# ---------- tabs ----------

def chat_tab(index: ResumeIndex, top_k: int, effort: str, show_sources: bool) -> None:
    history = st.container()
    with history:
        for entry in st.session_state.chat_log:
            with st.chat_message(entry["role"]):
                st.markdown(entry["text"])
                if entry.get("caption"):
                    st.caption(entry["caption"])
                if show_sources and entry.get("sources"):
                    render_sources(entry["sources"])

    question = st.chat_input("Ask about the resume, e.g. 'What certifications are listed?'")
    if not question:
        return

    # Retrieve for the question alone and together with the previous question,
    # so follow-ups such as "tell me more about that" still find the right chunks.
    previous = next(
        (e["text"] for e in reversed(st.session_state.chat_log) if e["role"] == "user"), ""
    )
    queries = [question] + ([f"{previous}\n{question}"] if previous else [])
    hits = index.multi_search(queries, k_per_query=top_k, limit=top_k)
    user_turn = {"role": "user", "content": f"{build_context(hits)}\n\nQuestion: {question}"}

    with history:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            text, result, caption = run_llm(
                CHAT_SYSTEM, st.session_state.api_messages + [user_turn], effort
            )
            if show_sources:
                render_sources(hits)

    final = result.final
    if final is not None and final.stop_reason != "refusal" and final.content:
        # Append the turn exactly as sent and received, thinking blocks included.
        st.session_state.api_messages += [user_turn, {"role": "assistant", "content": final.content}]
    st.session_state.chat_log += [
        {"role": "user", "text": question},
        {
            "role": "assistant",
            "text": text or result.error or result.notice or "",
            "sources": hits,
            "caption": caption,
        },
    ]


def job_match_tab(index: ResumeIndex, top_k: int, effort: str, show_sources: bool) -> None:
    st.markdown("Paste a job description to see how well the resume fits it.")
    with st.form("job_match_form"):
        job_description = st.text_area("Job description", height=220)
        submitted = st.form_submit_button("Analyze fit", type="primary")
    if not (submitted and job_description.strip()):
        show_saved(st.session_state.job_match, show_sources)
        return
    hits = index.multi_search(
        split_requirements(job_description), k_per_query=2, limit=min(2 * top_k, 10)
    )
    content = (
        f"{build_context(hits)}\n\n<job_description>\n{job_description.strip()}\n</job_description>"
    )
    text, result, caption = run_llm(JOB_MATCH_SYSTEM, [{"role": "user", "content": content}], effort)
    if show_sources:
        render_sources(hits)
    saved = {"text": text, "sources": hits, "caption": caption}
    st.session_state.job_match = saved if result.final is not None else None


def interview_tab(index: ResumeIndex, top_k: int, effort: str, show_sources: bool) -> None:
    st.markdown("Generate likely interview questions with suggested answers drawn from the resume.")
    with st.form("interview_form"):
        role = st.text_area("Target role or job description (optional)", height=120)
        submitted = st.form_submit_button("Generate questions", type="primary")
    if not submitted:
        show_saved(st.session_state.interview, show_sources)
        return
    queries = INTERVIEW_QUERIES + (split_requirements(role) if role.strip() else [])
    hits = index.multi_search(queries, k_per_query=2, limit=min(2 * top_k, 10))
    content = build_context(hits)
    if role.strip():
        content += f"\n\n<target_role>\n{role.strip()}\n</target_role>"
    content += "\n\nWrite the interview questions and suggested answers."
    text, result, caption = run_llm(INTERVIEW_SYSTEM, [{"role": "user", "content": content}], effort)
    if show_sources:
        render_sources(hits)
    saved = {"text": text, "sources": hits, "caption": caption}
    st.session_state.interview = saved if result.final is not None else None


# ---------- page ----------

require_password()
PROVIDER, _ = choose_backend()
MODEL = BACKENDS[PROVIDER].MODEL
init_state(PROVIDER)

with st.sidebar:
    st.header("Resume")
    uploaded = st.file_uploader(
        "Upload a resume (.docx)",
        type=["docx"],
        help="Kept in this browser session only. Nothing is saved to disk.",
    )
    st.header("Settings")
    top_k = st.slider("Excerpts per question (top-k)", min_value=2, max_value=8, value=4)
    effort = st.selectbox(
        "Reasoning effort",
        ["low", "medium", "high"],
        index=1,
        help="Higher effort thinks longer: better on hard questions, slower and costlier.",
    )
    show_sources = st.toggle("Show retrieved sources", value=True)
    if st.button("Clear chat"):
        reset_conversation()

index_upload(uploaded)

with st.sidebar:
    index = st.session_state.index
    if index is not None:
        st.success(
            f"Indexed **{st.session_state.doc_name}**: "
            f"{len(index.sections)} sections, {len(index.chunks)} chunks."
        )
    st.caption(f"LLM: {PROVIDER} {MODEL} · Embeddings: {EMBED_MODEL}")

st.title("Resume RAG Assistant")
st.caption(
    f"Answers come from {PROVIDER} ({MODEL}), grounded in resume excerpts retrieved for each question."
)

if st.session_state.index is None:
    st.info("Upload a resume (.docx) in the sidebar to begin.")
    st.stop()

chat, job_match, interview = st.tabs(["Chat", "Job Match", "Interview Prep"])
with chat:
    chat_tab(st.session_state.index, top_k, effort, show_sources)
with job_match:
    job_match_tab(st.session_state.index, top_k, effort, show_sources)
with interview:
    interview_tab(st.session_state.index, top_k, effort, show_sources)
