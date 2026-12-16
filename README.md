# Resume RAG Assistant

A Streamlit app that answers questions about a resume using retrieval-augmented generation (RAG). An LLM writes the answers, grounded in excerpts retrieved from the uploaded `.docx`: Claude (`claude-opus-5-5`) or, with a Groq key, `openai/gpt-oss-120b` on Groq.

- **Chat:** ask about the resume. Answers cite the excerpts they use (`[S1]`, `[S2]`, ...), and a "Sources" panel shows what was retrieved.
- **Job Match:** paste a job description to get a fit score, matched requirements with evidence, gaps, and suggested resume tweaks.
- **Interview Prep:** generates likely interview questions with suggested answers drawn from the resume.

## How it works

```
.docx upload -> python-docx -> sections (ALL-CAPS headers) -> ~180-word chunks
             -> fastembed (BAAI/bge-small-en-v1.5, local ONNX) -> in-memory numpy index
question     -> query embedding -> cosine top-k -> <resume_excerpts> + question -> LLM (streamed)
```

**Which LLM answers:** Claude when `ANTHROPIC_API_KEY` is set, otherwise Groq when `RAG_GROQ_API_KEY` is set. The sidebar shows which one is in use. Both use the same prompts, and the **Reasoning effort** setting maps to Claude's `effort` or Groq's `reasoning_effort`.

- The resume, chunks and embeddings live only in the browser session (`st.session_state`). Nothing is written to disk or committed, and `.gitignore` excludes `*.docx`.
- Claude requests set `fallbacks: "default"` (beta `server-side-fallback-2026-07-01`). If Claude declines a request, the API re-runs it on Anthropic's recommended fallback model.
- Chat history is append-only and sent back exactly as received, which keeps Claude's thinking blocks valid across turns. On Groq only the previous question and answer are sent, to stay under the free plan's per-minute token limit (see Cost).
- `APP_PASSWORD` gates the app, so a public URL can't spend your API credits.

| Path | Purpose |
|---|---|
| `app.py` | Streamlit UI: password gate, sidebar, the Chat / Job Match / Interview Prep tabs |
| `rag/ingest.py` | `.docx` parsing and section-aware chunking |
| `rag/index.py` | Embeddings, cosine search, and multi-query search for job descriptions |
| `rag/llm.py` | Prompts, context formatting, and the streaming Claude call with error handling |
| `rag/groq_llm.py` | The same streaming call for Groq, with its own error messages and history window |
| `tests/` | pytest suite (synthetic resume, fake Claude and Groq clients, headless Streamlit `AppTest`) |

## Run locally (Windows)

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements-dev.txt
copy .streamlit\secrets.toml.example .streamlit\secrets.toml   # then paste ONE API key into it
.venv\Scripts\python -m pytest
.venv\Scripts\streamlit run app.py
```

For Claude, get an API key in the [Claude Console](https://platform.claude.com) under API keys. For Groq, create one at [console.groq.com](https://console.groq.com) under API Keys and put it in `RAG_GROQ_API_KEY`, leaving `ANTHROPIC_API_KEY` empty. Locally, you can instead leave `ANTHROPIC_API_KEY` empty and sign in with the Anthropic CLI (`ant auth login`), which the SDK picks up automatically. Streamlit Cloud always needs a key.

## Deploy to Streamlit Community Cloud

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub, and allow access to private repositories.
2. Click **Create app** → **Deploy a public app from GitHub**. Choose repository `resume-rag-poc`, branch `main`, and main file path `app.py`.
3. Open **Advanced settings**, choose Python **3.12**, and paste into **Secrets** one of the two keys plus the password:
   ```toml
   ANTHROPIC_API_KEY = "sk-ant-..."   # or: RAG_GROQ_API_KEY = "gsk_..."
   APP_PASSWORD = "your-password"
   ```
4. Click **Deploy**. The first start downloads the embedding model, which takes about a minute.
5. Optional: in the app's **Share** settings, make it private and invite viewers by email.

## Cost

**Claude:** the first question sends about 1.5-3K input tokens and gets about 0.5-1K output tokens back, roughly $0.01-0.03 at Claude Opus 5.5 prices ($4 / $20 per million tokens). The whole chat is resent with each question, so by the 10th question a request is closer to 15-20K input tokens. Lower **Reasoning effort** in the sidebar to make answers faster and cheaper.

**Groq:** the free plan costs nothing but has small limits. A free key for `openai/gpt-oss-120b` allows, for example, 8,000 tokens a minute and 100 requests a day, and Groq counts the answer-length cap (`MAX_TOKENS` = 3,000 in `rag/groq_llm.py`) against the per-minute limit. So the app sends only the last exchange of history, and asking several questions within a minute can return a rate-limit message: wait a few seconds and ask again. If a request is too large, lower **Excerpts per question** or shorten the pasted job description.
