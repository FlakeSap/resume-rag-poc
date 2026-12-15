# Resume RAG Assistant

A Streamlit app that answers questions about a resume using retrieval-augmented generation (RAG). Claude (`claude-opus-5-5`) writes the answers, grounded in excerpts retrieved from the uploaded `.docx`.

- **Chat:** ask about the resume. Answers cite the excerpts they use (`[S1]`, `[S2]`, ...), and a "Sources" panel shows what was retrieved.
- **Job Match:** paste a job description to get a fit score, matched requirements with evidence, gaps, and suggested resume tweaks.
- **Interview Prep:** generates likely interview questions with suggested answers drawn from the resume.

## How it works

```
.docx upload -> python-docx -> sections (ALL-CAPS headers) -> ~180-word chunks
             -> fastembed (BAAI/bge-small-en-v1.5, local ONNX) -> in-memory numpy index
question     -> query embedding -> cosine top-k -> <resume_excerpts> + question -> Claude (streamed)
```

- The resume, chunks and embeddings live only in the browser session (`st.session_state`). Nothing is written to disk or committed, and `.gitignore` excludes `*.docx`.
- Requests set `fallbacks: "default"` (beta `server-side-fallback-2026-07-01`). If Claude declines a request, the API re-runs it on Anthropic's recommended fallback model.
- Chat history is append-only and sent back exactly as received, which keeps Claude's thinking blocks valid across turns.
- `APP_PASSWORD` gates the app, so a public URL can't spend your API credits.

| Path | Purpose |
|---|---|
| `app.py` | Streamlit UI: password gate, sidebar, the Chat / Job Match / Interview Prep tabs |
| `rag/ingest.py` | `.docx` parsing and section-aware chunking |
| `rag/index.py` | Embeddings, cosine search, and multi-query search for job descriptions |
| `rag/llm.py` | Prompts, context formatting, and the streaming Claude call with error handling |
| `tests/` | pytest suite (synthetic resume, fake Claude client, headless Streamlit `AppTest`) |

## Run locally (Windows)

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements-dev.txt
copy .streamlit\secrets.toml.example .streamlit\secrets.toml   # then paste your API key into it
.venv\Scripts\python -m pytest
.venv\Scripts\streamlit run app.py
```

Get an API key in the [Claude Console](https://platform.claude.com) under API keys. Locally, you can instead leave `ANTHROPIC_API_KEY` empty and sign in with the Anthropic CLI (`ant auth login`), which the SDK picks up automatically. Streamlit Cloud always needs the key.

## Deploy to Streamlit Community Cloud

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub, and allow access to private repositories.
2. Click **Create app** → **Deploy a public app from GitHub**. Choose repository `resume-rag-poc`, branch `main`, and main file path `app.py`.
3. Open **Advanced settings**, choose Python **3.12**, and paste into **Secrets**:
   ```toml
   ANTHROPIC_API_KEY = "sk-ant-..."
   APP_PASSWORD = "your-password"
   ```
4. Click **Deploy**. The first start downloads the embedding model, which takes about a minute.
5. Optional: in the app's **Share** settings, make it private and invite viewers by email.

## Cost

Each question sends about 1.5-3K input tokens (excerpts plus chat history) and gets about 0.5-1K output tokens back, which is roughly $0.01-0.03 at Claude Opus 5.5 prices ($4 / $20 per million tokens). Lower **Claude effort** in the sidebar to make answers faster and cheaper.
