# GigaCorp Customer Support chatbot

A production-ready **Retrieval-Augmented Generation (RAG)** chatbot that answers customer questions about GigaCorp using a FAISS vector store, LangGraph orchestration, and a Streamlit chat UI.

---

## Architecture

```
User Question
      │
      ▼
┌─────────────────────────────────────────────────┐
│              Streamlit UI  (app.py)              │
│  ┌──────────┐  chat input  ┌───────────────────┐ │
│  │ Sidebar  │─────────────►│   Chat Display    │ │
│  │ (status, │              │ (history + source │ │
│  │ controls)│              │    citations)     │ │
│  └──────────┘              └───────────────────┘ │
└─────────────────────────────────────────────────┘
      │  run_query(graph, question, messages)
      ▼
┌─────────────────────────────────────────────────┐
│         LangGraph Pipeline  (backend/graph.py)  │
│                                                 │
│  START                                          │
│    │                                            │
│    ▼                                            │
│  condense_question  ← Gemini 3.1 Flash Lite     │
│    │   Rewrites follow-ups into standalone Qs   │
│    ▼                                            │
│  retrieve           ← FAISS similarity search   │
│    │   Returns top-4 relevant FAQ chunks        │
│    ▼                                            │
│  generate           ← Gemini 3.1 Flash Lite     │
│    │   Grounded answer with source citations    │
│    ▼                                            │
│   END  → {"answer": str, "sources": list}       │
└─────────────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────────────┐
│      Vector Store  (vector_store/)               │
│  FAISS index built from data/gigacorp_faq.txt   │
│  Embeddings: models/gemini-embedding-2 (Google) │
└─────────────────────────────────────────────────┘
```

---

## Features

| Feature | Details |
|---|---|
| 🔍 **RAG** | FAISS similarity search over chunked GigaCorp FAQ |
| 🧠 **Multi-turn Memory** | Full conversation history passed to LangGraph on every turn |
| 📚 **Source Citations** | Every answer links back to the source FAQ section & chunk ID |
| ✍️ **Question Condensation** | Follow-up questions auto-rewritten into standalone queries |
| 🎨 **Custom Theme** | Clean dark slate dark-theme designed for desktop customer support desks |
| ⚡ **Cost-Efficient** | Gemini 3.1 Flash Lite for execution nodes — high quality at low cost |
| 🔒 **Secure** | API key loaded from `.env` via `python-dotenv`, never hard-coded |

---

## Prerequisites

- **Python 3.11+**
- **Google AI Studio API key** (with access to `gemini-3.1-flash-lite` and `models/gemini-embedding-2`)
- Internet connection for first-time package installation

---

## Setup

### 1. Clone / navigate to the project

```bash
cd c-support-rag
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure your API key

```bash
# Windows PowerShell
Copy-Item .env.example .env

# macOS / Linux
cp .env.example .env
```

Open `.env` and replace the placeholder with your real key:

```
GOOGLE_API_KEY=your-key-here...
```

### 4. Build the FAISS knowledge index

Run this **once** (and any time you update `data/gigacorp_faq.txt`):

```bash
python -m vector_store.build_index
```

Expected output:
```
Loading document: ...gigacorp_faq.txt
Total chunks created: 61
Embedding chunks using gemini-embedding-2...
FAISS index built and saved to '...faiss_index' (61 chunks).
```

### 5. Launch the app

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

#### Windows one-liner (PowerShell)

```powershell
.\build_and_run.ps1
```

This script installs deps, builds the index if missing, and starts Streamlit — all in one step.

---

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub (ensure `vector_store/faiss_index/` is in `.gitignore` — it will be rebuilt on first run, or you can commit it).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → select your repo and set **Main file path** to `app.py`.
3. Under **Advanced settings → Secrets**, add:
   ```
   GOOGLE_API_KEY = "your-key..."
   ```
4. Click **Deploy**.

> **Note:** On first deploy, click "Rebuild Index" in the sidebar to build the FAISS index on the cloud instance.

---

## File Structure

```
c-support-rag/
├── data/
│   └── gigacorp_faq.txt           # Source knowledge base (40 KB)
├── vector_store/
│   ├── __init__.py
│   ├── build_index.py             # Chunks, embeds & saves FAISS index
│   ├── retriever.py               # Loads FAISS, returns retriever
│   └── faiss_index/               # Generated — created by build_index.py
│       ├── index.faiss
│       └── index.pkl
├── backend/
│   ├── __init__.py
│   ├── prompts.py                 # RAG system prompt + condense-question prompt
│   └── graph.py                  # LangGraph StateGraph pipeline
├── .streamlit/
│   └── config.toml               # Theme + server settings
├── app.py                        # Streamlit chat UI
├── requirements.txt              # Pinned deps for Python 3.11
├── .env.example                  # Template — copy to .env and fill in key
├── build_and_run.ps1             # Windows PowerShell helper script
└── README.md                     # This file
```

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GOOGLE_API_KEY` | ✅ Yes | Your Google AI Studio secret key |

---

## Estimated Token Cost (per conversation turn)

| Step | Model | ~Tokens |
|---|---|---|
| Question condensation | gemini-3.1-flash-lite | ~300 in / 30 out |
| Answer generation | gemini-3.1-flash-lite | ~1 200 in / 250 out |
| Embeddings (query) | models/gemini-embedding-2 | ~20 tokens |
| **Total per turn** | | **~1 800 tokens** |

> All models used are completely free using the Google AI Studio free tier. Index build uses the embedding quota limit.

---

## License

MIT — see `LICENSE` file.
