# 📚 StudyRAG: Chat with Lecture Notes

Upload lecture PDFs and ask questions about them. Answers cite the file and page number they came from.
StudyRAG remembers the conversation so follow-up questions work, and it can turn your notes into quizzes and flashcards.

**Stack:** Python · LangChain · Hugging Face (sentence-transformers) · ChromaDB · FAISS · Gemini API · FastAPI · SQLite · Docker · Render · RAGAS

```
PDF ──► pypdf (page by page) ──► RecursiveCharacterTextSplitter ──► HF embeddings (all-MiniLM-L6-v2)
                                                                   │  (embedded once)
                                                    ┌──────────────┴──────────────┐
                                                ChromaDB (HNSW, cosine)      FAISS (IndexFlatL2)
                                                    └──────────────┬──────────────┘
question ─► condense with chat history (SQLite) ─► top-k retrieval ─► Gemini ─► answer + [file, p. N]
```

## Features
- **Page-level citations.** PDFs are split page by page, so every chunk belongs to exactly one page and each answer links to `file.pdf#page=N`.
- **Two vector stores, side by side.** Every upload goes into both ChromaDB and FAISS using the *same* vectors. You can switch stores per question, and the **Compare stores** tab shows retrieval results and latency for both.
- **Follow-up questions.** Chat history is saved in SQLite. Before searching, a follow-up like "what are its disadvantages?" is rewritten into a standalone question.
- **Quizzes and flashcards as structured JSON.** Gemini's structured output is validated against Pydantic schemas (exactly 4 options, `answer_index` 0-3, source page). If the model doesn't support structured output, the app falls back to raw-JSON parsing.
- **Evaluation.** RAGAS (faithfulness, answer relevancy, context precision/recall) plus page-level hit@k and MRR, with a grid sweep over chunk size, top-k and prompt.
- **Deploy:** Dockerfile with CPU-only torch and the embedding model baked in, plus a Render blueprint.

## Project layout
```
app/
  main.py          FastAPI routes + wiring
  config.py        settings from env/.env
  ingest.py        PDF → page Documents → chunks
  embeddings.py    Hugging Face embeddings (or fake ones for tests)
  vectorstores.py  ChromaIndex / FaissIndex behind one interface
  rag.py           condense → retrieve → answer with citations
  study_tools.py   quiz + flashcard generation (Pydantic schemas)
  db.py            SQLite: documents, sessions, messages
  static/          single-page UI (vanilla JS, no build step)
eval/
  benchmark_stores.py  Chroma vs FAISS: build time, latency, hit@k, MRR, recall vs exact search
  run_ragas.py         RAGAS score for one configuration
  sweep.py             grid over chunk_size × top_k × prompt
  eval_set.example.json
tests/               pytest, runs offline (fake embeddings + fake LLM)
```

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: smaller CPU-only torch
pip install -r requirements.txt
cp .env.example .env        # paste your Gemini key from https://aistudio.google.com/apikey
uvicorn app.main:app --reload
```
Open http://localhost:8000. The first upload takes a few seconds longer because it downloads the embedding model (~90 MB). API docs are at http://localhost:8000/docs.

### With Docker
```bash
docker compose up --build
```

## Deploy on Render
1. Push this folder to GitHub (`.env` is already in `.gitignore`).
2. On Render: **New → Blueprint →** select the repo. It reads `render.yaml`.
3. Set `GOOGLE_API_KEY` in the dashboard.

Notes:
- The **free plan has no persistent disk**, so uploaded PDFs and the index are wiped on every redeploy or sleep. The blueprint uses `starter` with a 1 GB disk mounted at `/data`. To use the free plan, delete the `disk:` block and change `plan` to `free`.
- Free instances have 512 MB RAM. torch + MiniLM fits, but it's tight with large PDFs. If you see out-of-memory restarts, use `starter`.
- Free instances sleep after ~15 minutes idle, so the first request afterwards is slow.

## Evaluate and tune
1. Put the lecture PDFs you'll test on in `notes/`.
2. Copy `eval/eval_set.example.json` to `eval/eval_set.json` and write **15-30 questions** you know the answers to, with the page numbers where each answer is.
3. Run:
```bash
pip install -r requirements-eval.txt

# Chroma vs FAISS (no API calls, free)
python -m eval.benchmark_stores --pdf-dir notes --eval-set eval/eval_set.json --k 4

# Cheap sweep: retrieval metrics only
python -m eval.sweep --pdf-dir notes --eval-set eval/eval_set.json --no-ragas

# Full RAGAS on the best few configs (uses Gemini; --delay helps with free-tier rate limits)
python -m eval.sweep --pdf-dir notes --eval-set eval/eval_set.json \
    --chunk-sizes 500 800 --top-ks 3 4 --prompts strict concise --delay 4
```
4. Put the winning values in `.env` (`CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `PROMPT_VARIANT`) and record the results here:

| Config | hit@k | MRR | Faithfulness | Answer relevancy | Context precision | Context recall |
|---|---|---|---|---|---|---|
| baseline (chunk 1200, k 2) | | | | | | |
| final (chunk 800, k 4, strict) | | | | | | |

| Store | Build (ms) | Query mean (ms) | p95 (ms) | hit@4 | Recall@4 vs exact |
|---|---|---|---|---|---|
| ChromaDB | | | | | |
| FAISS | | | | | |

What to expect: FAISS `IndexFlatL2` does exact search, so its recall vs exact is 1.0 and queries are very fast at this scale. Chroma uses an approximate HNSW graph and gives you metadata filtering and persistence out of the box. At a few thousand chunks both are fast; the differences only start to matter at much larger scale.

## Tests
```bash
pip install -r requirements-dev.txt
pytest -q
```
Tests use deterministic fake embeddings and a scripted fake LLM, so they need no network access and no API key.

## API
| Method | Path | Purpose |
|---|---|---|
| POST | `/api/documents` | upload one or more PDFs (multipart `files`) |
| GET / DELETE | `/api/documents[/{id}]` | list / delete (removes from both indexes) |
| GET | `/api/documents/{id}/file` | serve the PDF (citations link here with `#page=N`) |
| POST | `/api/chat` | `{question, session_id?, doc_ids?, backend?, top_k?}` |
| POST | `/api/search` | retrieval only, no LLM |
| POST | `/api/quiz`, `/api/flashcards` | `{doc_ids?, topic?, n}` → validated JSON |
| GET | `/api/sessions`, `/api/sessions/{id}/messages` | chat history |
