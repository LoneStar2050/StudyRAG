"""FastAPI app: upload PDFs, chat with them, generate quizzes and flashcards."""
from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings, get_settings
from .db import Database
from .embeddings import get_embeddings
from .ingest import pdf_to_chunks
from .rag import RAGService
from .study_tools import FlashcardDeck, Quiz, make_flashcards, make_quiz
from .vectorstores import VectorIndex, build_index

log = logging.getLogger("studyrag")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
STATIC_DIR = Path(__file__).parent / "static"


# ---------- request / response models ----------
class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None
    doc_ids: list[str] | None = None
    backend: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    doc_ids: list[str] | None = None
    backend: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)


class StudyRequest(BaseModel):
    doc_ids: list[str] | None = None
    topic: str | None = None
    n: int = Field(default=5, ge=1, le=20)
    backend: str | None = None


# ---------- wiring ----------
class Container:
    """Builds heavy objects (embedding model, indexes) on first use, not at import."""

    def __init__(self, settings: Settings, llm_factory: Callable[[], BaseChatModel] | None = None):
        self.settings = settings
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        self.db = Database(settings.sqlite_path)
        self._llm_factory = llm_factory
        self._indexes: dict[str, VectorIndex] | None = None
        self._rag: RAGService | None = None

    @property
    def embeddings(self):
        return get_embeddings(self.settings.embedding_provider, self.settings.embedding_model)

    @property
    def indexes(self) -> dict[str, VectorIndex]:
        if self._indexes is None:
            self._indexes = {
                b: build_index(b, self.embeddings, self.settings.data_dir) for b in self.settings.backends
            }
        return self._indexes

    def llm(self) -> BaseChatModel:
        if self._llm_factory:
            return self._llm_factory()
        from .llm import make_chat_model

        try:
            return make_chat_model(self.settings)
        except RuntimeError as e:
            raise HTTPException(503, str(e))

    @property
    def rag(self) -> RAGService:
        if self._rag is None:
            default = self.settings.default_backend
            if default not in self.settings.backends:
                default = self.settings.backends[0]
            self._rag = RAGService(
                self.indexes, self.llm, default, self.settings.top_k, self.settings.prompt_variant
            )
        return self._rag


def create_app(settings: Settings | None = None, llm_factory=None) -> FastAPI:
    settings = settings or get_settings()
    c = Container(settings, llm_factory)
    app = FastAPI(title="StudyRAG", version=__version__, description="Chat with your lecture notes")
    app.state.container = c

    # Sync (def) endpoints run in FastAPI's thread pool, so embedding and LLM
    # calls don't block the event loop.

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__}

    @app.get("/api/config")
    def config():
        return {
            "backends": settings.backends,
            "default_backend": c.rag.default_backend,
            "top_k": settings.top_k,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "embedding_model": settings.embedding_model,
            "llm": settings.openai_model if settings.llm_provider == "openai" else settings.gemini_model,
        }

    # ----- documents -----
    @app.post("/api/documents")
    def upload(files: list[UploadFile] = File(...)):
        results = []
        for f in files:
            name = Path(f.filename or "notes.pdf").name
            if not name.lower().endswith(".pdf"):
                raise HTTPException(400, f"{name}: only PDF files are supported")
            data = f.file.read()
            if len(data) > settings.max_upload_mb * 1024 * 1024:
                raise HTTPException(413, f"{name}: larger than {settings.max_upload_mb} MB")
            if not data.startswith(b"%PDF"):
                raise HTTPException(400, f"{name}: not a valid PDF")

            doc_id = uuid.uuid4().hex[:12]
            path = settings.upload_dir / f"{doc_id}.pdf"
            path.write_bytes(data)
            t0 = time.perf_counter()
            try:
                pages, chunks = pdf_to_chunks(path, doc_id, name, settings.chunk_size, settings.chunk_overlap)
            except Exception as e:  # corrupt / encrypted PDF
                path.unlink(missing_ok=True)
                raise HTTPException(400, f"{name}: could not read PDF ({e})")
            if not chunks:
                path.unlink(missing_ok=True)
                raise HTTPException(
                    422, f"{name}: no text found. It may be a scanned PDF; run OCR on it first."
                )

            # Embed once, add the same vectors to every backend.
            vectors = c.embeddings.embed_documents([ch.page_content for ch in chunks])
            index_ms = {}
            for bname, idx in c.indexes.items():
                t1 = time.perf_counter()
                idx.add(chunks, vectors)
                index_ms[bname] = round((time.perf_counter() - t1) * 1000, 1)

            row = c.db.add_document(doc_id, name, len(pages), len(chunks))
            row.update(total_ms=round((time.perf_counter() - t0) * 1000, 1), index_ms=index_ms)
            log.info("indexed %s: %d pages, %d chunks, %s", name, len(pages), len(chunks), index_ms)
            results.append(row)
        return {"documents": results}

    @app.get("/api/documents")
    def list_documents():
        return {"documents": c.db.list_documents()}

    @app.get("/api/documents/{doc_id}/file")
    def get_pdf(doc_id: str):
        doc = c.db.get_document(doc_id)
        path = settings.upload_dir / f"{doc_id}.pdf"
        if not doc or not path.exists():
            raise HTTPException(404, "Document not found")
        return FileResponse(path, media_type="application/pdf", filename=doc["filename"],
                            content_disposition_type="inline")

    @app.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: str):
        if not c.db.get_document(doc_id):
            raise HTTPException(404, "Document not found")
        for idx in c.indexes.values():
            idx.delete_doc(doc_id)
        (settings.upload_dir / f"{doc_id}.pdf").unlink(missing_ok=True)
        c.db.delete_document(doc_id)
        return {"deleted": doc_id}

    # ----- chat -----
    @app.post("/api/sessions")
    def new_session():
        return c.db.create_session()

    @app.get("/api/sessions")
    def list_sessions():
        return {"sessions": c.db.list_sessions()}

    @app.get("/api/sessions/{session_id}/messages")
    def session_messages(session_id: str):
        if not c.db.get_session(session_id):
            raise HTTPException(404, "Session not found")
        return {"messages": c.db.get_messages(session_id)}

    @app.delete("/api/sessions/{session_id}")
    def delete_session(session_id: str):
        c.db.delete_session(session_id)
        return {"deleted": session_id}

    @app.post("/api/chat")
    def chat(req: ChatRequest):
        session = c.db.get_session(req.session_id) if req.session_id else None
        if session is None:
            session = c.db.create_session(req.question)
        elif session["title"] == "New chat":
            c.db.rename_session(session["id"], req.question)

        history = c.db.get_messages(session["id"], last_n=settings.history_messages)
        try:
            result = c.rag.answer(req.question, history, req.doc_ids, req.backend, req.top_k)
        except ValueError as e:
            raise HTTPException(400, str(e))
        c.db.add_message(session["id"], "user", req.question)
        c.db.add_message(session["id"], "assistant", result["answer"], result["sources"])
        result.pop("contexts")
        return {"session_id": session["id"], **result}

    @app.post("/api/search")
    def search(req: SearchRequest):
        """Retrieval only, no LLM. Handy for comparing Chroma vs FAISS in the UI."""
        try:
            hits, ms = c.rag.retrieve(req.query, req.top_k, req.doc_ids, req.backend)
        except ValueError as e:
            raise HTTPException(400, str(e))
        return {
            "backend": c.rag.index(req.backend).name,
            "retrieval_ms": round(ms, 2),
            "results": [
                {**d.metadata, "score": round(float(s), 4), "text": d.page_content} for d, s in hits
            ],
        }

    # ----- study tools -----
    @app.post("/api/quiz", response_model=Quiz)
    def quiz(req: StudyRequest):
        try:
            return make_quiz(c.rag, req.n, req.topic, req.doc_ids, req.backend)
        except LookupError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(502, f"Could not generate a valid quiz: {e}")

    @app.post("/api/flashcards", response_model=FlashcardDeck)
    def flashcards(req: StudyRequest):
        try:
            return make_flashcards(c.rag, req.n, req.topic, req.doc_ids, req.backend)
        except LookupError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(502, f"Could not generate valid flashcards: {e}")

    # ----- frontend -----
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
