import json

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.db import Database
from app.embeddings import get_embeddings
from app.ingest import pdf_to_chunks
from app.rag import RAGService
from app.study_tools import make_quiz
from app.vectorstores import build_index


def test_ingest_keeps_page_numbers(tmp_path, pdf_bytes):
    p = tmp_path / "n.pdf"
    p.write_bytes(pdf_bytes)
    pages, chunks = pdf_to_chunks(p, "abc", "notes.pdf", 200, 20)
    assert [pg.metadata["page"] for pg in pages] == [1, 2]  # blank page 3 skipped
    assert all(c.metadata["source"] == "notes.pdf" for c in chunks)
    assert len({c.metadata["chunk_id"] for c in chunks}) == len(chunks)


def test_both_stores_add_search_delete(tmp_path, pdf_bytes):
    p = tmp_path / "n.pdf"
    p.write_bytes(pdf_bytes)
    _, chunks = pdf_to_chunks(p, "abc", "notes.pdf", 200, 20)
    emb = get_embeddings("fake", "x")
    vecs = emb.embed_documents([c.page_content for c in chunks])
    for backend in ("chroma", "faiss"):
        idx = build_index(backend, emb, tmp_path / backend)
        idx.add(chunks, vecs)
        assert idx.count() == len(chunks)
        # Fake embeddings are deterministic: exact chunk text must come back first.
        top = idx.search(chunks[1].page_content, k=1)[0][0]
        assert top.metadata["page"] == chunks[1].metadata["page"]
        assert idx.search("anything", k=2, doc_ids=["other"]) == []
        assert len(idx.chunks_for_doc("abc", 10)) == len(chunks)
        idx.delete_doc("abc")
        assert idx.count() == 0


def test_faiss_persists(tmp_path, pdf_bytes):
    p = tmp_path / "n.pdf"
    p.write_bytes(pdf_bytes)
    _, chunks = pdf_to_chunks(p, "abc", "notes.pdf", 200, 20)
    emb = get_embeddings("fake", "x")
    build_index("faiss", emb, tmp_path).add(chunks, emb.embed_documents([c.page_content for c in chunks]))
    assert build_index("faiss", emb, tmp_path).count() == len(chunks)


def test_db_history(tmp_path):
    db = Database(tmp_path / "t.db")
    s = db.create_session("hi")
    for i in range(5):
        db.add_message(s["id"], "user", f"q{i}")
    assert [m["content"] for m in db.get_messages(s["id"], last_n=2)] == ["q3", "q4"]
    db.delete_session(s["id"])
    assert db.get_messages(s["id"]) == []


def test_api_upload_chat_followup(client, pdf_bytes):
    r = client.post("/api/documents", files=[("files", ("notes.pdf", pdf_bytes, "application/pdf"))])
    assert r.status_code == 200, r.text
    doc = r.json()["documents"][0]
    assert doc["pages"] == 2 and set(doc["index_ms"]) == {"chroma", "faiss"}

    r1 = client.post("/api/chat", json={"question": "What are the genetic operators?"}).json()
    assert "p. 2" in r1["answer"] and r1["sources"]
    sid = r1["session_id"]

    # Follow-up: question gets rewritten using history from SQLite.
    r2 = client.post("/api/chat", json={"question": "What are they used for?", "session_id": sid,
                                        "backend": "faiss"}).json()
    assert r2["standalone_question"] == "What are the genetic operators used for?"
    assert r2["backend"] == "faiss"
    msgs = client.get(f"/api/sessions/{sid}/messages").json()["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]

    s = client.post("/api/search", json={"query": "fuzzy set", "backend": "chroma"}).json()
    assert s["results"]

    assert client.delete(f"/api/documents/{doc['id']}").status_code == 200
    assert client.get("/api/documents").json()["documents"] == []


def test_upload_rejects_non_pdf(client):
    r = client.post("/api/documents", files=[("files", ("x.pdf", b"hello", "application/pdf"))])
    assert r.status_code == 400


def test_quiz_json_fallback(tmp_path, pdf_bytes):
    """FakeListChatModel has no native structured output, so this exercises the
    raw-JSON fallback path and the Pydantic validation."""
    p = tmp_path / "n.pdf"
    p.write_bytes(pdf_bytes)
    _, chunks = pdf_to_chunks(p, "abc", "notes.pdf", 200, 20)
    emb = get_embeddings("fake", "x")
    idx = build_index("faiss", emb, tmp_path)
    idx.add(chunks, emb.embed_documents([c.page_content for c in chunks]))
    quiz_json = json.dumps({"title": "GA quiz", "questions": [{
        "question": "Which is NOT a GA operator?", "options": ["Selection", "Crossover", "Mutation", "Backprop"],
        "answer_index": 3, "explanation": "Backprop is for neural nets.", "source": "notes.pdf", "page": 2}]})
    rag = RAGService({"faiss": idx}, lambda: FakeListChatModel(responses=[f"Here you go:\n{quiz_json}"]), "faiss")
    quiz = make_quiz(rag, n=1, topic="genetic operators")
    assert quiz.questions[0].answer_index == 3
