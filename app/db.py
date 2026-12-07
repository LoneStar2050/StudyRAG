"""SQLite storage for documents, chat sessions and messages."""
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    pages INTEGER NOT NULL,
    chunks INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    sources TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # documents
    def add_document(self, doc_id: str, filename: str, pages: int, chunks: int) -> dict:
        row = {"id": doc_id, "filename": filename, "pages": pages, "chunks": chunks, "created_at": _now()}
        with self._conn() as c:
            c.execute(
                "INSERT INTO documents VALUES (:id, :filename, :pages, :chunks, :created_at)", row
            )
        return row

    def list_documents(self) -> list[dict]:
        with self._conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM documents ORDER BY created_at DESC")]

    def get_document(self, doc_id: str) -> dict | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
            return dict(r) if r else None

    def delete_document(self, doc_id: str) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

    # sessions and messages
    def create_session(self, title: str = "New chat") -> dict:
        row = {"id": uuid.uuid4().hex, "title": title[:80], "created_at": _now()}
        with self._conn() as c:
            c.execute("INSERT INTO sessions VALUES (:id, :title, :created_at)", row)
        return row

    def get_session(self, session_id: str) -> dict | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            return dict(r) if r else None

    def list_sessions(self) -> list[dict]:
        with self._conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM sessions ORDER BY created_at DESC")]

    def rename_session(self, session_id: str, title: str) -> None:
        with self._conn() as c:
            c.execute("UPDATE sessions SET title = ? WHERE id = ?", (title[:80], session_id))

    def delete_session(self, session_id: str) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

    def add_message(self, session_id: str, role: str, content: str, sources: list | None = None) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT INTO messages (session_id, role, content, sources, created_at) VALUES (?, ?, ?, ?, ?)",
                (session_id, role, content, json.dumps(sources) if sources else None, _now()),
            )

    def get_messages(self, session_id: str, last_n: int | None = None) -> list[dict]:
        with self._conn() as c:
            if last_n:
                rows = c.execute(
                    "SELECT * FROM (SELECT * FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?) ORDER BY id",
                    (session_id, last_n),
                )
            else:
                rows = c.execute("SELECT * FROM messages WHERE session_id = ? ORDER BY id", (session_id,))
            out = []
            for r in rows:
                d = dict(r)
                d["sources"] = json.loads(d["sources"]) if d["sources"] else []
                out.append(d)
            return out
