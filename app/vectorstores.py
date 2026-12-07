"""Two interchangeable vector stores behind one small interface.

Chunks are embedded once and the same vectors go into every backend, so a
speed/accuracy comparison between ChromaDB and FAISS is fair.
"""
from __future__ import annotations

import shutil
import threading
from abc import ABC, abstractmethod
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

Hit = tuple[Document, float]


class VectorIndex(ABC):
    name: str

    @abstractmethod
    def add(self, chunks: list[Document], vectors: list[list[float]]) -> None: ...

    @abstractmethod
    def search(self, query: str, k: int, doc_ids: list[str] | None = None) -> list[Hit]: ...

    @abstractmethod
    def delete_doc(self, doc_id: str) -> None: ...

    @abstractmethod
    def count(self) -> int: ...

    @abstractmethod
    def chunks_for_doc(self, doc_id: str, limit: int) -> list[Document]: ...


class ChromaIndex(VectorIndex):
    name = "chroma"

    def __init__(self, embeddings: Embeddings, persist_dir: Path, collection: str = "studyrag"):
        from langchain_chroma import Chroma

        persist_dir.mkdir(parents=True, exist_ok=True)
        self.store = Chroma(
            collection_name=collection,
            embedding_function=embeddings,
            persist_directory=str(persist_dir),
            collection_metadata={"hnsw:space": "cosine"},
        )
        self._col = self.store._collection  # raw chromadb collection

    def add(self, chunks, vectors):
        if not chunks:
            return
        self._col.upsert(
            ids=[c.metadata["chunk_id"] for c in chunks],
            embeddings=vectors,
            documents=[c.page_content for c in chunks],
            metadatas=[c.metadata for c in chunks],
        )

    def search(self, query, k, doc_ids=None):
        where = None
        if doc_ids:
            where = {"doc_id": doc_ids[0]} if len(doc_ids) == 1 else {"doc_id": {"$in": doc_ids}}
        return self.store.similarity_search_with_relevance_scores(query, k=k, filter=where)

    def delete_doc(self, doc_id):
        self._col.delete(where={"doc_id": doc_id})

    def count(self):
        return self._col.count()

    def chunks_for_doc(self, doc_id, limit):
        res = self._col.get(where={"doc_id": doc_id}, limit=limit, include=["documents", "metadatas"])
        return [Document(page_content=t, metadata=m) for t, m in zip(res["documents"], res["metadatas"])]


class FaissIndex(VectorIndex):
    name = "faiss"

    def __init__(self, embeddings: Embeddings, persist_dir: Path):
        from langchain_community.vectorstores import FAISS

        self._FAISS = FAISS
        self.embeddings = embeddings
        self.persist_dir = persist_dir
        self._lock = threading.Lock()
        self.store = None
        if (persist_dir / "index.faiss").exists():
            # We wrote this file ourselves, so loading the pickle is safe.
            self.store = FAISS.load_local(
                str(persist_dir), embeddings, allow_dangerous_deserialization=True
            )

    def _save(self):
        if self.store is None or self.store.index.ntotal == 0:
            shutil.rmtree(self.persist_dir, ignore_errors=True)
            self.store = None
            return
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.store.save_local(str(self.persist_dir))

    def add(self, chunks, vectors):
        if not chunks:
            return
        pairs = list(zip([c.page_content for c in chunks], vectors))
        metas = [c.metadata for c in chunks]
        ids = [c.metadata["chunk_id"] for c in chunks]
        with self._lock:
            if self.store is None:
                self.store = self._FAISS.from_embeddings(pairs, self.embeddings, metadatas=metas, ids=ids)
            else:
                self.store.add_embeddings(pairs, metadatas=metas, ids=ids)
            self._save()

    def search(self, query, k, doc_ids=None):
        if self.store is None:
            return []
        kwargs = {}
        if doc_ids:
            wanted = set(doc_ids)
            kwargs = {"filter": lambda md: md.get("doc_id") in wanted, "fetch_k": max(50, k * 10)}
        hits = self.store.similarity_search_with_score(query, k=k, **kwargs)
        # IndexFlatL2 returns squared L2 distance. For normalized vectors,
        # d^2 = 2 - 2*cos, so cos = 1 - d^2/2: the same scale Chroma reports.
        return [(doc, 1.0 - float(d) / 2.0) for doc, d in hits]

    def delete_doc(self, doc_id):
        with self._lock:
            if self.store is None:
                return
            ids = [i for i, d in self.store.docstore._dict.items() if d.metadata.get("doc_id") == doc_id]
            if ids:
                self.store.delete(ids)
                self._save()

    def count(self):
        return 0 if self.store is None else self.store.index.ntotal

    def chunks_for_doc(self, doc_id, limit):
        if self.store is None:
            return []
        docs = [d for d in self.store.docstore._dict.values() if d.metadata.get("doc_id") == doc_id]
        return docs[:limit]


def build_index(backend: str, embeddings: Embeddings, base_dir: Path) -> VectorIndex:
    if backend == "chroma":
        return ChromaIndex(embeddings, base_dir / "chroma")
    if backend == "faiss":
        return FaissIndex(embeddings, base_dir / "faiss")
    raise ValueError(f"Unknown vector backend: {backend}")
