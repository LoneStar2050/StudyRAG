"""Helpers shared by the evaluation scripts. Every run builds its own temporary
index, so experiments never touch the app's real data/ folder."""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from app.config import Settings
from app.embeddings import get_embeddings
from app.ingest import pdf_to_chunks
from app.vectorstores import VectorIndex, build_index


def load_eval_set(path: Path) -> list[dict]:
    """Format: [{"question", "ground_truth", "source": "file.pdf", "pages": [3, 4]}, ...]"""
    items = json.loads(Path(path).read_text())
    for it in items:
        assert it.get("question") and it.get("ground_truth"), f"bad eval item: {it}"
        it.setdefault("pages", [])
    return items


def build_indexes(pdf_dir: Path, settings: Settings, backends: list[str],
                  chunk_size: int, chunk_overlap: int) -> tuple[dict[str, VectorIndex], dict]:
    emb = get_embeddings(settings.embedding_provider, settings.embedding_model)
    tmp = Path(tempfile.mkdtemp(prefix="studyrag-eval-"))
    pdfs = sorted(Path(pdf_dir).glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {pdf_dir}")

    all_chunks = []
    for i, p in enumerate(pdfs):
        _, chunks = pdf_to_chunks(p, f"d{i}", p.name, chunk_size, chunk_overlap)
        all_chunks.extend(chunks)

    t0 = time.perf_counter()
    vectors = emb.embed_documents([c.page_content for c in all_chunks])
    stats = {"chunks": len(all_chunks), "embed_s": round(time.perf_counter() - t0, 2), "build_ms": {}}

    indexes = {}
    for b in backends:
        idx = build_index(b, emb, tmp / b)
        t1 = time.perf_counter()
        idx.add(all_chunks, vectors)
        stats["build_ms"][b] = round((time.perf_counter() - t1) * 1000, 1)
        indexes[b] = idx
    stats["chunks_list"] = all_chunks
    stats["vectors"] = vectors
    return indexes, stats


def page_hit(item: dict, docs) -> tuple[bool, float]:
    """Retrieval accuracy without an LLM: did a top-k chunk come from a page
    the answer is on? Returns (hit, reciprocal rank)."""
    gold = {(item.get("source"), p) for p in item["pages"]}
    if not gold:
        return False, 0.0
    for rank, d in enumerate(docs, 1):
        key = (d.metadata.get("source"), d.metadata.get("page"))
        if key in gold or (item.get("source") is None and key[1] in item["pages"]):
            return True, 1.0 / rank
    return False, 0.0
