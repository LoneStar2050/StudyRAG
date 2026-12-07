"""Compare ChromaDB and FAISS on speed and retrieval accuracy.

Both stores get the same chunks and the same vectors. Measured:
  - build time, query latency (mean / p95)
  - hit@k and MRR against the page labels in the eval set
  - recall@k against exact brute-force cosine search (Chroma uses an approximate
    HNSW graph, FAISS IndexFlat is exact, so this shows what HNSW costs in accuracy)

Usage:
    python -m eval.benchmark_stores --pdf-dir notes/ --eval-set eval/eval_set.json --k 4
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

from app.config import Settings
from app.embeddings import get_embeddings
from eval.common import build_indexes, load_eval_set, page_hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", type=Path, required=True)
    ap.add_argument("--eval-set", type=Path, required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--chunk-size", type=int, default=800)
    ap.add_argument("--overlap", type=int, default=120)
    ap.add_argument("--repeats", type=int, default=5, help="repeat queries for stable latency numbers")
    ap.add_argument("--out", type=Path, default=Path("eval/results/benchmark.json"))
    args = ap.parse_args()

    settings = Settings()
    items = load_eval_set(args.eval_set)
    indexes, stats = build_indexes(args.pdf_dir, settings, ["chroma", "faiss"], args.chunk_size, args.overlap)
    chunks, matrix = stats.pop("chunks_list"), np.array(stats.pop("vectors"))
    emb = get_embeddings(settings.embedding_provider, settings.embedding_model)

    # Exact top-k by brute force: the "true" nearest neighbours.
    qvecs = np.array(emb.embed_documents([it["question"] for it in items]))
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(qvecs, axis=1)[:, None]
    exact = np.argsort(-(qvecs @ matrix.T) / norms, axis=1)[:, : args.k]
    exact_ids = [{chunks[j].metadata["chunk_id"] for j in row} for row in exact]

    report = {"config": vars(args) | {"pdf_dir": str(args.pdf_dir), "eval_set": str(args.eval_set),
                                      "out": str(args.out)},
              "chunks": stats["chunks"], "embed_s": stats["embed_s"], "stores": {}}
    for name, idx in indexes.items():
        idx.search(items[0]["question"], args.k)  # warm-up
        lat, hits, rr, recall = [], [], [], []
        for qi, it in enumerate(items):
            for _ in range(args.repeats):
                t0 = time.perf_counter()
                res = idx.search(it["question"], args.k)
                lat.append((time.perf_counter() - t0) * 1000)
            docs = [d for d, _ in res]
            h, r = page_hit(it, docs)
            hits.append(h); rr.append(r)
            got = {d.metadata["chunk_id"] for d in docs}
            recall.append(len(got & exact_ids[qi]) / args.k)
        lat.sort()
        report["stores"][name] = {
            "build_ms": stats["build_ms"][name],
            "query_ms_mean": round(statistics.mean(lat), 2),
            "query_ms_p95": round(lat[int(0.95 * (len(lat) - 1))], 2),
            f"hit@{args.k}": round(sum(hits) / len(hits), 3),
            "mrr": round(sum(rr) / len(rr), 3),
            f"recall@{args.k}_vs_exact": round(sum(recall) / len(recall), 3),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"\n{stats['chunks']} chunks, {len(items)} questions, k={args.k}\n")
    cols = list(next(iter(report["stores"].values())).keys())
    print(f"{'store':<8}" + "".join(f"{c:>20}" for c in cols))
    for name, r in report["stores"].items():
        print(f"{name:<8}" + "".join(f"{r[c]:>20}" for c in cols))
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
