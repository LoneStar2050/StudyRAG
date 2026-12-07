"""Score the full RAG pipeline with RAGAS on a hand-written question set.

Metrics (Gemini is the judge model):
  faithfulness        - is the answer supported by the retrieved chunks? (no hallucination)
  answer_relevancy    - does the answer address the question?
  context_precision   - are the relevant chunks ranked near the top?
  context_recall      - do the retrieved chunks contain what the reference answer needs?
Plus hit@k / MRR from page labels (no LLM needed).

Usage:
    pip install -r requirements-eval.txt
    python -m eval.run_ragas --pdf-dir notes/ --eval-set eval/eval_set.json \
        --chunk-size 800 --overlap 120 --top-k 4 --prompt strict
    python -m eval.run_ragas ... --no-ragas      # retrieval metrics only, free
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from app.config import Settings
from app.embeddings import get_embeddings
from app.rag import RAGService
from eval.common import build_indexes, load_eval_set, page_hit


def make_llm(settings: Settings):
    from app.llm import make_chat_model

    try:
        return make_chat_model(settings, temperature=0)
    except RuntimeError as e:
        raise SystemExit(str(e))


def ragas_scores(rows: list[dict], settings: Settings) -> dict:
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy

    dataset = EvaluationDataset.from_list(
        [{"user_input": r["question"], "response": r["answer"],
          "retrieved_contexts": r["contexts"], "reference": r["ground_truth"]} for r in rows]
    )
    result = evaluate(
        dataset=dataset,
        metrics=[Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference(), LLMContextRecall()],
        llm=LangchainLLMWrapper(make_llm(settings)),
        embeddings=LangchainEmbeddingsWrapper(get_embeddings(settings.embedding_provider, settings.embedding_model)),
        show_progress=True,
    )
    df = result.to_pandas()
    metric_cols = [c for c in df.columns if df[c].dtype.kind == "f"]
    return {c: round(float(df[c].mean()), 3) for c in metric_cols}, df


def run_config(pdf_dir: Path, eval_set: Path, backend: str, chunk_size: int, overlap: int,
               top_k: int, prompt: str, use_ragas: bool = True, settings: Settings | None = None,
               delay_s: float = 0.0) -> dict:
    settings = settings or Settings()
    items = load_eval_set(eval_set)
    indexes, stats = build_indexes(pdf_dir, settings, [backend], chunk_size, overlap)
    llm = make_llm(settings) if use_ragas else None
    rag = RAGService(indexes, lambda: llm, backend, top_k, prompt)

    rows, hits, rrs = [], [], []
    for it in items:
        hits_k, _ = rag.retrieve(it["question"], top_k)
        h, rr = page_hit(it, [d for d, _ in hits_k])
        hits.append(h); rrs.append(rr)
        if use_ragas:
            out = rag.answer(it["question"], k=top_k)
            rows.append({**it, "answer": out["answer"], "contexts": out["contexts"]})
            time.sleep(delay_s)  # stay under free-tier rate limits

    summary = {
        "backend": backend, "chunk_size": chunk_size, "overlap": overlap, "top_k": top_k,
        "prompt": prompt, "chunks": stats["chunks"],
        f"hit@k": round(sum(hits) / len(hits), 3), "mrr": round(sum(rrs) / len(rrs), 3),
    }
    if use_ragas:
        scores, df = ragas_scores(rows, settings)
        summary.update(scores)
        summary["_per_question"] = df.to_dict(orient="records")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", type=Path, required=True)
    ap.add_argument("--eval-set", type=Path, required=True)
    ap.add_argument("--backend", default="chroma", choices=["chroma", "faiss"])
    ap.add_argument("--chunk-size", type=int, default=800)
    ap.add_argument("--overlap", type=int, default=120)
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--prompt", default="strict", choices=["strict", "concise"])
    ap.add_argument("--no-ragas", action="store_true", help="only retrieval metrics, no LLM calls")
    ap.add_argument("--delay", type=float, default=0.0, help="seconds between Gemini calls")
    ap.add_argument("--out", type=Path, default=Path("eval/results/ragas.json"))
    a = ap.parse_args()

    s = run_config(a.pdf_dir, a.eval_set, a.backend, a.chunk_size, a.overlap, a.top_k, a.prompt,
                   not a.no_ragas, delay_s=a.delay)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(s, indent=2, default=str))
    print(json.dumps({k: v for k, v in s.items() if not k.startswith("_")}, indent=2))
    print(f"Saved to {a.out}")


if __name__ == "__main__":
    main()
