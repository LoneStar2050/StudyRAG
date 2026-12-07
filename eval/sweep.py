"""Grid search over chunk size, top-k and prompt variant.

Cheap first pass (retrieval only, no API cost):
    python -m eval.sweep --pdf-dir notes/ --eval-set eval/eval_set.json --no-ragas
Full pass with RAGAS on a smaller grid:
    python -m eval.sweep --pdf-dir notes/ --eval-set eval/eval_set.json \
        --chunk-sizes 500 800 --top-ks 3 4 --prompts strict concise --delay 4

Writes a CSV you can paste into the README.
"""
from __future__ import annotations

import argparse
import csv
import itertools
from pathlib import Path

from eval.run_ragas import run_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", type=Path, required=True)
    ap.add_argument("--eval-set", type=Path, required=True)
    ap.add_argument("--backend", default="chroma")
    ap.add_argument("--chunk-sizes", type=int, nargs="+", default=[400, 800, 1200])
    ap.add_argument("--top-ks", type=int, nargs="+", default=[2, 4, 6])
    ap.add_argument("--prompts", nargs="+", default=["strict"])
    ap.add_argument("--overlap-ratio", type=float, default=0.15)
    ap.add_argument("--no-ragas", action="store_true")
    ap.add_argument("--delay", type=float, default=0.0)
    ap.add_argument("--out", type=Path, default=Path("eval/results/sweep.csv"))
    a = ap.parse_args()

    rows = []
    for cs, k, p in itertools.product(a.chunk_sizes, a.top_ks, a.prompts):
        print(f"\n=== chunk_size={cs} top_k={k} prompt={p} ===")
        r = run_config(a.pdf_dir, a.eval_set, a.backend, cs, int(cs * a.overlap_ratio), k, p,
                       not a.no_ragas, delay_s=a.delay)
        r = {key: v for key, v in r.items() if not key.startswith("_")}
        print(r)
        rows.append(r)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r}, key=lambda f: list(rows[0]).index(f) if f in rows[0] else 99)
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)

    key = "faithfulness" if not a.no_ragas else "mrr"
    best = max(rows, key=lambda r: (r.get(key, 0), r.get("hit@k", 0)))
    print(f"\nBest by {key}: {best}\nSaved to {a.out}")


if __name__ == "__main__":
    main()
