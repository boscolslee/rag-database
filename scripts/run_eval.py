#!/usr/bin/env python
"""Golden-set evaluation entrypoint.

Run::

    make eval          # fixture retriever (no DB/keys) — CI recall gate
    make eval-live     # real pgvector + embedder (needs DB + embedding key)
    make eval-judge    # fixture retriever + LLM-as-judge (needs OpenRouter key)

A thin shim over :mod:`rag.eval.runner`. Builds the chosen retriever/answerer,
runs the eval, writes a Markdown+JSON report, and enforces the recall gate:
exits non-zero when recall@EVAL_RECALL_K drops below EVAL_RECALL_THRESHOLD.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from rag.config import settings
from rag.eval.backends import FixtureRetriever, LlmAnswerer, NoneAnswerer, PgRetriever
from rag.eval.metrics import aggregate_retrieval
from rag.eval.report import write_report
from rag.eval.runner import run_eval


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the golden-set evaluation.")
    parser.add_argument(
        "--mode",
        choices=["golden", "judge"],
        default="golden",
        help="golden = retrieval+answer metrics; judge = also run LLM-as-judge.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use the real pgvector retriever (needs Postgres + embedding key). "
        "Default: deterministic in-memory fixture retriever (no infra).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=settings.retrieval_top_k,
        help="Retrieval depth (default: settings.retrieval_top_k).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=settings.eval_recall_threshold,
        help="recall@k threshold below which the gate fails.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    golden_path = Path(settings.eval_golden_path)

    if not golden_path.exists() or not golden_path.is_file():
        print(
            f"[eval] no golden set at {golden_path} — skipping (seed "
            "data/eval/golden/golden.jsonl to enable the recall gate)."
        )
        return 0

    retriever = PgRetriever() if args.live else FixtureRetriever()
    answerer = LlmAnswerer() if args.mode == "judge" else NoneAnswerer()
    print(f"[eval] mode={args.mode} golden={golden_path} live={args.live} top_k={args.top_k}")

    result = asyncio.run(
        run_eval(mode=args.mode, top_k=args.top_k, retriever=retriever, answerer=answerer)
    )
    md_path = write_report(result)
    print(f"[eval] report: {md_path}")

    if result.retrieval is None:
        print("[eval] no items evaluated -> SKIP gate")
        return 0

    # Recall gate: recompute at EVAL_RECALL_K from per-item (retrieved, expected).
    pairs = [(it.retrieved_ids, it.expected_chunk_ids) for it in result.items]
    gate_recall = aggregate_retrieval(pairs, settings.eval_recall_k).recall_at_k
    verdict = "PASS" if gate_recall >= args.threshold else "FAIL"
    print(
        f"[eval] recall@{settings.eval_recall_k}={gate_recall:.3f} "
        f"threshold={args.threshold:.2f} -> {verdict}"
    )
    return 0 if gate_recall >= args.threshold else 1


if __name__ == "__main__":
    sys.exit(main())
