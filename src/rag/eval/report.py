"""Eval report generation — render results as Markdown + JSON.

The Markdown report is committed to the repo on each eval run so metric trends
are visible in the Git history (recruiter-friendly!). JSON is for tooling.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from rag.config import settings
from rag.core.logging import get_logger
from rag.eval.runner import EvalResult

log = get_logger("rag.eval.report")


def write_report(result: EvalResult, out_dir: str | Path | None = None) -> Path:
    """Write JSON + Markdown reports; return the Markdown path.

    Also echoes a one-line CI summary to stdout so the recall gate is visible in
    CI logs without opening the report.
    """
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = Path(out_dir or settings.eval_report_dir) / f"eval-{result.mode}-{ts}"
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "result.json"
    json_path.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")

    md_path = out / "report.md"
    md_path.write_text(_render_markdown(result), encoding="utf-8")

    summary = _summary_line(result)
    print(summary)
    log.info("report.written", path=str(md_path), json=str(json_path))
    return md_path


def _summary_line(result: EvalResult) -> str:
    """One-line CI summary: mode + headline metrics."""
    if result.retrieval is None:
        return f"[eval] mode={result.mode} n_items=0 (no golden set) -> SKIP"
    r = result.retrieval
    ans = f" ans_f1={result.answer_exactness:.3f}" if result.answer_exactness is not None else ""
    return (
        f"[eval] mode={result.mode} n_items={result.n_items} "
        f"recall@k={r.recall_at_k:.3f} mrr={r.mrr:.3f} ndcg={r.ndcg:.3f}{ans}"
    )


def _render_markdown(result: EvalResult) -> str:
    """Aggregate metrics table + per-item breakdown."""
    lines: list[str] = [
        f"# Eval report — `{result.mode}` mode",
        "",
        f"- items: {result.n_items}",
    ]
    if result.retrieval is not None:
        r = result.retrieval
        lines += [
            f"- recall@k: {r.recall_at_k:.3f}",
            f"- MRR: {r.mrr:.3f}",
            f"- NDCG: {r.ndcg:.3f}",
        ]
    if result.answer_exactness is not None:
        lines.append(f"- answer F1: {result.answer_exactness:.3f}")
    lines.append("")

    if not result.items:
        lines.append("_(no items — golden set empty)_")
        return "\n".join(lines) + "\n"

    is_judge = result.mode == "judge"
    header = (
        "| id | recall | mrr | ndcg | ans-f1"
        + (" | faith | relev | ans-rel" if is_judge else "")
        + " |"
    )
    sep = "|---|---|---|---|---|" + ("---|---|---|" if is_judge else "")
    lines += [header, sep]
    for it in result.items:
        ans = f"{it.answer_exactness:.3f}" if it.answer_exactness is not None else "—"
        row = (
            f"| {it.id} | {it.recall_at_k:.3f} | {it.reciprocal_rank:.3f} "
            f"| {it.ndcg:.3f} | {ans}"
        )
        if is_judge:
            j = it.judge
            f_ = f"{j.faithfulness.score:.2f}" if j else "—"
            r_ = f"{j.relevance.score:.2f}" if j else "—"
            a_ = f"{j.answer_relevance.score:.2f}" if j else "—"
            row += f" | {f_} | {r_} | {a_}"
        row += " |"
        lines.append(row)
    return "\n".join(lines) + "\n"


__all__ = ["write_report"]
