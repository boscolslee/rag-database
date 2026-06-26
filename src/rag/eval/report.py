"""Eval report generation — render results as Markdown + JSON.

The Markdown report is committed to the repo on each eval run so metric trends
are visible in the Git history (recruiter-friendly!). JSON is for tooling.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from rag.config import settings
from rag.core.logging import get_logger
from rag.eval.runner import EvalResult

log = get_logger("rag.eval.report")


def write_report(result: EvalResult, out_dir: str | Path | None = None) -> Path:
    """Write JSON + Markdown reports; return the Markdown path.

    TODO(phase-eval):
        1. Timestamp the output dir.
        2. JSON: full EvalResult.
        3. Markdown: a table of metrics + per-item breakdown (judge mode).
        4. Echo a summary line for CI logs.
    """
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = Path(out_dir or settings.eval_report_dir) / f"eval-{result.mode}-{ts}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps({"mode": result.mode}, indent=2))
    log.info("report.written", path=str(out))
    raise NotImplementedError("Phase 3: render full markdown + json report")


__all__ = ["write_report"]
