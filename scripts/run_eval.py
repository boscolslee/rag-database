#!/usr/bin/env python
"""Golden-set evaluation entrypoint.

Run::

    make eval          # retrieval + answer metrics over the golden set
    make eval-judge    # ...plus LLM-as-judge axes

This is a thin shim over :mod:`rag.eval.runner`. In Phase 0 the golden set
(``data/eval/golden/golden.jsonl``) does not exist yet, so this script exits
with a notice and status 0 — it is wired into CI but does not gate until the
seed set lands in Phase 3.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rag.config import settings


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the golden-set evaluation.")
    parser.add_argument(
        "--mode",
        choices=["golden", "judge"],
        default="golden",
        help="golden = retrieval+answer metrics; judge = also run LLM-as-judge.",
    )
    parser.add_argument("ARGS", nargs=argparse.REMAINDER)  # forwarded to pytest-style args
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    golden_path = Path(settings.eval_golden_path)

    if not golden_path.exists() or not golden_path.is_file():
        # Phase 0: no golden set seeded yet. Exit cleanly so CI stays green;
        # the recall threshold gate is enforced from Phase 3 onward.
        print(
            f"[eval] no golden set at {golden_path} — skipping (Phase 3 will seed "
            "data/eval/golden/golden.jsonl and enable the recall gate)."
        )
        return 0

    print(f"[eval] mode={args.mode} golden={golden_path}")
    print("[eval] runner not yet implemented (Phase 3).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
