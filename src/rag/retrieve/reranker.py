"""Optional cross-encoder reranker.

Disabled by default (``RERANK_TOP_N=0``). When enabled, the top-k hybrid
results are passed through a cross-encoder (e.g. Cohere Rerank or a local
bge-reranker) to produce a higher-quality top-N ordering. This is a clear
quality knob — toggling it is a great A/B test to showcase in the README.
"""

from __future__ import annotations

from rag.config import settings
from rag.retrieve.store import SearchHit


class Reranker:
    """Cross-encoder reranker stub."""

    def __init__(self) -> None:
        self._top_n = settings.rerank_top_n

    @property
    def enabled(self) -> bool:
        return self._top_n > 0

    async def rerank(
        self, query: str, hits: list[SearchHit], top_n: int | None = None
    ) -> list[SearchHit]:
        """Rerank ``hits`` against ``query``, returning the top-N.

        TODO(phase-retrieval): call the chosen rerank API, re-sort by relevance
        score, slice to top_n. When disabled, return hits unchanged.
        """
        if not self.enabled:
            return hits
        n = top_n or self._top_n
        # Placeholder: keep original order, slice to n.
        return hits[:n]
