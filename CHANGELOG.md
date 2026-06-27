# Changelog

All notable changes to the Production-Grade RAG System.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] — 2026-06-27

### Added

- **Phase 0 — Foundation:** Postgres+pgvector schema, Alembic migrations, CI pipeline, health endpoints (`/health`, `/health/ready`).
- **Phase 1 — Ingestion:** Multi-format document loaders (PDF, DOCX, HTML, Markdown), tiktoken chunker, Qwen/Jina embedders, pgvector upsert, async Celery pipeline with job status polling.
- **Phase 2 — Retrieval + Synthesis:** Hybrid search (dense HNSW vector + BM25 tsvector) with RRF fusion, optional cross-encoder rerank, OpenRouter LLM synthesis with citations, `/query` endpoints.
- **Phase 3 — Evaluation:** Golden-set eval harness, three modes (fixture/live/judge), `FixtureRetriever` for CI recall gate, `LlmJudge` with 3-axis scoring, `recall@5 ≥ 0.7` threshold.
- **Phase 4 — Feedback loop:** `POST /feedback` with up/down rating + comment, `GET /feedback/mine`, nightly Celery Beat mining of downvoted queries into eval candidate pool.
- **Phase 5 — Polish:** Rate limiting via `slowapi` (disabled by default), multi-stage Dockerfile, production docker-compose stack, `importlib.metadata` version single-source.

### Architectural Decisions (ADRs)

- pgvector inside Postgres (not Pinecone, Qdrant, or Chroma).
- No LangChain/LlamaIndex in the critical path.
- Qwen3 embeddings via DashScope as default; Jina as fallback. OpenAI excluded (geo-restricted in HK).
- OpenRouter for LLM access — synthesis model `openai/gpt-4o-mini`, judge model `qwen/qwen-2.5-72b-instruct` (different models to prevent self-grading).
- ACL as SQL array overlap (`acl_tags && caller_tags`), not metadata post-filtering.
- Celery for async ingestion (upload → 202 → worker → poll status).
- GitHub Flow + Conventional Commits.
