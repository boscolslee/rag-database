# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Common commands

```bash
make dev              # FastAPI + hot reload on :8000 (demo UI at /)
make check            # ruff format --check + ruff check + mypy src + pytest -m unit
make test             # pytest -m unit
make test ARGS="-k test_demo"  # run a single test filter
make test-integration # pytest -m integration (needs docker compose up -d)
make lint             # ruff check src tests
make format           # ruff format + ruff check --fix
make typecheck        # mypy src --strict
make eval             # golden-set eval, deterministic fixture retriever (no DB/keys)
make eval-live        # golden-set eval against real pgvector (needs DB + keys)
make eval-judge       # golden + LLM-as-judge (needs OPENROUTER_API_KEY, no DB)
make migrate-new m="describe change"  # autogenerate Alembic migration
make docker-up/-down  # Postgres (pgvector image) + Redis
```

**Windows:** Run under Git Bash (POSIX paths). If `make` isn't available, use the `.venv/Scripts/python -m …` equivalents. The Makefile's `mypy` only checks `src`, not `tests`.

## Architecture (big picture)

### Dependency Injection

FastAPI routes use `Depends()` for DB sessions and caller identity:

- `DBSession` → `get_async_session()` → SQLAlchemy `AsyncSession` (from `rag.deps`)
- `CurrentCaller` → `Caller(user_id, acl_tags)` — local dev stubs from `settings.dev_user_id`/`dev_acl_tags`. Production should derive from JWT/session.
- Do NOT use `Depends(get_settings)` — import the `settings` singleton from `rag.config` directly.

### Retrieval pipeline (`POST /query`)

```
hybrid_search(question, caller.acl_tags, top_k)
  → RRF fusion (dense HNSW vector search + BM25 tsvector)
  → optional cross-encoder rerank (rerank_top_n, disabled by default)
  → OpenRouter synthesize (if OPENROUTER_API_KEY set)
  → persist query record + retrieved JSONB
```

The ACL filter is a single SQL clause in `rag.retrieve.store.filters.acl_clause`:
```sql
acl_tags && ARRAY[caller_tags]  -- PostgreSQL array overlap
```
Not metadata post-filtering — it's enforced at the query level.

### Evaluation harness (non-obvious design)

The eval system has THREE operating modes, all sharing `rag.eval.runner.run_eval()`:

| Mode | Retriever | Needs DB? | Needs keys? |
|------|-----------|-----------|-------------|
| `golden` (CI gate) | `FixtureRetriever` | No | No |
| `live` | Real pgvector store | Yes | Embedding key |
| `judge` | `FixtureRetriever` + `LlmJudge` | No | OpenRouter key |

`FixtureRetriever` implements the same `Retriever` protocol as the real store but searches a deterministic in-memory corpus (`data/eval/golden/corpus.jsonl`). It reuses the real `_rrf` fusion logic so the ranking is representative. CI gate tests that `recall@5 ≥ 0.7` over 10 seeded golden-set queries.

### Embedding provider pattern

`rag.embed.base.Embedder` is an abstract protocol. Two implementations — `QwenEmbedder` (DashScope) and `JinaEmbedder` — share an OpenAI-compatible HTTP client. Provider is selected via `EMBEDDING_PROVIDER` env var, not hardcoded. Embedding dim is 1024 for both.

### Ingestion pipeline

```
POST /documents (multipart file) → 202 + job_id
  → Celery task: load → chunk (tiktoken, section-aware) → embed → upsert pgvector
  → poll GET /documents/{id}/status
```

The pipeline (`rag.ingest.pipeline`) owns its own DB session + job status transitions. Workers don't hold sessions across tasks.

### LLM access

All chat goes through OpenRouter (`/chat/completions`). Two distinct models:
- **Synthesis:** `openai/gpt-4o-mini` (cheap, fast)
- **Judge:** `qwen/qwen-2.5-72b-instruct` (different model — avoids self-grading)

The `rag.llm` module wraps httpx with tenacity retries. The judge scores on 3 axes: faithfulness, relevance, answer_relevance.

## Locked decisions (do NOT re-litigate)

1. **pgvector in Postgres** — not Pinecone, not Qdrant, not Chroma.
2. **No LangChain/LlamaIndex** in the critical path.
3. **Qwen3 embeddings (DashScope)** as default; Jina as fallback. OpenAI EXCLUDED (geo-restricted in HK).
4. **OpenRouter for LLM** — HK-accessible gateway, OpenAI-compatible API.
5. **ACL as SQL array overlap** — `acl_tags && caller_tags`, not metadata filters.
6. **Celery for async ingestion** — upload → 202 → worker → poll status.
7. **GitHub Flow + Conventional Commits** — `feat(scope):`, `fix(scope):`, etc. Branch → PR → squash-merge.
8. **Synthesis and judge MUST use different models** to prevent self-grading.

See `docs/adr/` for the formal records.

## Current phase (all on branch `feat/phase-0-foundation`)

| Phase | Status | Key deliverables |
|-------|--------|-----------------|
| 0 — Foundation | ✅ Done | pgvector schema, migrations, CI, health |
| 1 — Ingestion | ✅ Done | loaders, chunker, embedders, pgvector store, pipeline |
| 2 — Retrieval + Synthesis | ✅ Done | hybrid search, rerank, synthesize, POST/GET /query |
| 3 — Evaluation | ✅ Done | metrics, golden set, runner, judges, CI recall gate |
| 4 — Feedback loop | ⬜ Next | POST /feedback, GET /feedback/mine, nightly mining, /health/ready |
| 5 — Polish | ⬜ Future | rate limits, Dockerfile, tag v0.1.0 |

`main` branch is empty (zero commits). All work is on `feat/phase-0-foundation`.

## Non-obvious conventions

- **`settings` is a module-level singleton** (`lru_cache` on `get_settings()`). Import it: `from rag.config import settings`. Secret values use `SecretStr` — call `.get_secret_value()` to unwrap.
- **`rag.core.logging`** sets up structlog. Import `get_logger(__name__)` for a bound logger.
- **`rag.core.compat.ensure_compat_event_loop()`** is called at startup for Windows asyncio compatibility (Python 3.14).
- **Tests use `pytestmark = pytest.mark.unit`** (or `integration`/`e2e`/`eval`/`slow`). Markers are enforced via `--strict-markers`.
- **The `queries.retrieved` column is JSONB** — stores the full hit payload at query time for audit/debugging (migration 0002).
- **Alembic config** is at `src/rag/db/migrations/alembic.ini`. The Makefile passes `-c` to point alembic at it.
- **`.gitignore` was fixed** to allow `data/eval/golden/*.jsonl` (the seed data). Don't re-ignore that path.
- **Local Python is 3.14.2**, CI pins 3.11. mypy targets 3.12 (for numpy/pgvector stub compatibility).