# Production-Grade RAG System

Retrieval-Augmented Generation over mixed enterprise data (HR policies, internal
docs, runbooks) with hybrid retrieval, automated evaluation, and a user
feedback loop.

> **Status:** Phases 0–3 complete (foundation, ingestion, retrieval+synthesis,
> evaluation). The eval harness is live with a CI recall gate over a seeded
> golden set; the feedback loop (Phase 4) and polish (Phase 5) remain. Run
> `make eval` for a 2-minute, zero-setup demo (no DB or API keys required).

## Highlights

- **FastAPI** backend — no LangChain/LlamaIndex orchestration on the critical path.
- **pgvector in Postgres** for hybrid retrieval: a dense `Vector` column (HNSW
  index) plus a generated `tsvector` (GIN-indexed BM25). No external vector DB.
- **OpenRouter** for LLM synthesis (`openai/gpt-4o-mini`) and a *different*
  judge model to avoid self-grading — see [ADR 0002](docs/adr/0002-llm-and-embeddings.md).
- **Qwen3 (DashScope) embeddings** with Jina fallback; OpenAI excluded
  (geo-restricted in Hong Kong) — see [ADR 0002](docs/adr/0002-llm-and-embeddings.md).
- **Async Celery** ingestion: upload → `202 + job_id` → worker → poll status.
- **ACL tags** enforced as a SQL array overlap (`acl_tags && caller_tags`) —
  see [ADR 0003](docs/adr/0003-pgvector-over-pinecone.md).
- **Automated evaluation** (recall@k / MRR / NDCG / token-F1 + LLM-as-judge)
  with committed trend reports, and a **feedback loop** that mines downvoted
  answers into golden-set candidates.

## Tech stack

| Layer        | Choice                                                       |
| ------------ | ------------------------------------------------------------ |
| Web          | FastAPI, Pydantic v2, Uvicorn                                |
| DB           | PostgreSQL 16 (pgvector image), SQLAlchemy 2 (async)         |
| Vector store | pgvector — `Vector` (HNSW) + `tsvector` (BM25)               |
| Queue        | Celery + Redis                                               |
| LLM          | OpenRouter (HK-accessible gateway)                           |
| Embeddings    | Qwen3 via DashScope (default), Jina (fallback)               |
| Loader       | unstructured (PDF/DOCX/MD/HTML) → see `rag.ingest.loaders`   |
| Eval         | `rag.eval` (pure-fn metrics + OpenRouter judge)              |
| Quality      | Ruff, mypy (strict), pre-commit, Conventional Commits        |

## Quick start

```bash
# 1. Install (creates .venv, installs dev deps, wires pre-commit)
make install
cp .env.example .env   # then fill in OPENROUTER_API_KEY, DASHSCOPE_API_KEY, ...

# 2. Start dependencies (Postgres w/ pgvector + Redis)
make docker-up

# 3. Apply migrations
make migrate

# 4. Run the API (hot reload) and the ingestion worker
make dev      # FastAPI on :8000, docs at /docs
make worker   # Celery worker
```

## Common commands

```bash
make check        # lint + typecheck + unit tests  (CI parity)
make test         # unit tests only
make test-integration   # needs `make docker-up`
make eval        # golden-set eval + recall gate (deterministic, no DB/keys)
make eval-live   # ...against real pgvector (needs DB + embedding key)
make eval-judge  # ...plus LLM-as-judge axes (needs OpenRouter key)
make migrate-new m="describe change"   # autogenerate a migration
make docker-up / docker-down
make clean
```

> Windows: run commands under Git Bash or WSL (the Makefile uses POSIX paths).

## Project layout

```
src/rag/
  api/        FastAPI routes + request/response schemas
  core/       cross-cutting: config, logging, security (ACL), exceptions
  db/         SQLAlchemy models, async session, Alembic migrations
  embed/      embedding providers (qwen, jina) + base
  ingest/     loaders, chunker, pipeline, celery tasks
  llm/        OpenRouter client + prompts
  retrieve/   pgvector store, ACL SQL filters, reranker
  eval/       metrics, golden-set loader, runner, judges, report
  feedback/   feedback store + nightly mining task
  workers/    Celery app + config
scripts/run_eval.py        eval entrypoint (CI calls `make eval`)
docs/adr/                  architecture decision records
tests/{unit,integration,e2e,eval}/
```

## Configuration

All settings come from environment variables (`.env`), loaded via
pydantic-settings and surfaced through the typed `settings` singleton in
[`src/rag/config.py`](src/rag/config.py). See [`.env.example`](.env.example)
for every knob.

## Architecture decisions

- [ADR 0001 — Architecture overview](docs/adr/0001-architecture-overview.md)
- [ADR 0002 — LLM (OpenRouter) & embeddings (Qwen/Jina, OpenAI excluded)](docs/adr/0002-llm-and-embeddings.md)
- [ADR 0003 — pgvector over Pinecone](docs/adr/0003-pgvector-over-pinecone.md)

## Roadmap

- **Phase 0 — Foundation** ✅ README, deps, compose, migrations, CI, health.
- **Phase 1 — Ingestion** ✅ loaders, chunker, embedders, pgvector store, document routes.
- **Phase 2 — Retrieval & synthesis** ✅ ACL SQL, `POST /query`, citations, `GET /query/{id}`.
- **Phase 3 — Evaluation** ✅ metrics, golden set, runner, judges, CI recall gate.
- **Phase 4 — Feedback loop** store, `POST /feedback`, nightly mining.
- **Phase 5 — Polish** hardening, Dockerfile, `v0.1.0`.

## License

MIT — see [LICENSE](LICENSE).
