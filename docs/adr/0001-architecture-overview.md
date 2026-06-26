# ADR 0001 — Architecture overview

- **Status:** Accepted
- **Date:** 2026-06-26

## Context

We are building an enterprise knowledge base RAG system (HR policies, internal
docs, runbooks) for employees. The system must be auditable, enforce row-level
access control, and improve over time via automated evaluation and a user
feedback loop. The previous assistant produced a detailed design but no
implementation.

## Decision

A **FastAPI** service backed by **PostgreSQL 16 + pgvector**, with **async
Celery** for ingestion and a **modular, stub-first** layout under `src/rag/`.
No LangChain/LlamaIndex orchestration on the critical path — retrieval and
synthesis are explicit function calls we control and test directly.

The layers are: `api` → `core` (config/security/logging) + `db` (models,
session, migrations); `ingest` (loaders/chunker/embedders/pipeline/tasks);
`retrieve` (pgvector store, ACL filters, reranker); `llm` (OpenRouter);
`eval`; `feedback`.

## Consequences

- Clear seams between layers make each one unit-testable in isolation.
- pgvector keeps vectors and metadata in one transactional store — see
  [ADR 0003](0003-pgvector-over-pinecone.md).
- OpenRouter + Qwen/Jina keep all external calls HK-accessible — see
  [ADR 0002](0002-llm-and-embeddings.md).
