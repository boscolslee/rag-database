# ADR 0003 — pgvector over Pinecone

- **Status:** Accepted
- **Date:** 2026-06-26
- **Supersedes:** the scaffold's Pinecone-hybrid design (not previously
  recorded as an ADR — the scaffold referenced Pinecone in `retrieve/store.py`
  and `retrieve/filters.py`).

## Context

The scaffold stored vectors in Pinecone with metadata-filter access control,
keeping document text in Postgres. That splits the data across two systems,
forces access control into a Pinecone filter DSL, and complicates hybrid
(dense + BM25) retrieval and transactional deletes.

## Decision

Use **pgvector inside the same Postgres** that holds metadata:

- `chunks.embedding` is a `Vector(dim)` column with an **HNSW** index
  (`vector_cosine_ops`) for approximate nearest-neighbour on the dense leg.
- `chunks.tsv` is a **generated, persisted `tsvector`** (`to_tsvector('english', text)`)
  with a **GIN** index for BM25 ranking on the sparse leg.
- Hybrid search fuses both legs in a single SQL statement (reciprocal rank
  fusion), scoped by an **ACL array overlap**: `Document.acl_tags && caller_tags`.
- Deletes are transactional cascades (`ON DELETE CASCADE`) — no second store to
  keep in sync.

The `pgvector/pgvector:pg16` Docker image provides the extension out of the box.

## Consequences

- One store, one transaction, one access-control mechanism (plain SQL).
- Slightly more Postgres load and operational responsibility (index tuning,
  HNSW build cost) — acceptable at enterprise-knowledge-base scale.
- ACL filtering is now a SQL fragment built in
  [`rag.retrieve.filters`](../../src/rag/retrieve/filters.py) rather than a
  Pinecone metadata filter dict.
