# ADR 0002 — LLM (OpenRouter) & embeddings (Qwen/Jina, OpenAI excluded)

- **Status:** Accepted
- **Date:** 2026-06-26

## Context

The system is operated from Hong Kong. Direct OpenAI API access is
geo-restricted there, so we cannot rely on `api.openai.com` for the synthesis
LLM or for embeddings.

## Decision

- **Synthesis LLM:** [OpenRouter](https://openrouter.ai/) — an OpenAI-compatible
  `/chat/completions` gateway reachable from HK. Default model
  `openai/gpt-4o-mini`.
- **Eval judge:** a **different model** (`qwen/qwen-2.5-72b-instruct`, also via
  OpenRouter) so evaluation never self-grades the synthesis model.
- **Embeddings:** Qwen3 via Alibaba **DashScope** (default, HK-accessible),
  with **Jina** as a documented fallback. OpenAI embeddings are excluded.

## Consequences

- All model traffic flows through HK-reachable gateways; no OpenAI dependency.
- The judge being a distinct provider/family strengthens eval integrity.
- Swapping providers is a settings change (`EMBEDDING_PROVIDER`,
  `OPENROUTER_CHAT_MODEL`, `EVAL_JUDGE_MODEL`) — no code edits.
