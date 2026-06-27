"""Central application configuration.

All runtime settings are loaded from environment variables (see `.env.example`)
via pydantic-settings. Nothing in the codebase reads env vars directly — every
module imports the typed ``settings`` singleton from here. This makes the full
configuration surface discoverable and lets us swap providers (e.g. Qwen ↔ Jina)
by changing a single variable.
"""

from __future__ import annotations

from enum import Enum
from functools import lru_cache

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(str, Enum):
    LOCAL = "local"
    STAGING = "staging"
    PRODUCTION = "production"


class EmbeddingProvider(str, Enum):
    """Pluggable embedding backends.

    ``qwen`` is the default (HK-accessible via Alibaba DashScope); ``jina`` is
    the documented fallback. OpenAI is intentionally excluded because it is
    geo-restricted in Hong Kong — see ADR 0002.
    """

    QWEN = "qwen"
    JINA = "jina"


class Settings(BaseSettings):
    """Typed application settings.

    Secret values (API keys) are wrapped in :class:`SecretStr` so they are never
    accidentally logged in plaintext.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── App ──
    app_name: str = "rag-database"
    environment: Environment = Environment.LOCAL
    log_level: str = "INFO"

    # ── Postgres ──
    database_url: str = Field(
        default="postgresql+psycopg://rag:rag@localhost:5432/rag",
        description="SQLAlchemy URL for the metadata database.",
    )

    # ── Redis / Celery ──
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"

    # ── Chat LLM (OpenRouter — HK-accessible model gateway) ──
    openrouter_api_key: SecretStr = SecretStr("")
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_chat_model: str = "openai/gpt-4o-mini"

    # ── Embeddings ──
    embedding_provider: EmbeddingProvider = EmbeddingProvider.QWEN
    embedding_dimension: int = 1024
    embedding_batch_size: int = 64

    dashscope_api_key: SecretStr = SecretStr("")
    dashscope_base_url: str = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
    qwen_embedding_model: str = "text-embedding-v3"

    jina_api_key: SecretStr = SecretStr("")
    jina_embedding_model: str = "jina-embeddings-v3"
    jina_base_url: str = "https://api.jina.ai/v1"

    # ── Retrieval ──
    retrieval_top_k: int = 8
    rerank_top_n: int = 0  # 0 disables cross-encoder reranking

    # ── Chunking ──
    chunk_size: int = 512
    chunk_overlap: int = 64

    # ── Evaluation ──
    # Judge model MUST differ from the synthesis model (openai/gpt-4o-mini) to
    # avoid self-grading. Qwen is routed via OpenRouter and is HK-accessible.
    eval_judge_model: str = "qwen/qwen-2.5-72b-instruct"
    eval_golden_path: str = "data/eval/golden/golden.jsonl"
    eval_report_dir: str = "data/eval/reports"
    # Deterministic in-memory corpus + retriever for the CI recall gate (no DB,
    # no embedding keys). `make eval` defaults to this; `--live` hits pgvector.
    eval_fixture_corpus_path: str = "data/eval/golden/corpus.jsonl"
    # Recall gate: fail `scripts/run_eval.py` when recall@eval_recall_k over the
    # golden set drops below this threshold.
    eval_recall_k: int = 5
    eval_recall_threshold: float = 0.7

    # ── Rate limiting ──
    rate_limit_enabled: bool = False
    rate_limit_default: str = "100/minute"

    # ── Access control (local-dev stub) ──
    dev_user_id: str = "dev@local"
    dev_acl_tags: str = "all"

    @field_validator("dev_acl_tags")
    @classmethod
    def _split_acl_tags(cls, v: str) -> str:
        return ",".join(tag.strip() for tag in v.split(",") if tag.strip())

    def acl_tags_list(self) -> list[str]:
        """ACL tags for the *local dev* caller as a list."""
        return self.dev_acl_tags.split(",") if self.dev_acl_tags else []

    @property
    def is_local(self) -> bool:
        return self.environment == Environment.LOCAL


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings singleton. Import this, not ``Settings`` directly."""
    return Settings()


# Module-level singleton for convenient imports: ``from rag.config import settings``.
settings = get_settings()
