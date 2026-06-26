"""Celery application instance.

Importing this module initializes the Celery app and registers all tasks via
``shared_task`` imports. Run with::

    celery -A rag.workers.celery_app worker --loglevel=info
"""

from __future__ import annotations

from celery import Celery

from rag.config import settings
from rag.core.compat import ensure_compat_event_loop

# psycopg async needs the SelectorEventLoop on Windows; set it before any
# task runs (tasks call asyncio.run over the async DB engine).
ensure_compat_event_loop()

app = Celery(
    "rag",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["rag.ingest.tasks", "rag.feedback.tasks"],
)

app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,  # fair scheduling for long ingestion jobs
    task_time_limit=60 * 30,  # 30 min hard limit per task
    task_soft_time_limit=60 * 25,  # 25 min soft limit → clean retry
)

# Beat schedule: nightly feedback-mining job (Phase 4).
app.conf.beat_schedule = {
    "mine-feedback-nightly": {
        "task": "rag.feedback.mine_candidates",
        "schedule": 60 * 60 * 24,  # daily
    },
}
