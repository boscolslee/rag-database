"""Celery workers: app instance, task discovery, beat schedule."""

from rag.workers.celery_app import app

__all__ = ["app"]
