# ─── Production-Grade RAG System ───
# Multi-stage build targeting Python 3.11 (CI parity).
#
# Build:   docker build -t rag-database:0.1.0 .
# Run API: docker run -p 8000:8000 --env-file .env rag-database:0.1.0
# Worker:  docker run --env-file .env rag-database:0.1.0 celery -A rag.workers.celery_app worker -l info
# Beat:    docker run --env-file .env rag-database:0.1.0 celery -A rag.workers.celery_app beat -l info

# ─── Build stage ──────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

# Install system deps needed to build psycopg binary.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libpq-dev \
 && rm -rf /var/lib/apt/lists/*

# Copy just the package manifest first (layer caching).
COPY pyproject.toml ./
COPY src/ ./src/
COPY scripts/ ./scripts/

# Install the package + all runtime deps into the builder venv.
RUN pip install --no-cache-dir .

# ─── Runtime stage ─────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

WORKDIR /app

# Only runtime libs needed (libpq for psycopg).
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
 && rm -rf /var/lib/apt/lists/*

# Copy installed packages and entry-point scripts from builder.
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application code and seed data (eval CI gate).
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY data/eval/golden/ ./data/eval/golden/

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

EXPOSE 8000

# Default: API server. Override for worker / beat.
CMD ["uvicorn", "rag.main:app", "--host", "0.0.0.0", "--port", "8000"]
