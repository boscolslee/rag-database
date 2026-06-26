"""queries: store full retrieved payload as JSONB

Revision ID: 0002
Revises: 0001
Create Date: 2026-06-26

Replaces ``queries.retrieved_chunk_ids`` (a bare id list) with
``queries.retrieved`` — a JSONB array of the full hit objects
(chunk_id, document_id, text, score, source_uri, ordinal). This lets
``GET /query/{id}`` replay exactly what was shown (including scores) and gives
the feedback loop the context it needs to mine downvoted answers. There is no
existing query data to migrate on a fresh dev DB.
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

# revision identifiers, used by Alembic.
revision: str = "0002"
down_revision: Union[str, None] = "0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "queries",
        sa.Column(
            "retrieved",
            JSONB,
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
    )
    op.drop_column("queries", "retrieved_chunk_ids")


def downgrade() -> None:
    from sqlalchemy.dialects.postgresql import ARRAY as PG_ARRAY

    op.add_column(
        "queries",
        sa.Column(
            "retrieved_chunk_ids",
            PG_ARRAY(sa.String),
            server_default="{}",
            nullable=False,
        ),
    )
    op.drop_column("queries", "retrieved")
