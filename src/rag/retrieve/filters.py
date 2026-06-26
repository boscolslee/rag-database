"""Access-control helpers for SQL retrieval queries.

Because retrieval runs entirely in Postgres (no external vector DB), access
control is a plain SQL array overlap rather than a metadata filter. The rule is:

    caller may see a chunk iff
        "all" in caller.acl_tags                       (admin bypass)
        OR Document.acl_tags && caller.acl_tags ≠ ∅     (tag overlap)

:func:`acl_clause` returns the SQLAlchemy expression injected into each leg of
the hybrid-search query (see :mod:`rag.retrieve.store`).
"""

from __future__ import annotations

from typing import cast

from sqlalchemy import false, true
from sqlalchemy.sql.elements import ColumnElement

from rag.core.security import Caller
from rag.db.models import Document


def caller_acl_tags(caller: Caller) -> list[str]:
    """Return the caller's ACL tags as a list (empty when no tags are granted)."""
    return list(caller.acl_tags)


def is_admin(caller: Caller) -> bool:
    """True when the caller has the ``all`` bypass tag (no filtering applied)."""
    return "all" in caller.acl_tags


def acl_clause(caller: Caller) -> ColumnElement[bool]:
    """Build the row-level access-control expression on ``Document.acl_tags``.

    admin → ``TRUE`` (no restriction); no tags → ``FALSE`` (deny all); otherwise
    the array overlap ``Document.acl_tags && caller_tags``.
    """
    if is_admin(caller):
        return true()
    tags = caller_acl_tags(caller)
    if not tags:
        return false()
    return cast(ColumnElement[bool], Document.acl_tags.overlap(tags))
