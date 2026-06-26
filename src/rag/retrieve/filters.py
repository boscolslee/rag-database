"""Access-control helpers for SQL retrieval queries.

Because retrieval runs entirely in Postgres (no external vector DB), access
control is a plain SQL array overlap rather than a metadata filter. The rule is:

    caller may see a chunk iff
        "all" in caller.acl_tags                       (admin bypass)
        OR Document.acl_tags && caller.acl_tags ≠ ∅     (tag overlap)

``acl_overlap_sql`` returns the SQL fragment + bind params used inside the
retrieval query's WHERE clause (see :mod:`rag.retrieve.store`).
"""

from __future__ import annotations

from typing import Any

from rag.core.security import Caller


def caller_acl_tags(caller: Caller) -> list[str]:
    """Return the caller's ACL tags as a list (empty when no tags are granted)."""
    return list(caller.acl_tags)


def is_admin(caller: Caller) -> bool:
    """True when the caller has the ``all`` bypass tag (no filtering applied)."""
    return "all" in caller.acl_tags


def acl_overlap_sql(caller: Caller, document_column: str = "acl_tags") -> tuple[str, list[Any]]:
    """Build the SQL fragment enforcing row-level access control.

    Returns ``(fragment, params)`` where ``fragment`` is intended for a query's
    WHERE clause (referencing the document's ACL array column) and ``params``
    are the bound values in order.

    * admin → ``TRUE`` (no restriction)
    * no tags → ``FALSE`` (deny all)
    * otherwise → ``document_column && :caller_tags`` (array overlap)

    TODO(phase-retrieval): the store injects this into the hybrid-search query.
    """
    if is_admin(caller):
        return "TRUE", []
    tags = caller_acl_tags(caller)
    if not tags:
        return "FALSE", []
    return f"{document_column} && :caller_tags", [tags]
