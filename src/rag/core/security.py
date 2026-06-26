"""Access-control primitives.

Because we use Pinecone (no DB-level row security), every retrieval query must
carry a metadata filter derived from the caller's identity. This module defines
the identity model and the filter-builder used by :mod:`rag.retrieve.filters`.

In production, ``Caller`` is populated from an authenticated session/JWT (e.g.
via an OAuth/OIDC middleware). In local dev it is stubbed from env vars.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from rag.config import settings


@dataclass(frozen=True)
class Caller:
    """The authenticated user making a request.

    ``acl_tags`` is the set of access-control tags that identity is allowed to
    see (e.g. department names, ``"all"`` for a superuser). The special tag
    ``"all"`` bypasses filtering. Empty tags → no documents are returned.
    """

    user_id: str
    acl_tags: tuple[str, ...] = field(default=())

    @property
    def is_admin(self) -> bool:
        return "all" in self.acl_tags


def dev_caller() -> Caller:
    """Build the local-dev caller from env vars (see ADR on access control)."""
    return Caller(user_id=settings.dev_user_id, acl_tags=tuple(settings.acl_tags_list()))


def get_caller() -> Caller:
    """Resolve the current caller.

    TODO(phase-security): replace this stub with real IdP integration (e.g. a
    FastAPI dependency that decodes a JWT and maps claims → acl_tags).
    """
    return dev_caller()
