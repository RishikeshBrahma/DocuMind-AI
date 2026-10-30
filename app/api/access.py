"""Shared per-request tenant-access helpers for the AI routers.

Identity is the verified Supabase user id (``CurrentUser.id`` / JWT ``sub``). A
caller may reach a document when they **own** it or when it lives in a **workspace
they belong to**. Membership is resolved authoritatively from Supabase Postgres
(``workspace_members``) now that the backend connects directly to it, so a client
header is never trusted for authorization.

A document that exists but is not in the caller's scope resolves as ``404`` rather
than ``403`` so the existence of other tenants' resources is never leaked.
"""
from dataclasses import dataclass

from fastapi import Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import CurrentUser, get_current_user
from app.database.repositories import DocumentRepository, WorkspaceRepository
from app.dependencies import get_db


@dataclass(frozen=True)
class AccessScope:
    """The set of records a caller may access: their own, plus their workspaces."""

    owner_id: str
    workspace_ids: frozenset[str] = frozenset()

    @property
    def is_shared(self) -> bool:
        return bool(self.workspace_ids)


async def resolve_scope(db: AsyncSession, user: CurrentUser) -> AccessScope:
    """Resolve the caller's workspace memberships from Postgres (fail closed)."""
    workspace_ids = await WorkspaceRepository(db).get_user_workspace_ids(user.id)
    return AccessScope(owner_id=user.id, workspace_ids=frozenset(workspace_ids))


async def require_accessible_document(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Load a document only when the caller's (DB-resolved) scope includes it."""
    scope = await resolve_scope(db, user)
    document = await DocumentRepository(db).get_document(
        document_id, owner_id=scope.owner_id, workspace_ids=scope.workspace_ids
    )
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )
    return document


async def require_owned_document(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Strict owner-only access, used for destructive actions. Raises ``404``."""
    document = await DocumentRepository(db).get_document(document_id, owner_id=user.id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )
    return document
