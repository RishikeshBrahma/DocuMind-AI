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
from uuid import UUID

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


def _require_uuid(document_id: str) -> None:
    """Malformed ids can never match a row; answer 404 instead of a driver error."""
    try:
        UUID(str(document_id))
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        ) from None


async def require_accessible_document(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Load a document only when the caller's (DB-resolved) scope includes it."""
    _require_uuid(document_id)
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
    _require_uuid(document_id)
    document = await DocumentRepository(db).get_document(document_id, owner_id=user.id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )
    return document


# ---------------------------------------------------------------------------
# Multi-document scoping and edit rights for the research/extraction routers.
# ---------------------------------------------------------------------------

_EDIT_ROLES = ("owner", "admin", "editor")


async def accessible_document_ids(db: AsyncSession, user: CurrentUser | str) -> list[str]:
    """IDs of every document the caller owns or can reach through a workspace.

    Accepts a verified ``CurrentUser`` or, for background jobs that re-check scope
    after the request has ended, the stored Supabase user id.
    """
    user_id = user if isinstance(user, str) else user.id
    workspace_ids = await WorkspaceRepository(db).get_user_workspace_ids(user_id)
    scope = AccessScope(owner_id=user_id, workspace_ids=frozenset(workspace_ids))
    documents = await DocumentRepository(db).list_documents(
        owner_id=scope.owner_id, workspace_ids=scope.workspace_ids
    )
    return [str(document.id) for document in documents]


async def _audit_denial(db: AsyncSession, user: CurrentUser, resource_type: str,
                        resource_id: str, action: str) -> None:
    from app.database.models import AuditEvent
    from app.observability import get_request_id

    db.add(AuditEvent(
        user_id=user.id, action="authorization_denied", resource_type=resource_type,
        resource_id=resource_id[:128], outcome="denied", request_id=get_request_id(),
        metadata_json={"operation": action},
    ))
    # The request dependency rolls back on HTTPException, so persist this event first.
    await db.commit()


async def require_document_scope(
    db: AsyncSession, requested_ids, user: CurrentUser, *, action: str,
) -> list[str]:
    """Fail closed (``404``) unless every requested document is in the caller's scope."""
    requested = {str(value) for value in requested_ids}
    for value in requested:
        _require_uuid(value)
    allowed = set(await accessible_document_ids(db, user))
    if requested.issubset(allowed):
        return sorted(requested)
    await _audit_denial(db, user, "document_set", ",".join(sorted(requested - allowed)), action)
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                        detail="One or more documents were not found.")


async def can_edit_document(db: AsyncSession, document, user: CurrentUser) -> bool:
    """Owners may edit; otherwise the caller needs an editor+ role in its workspace."""
    if document.owner_id and str(document.owner_id) == str(user.id):
        return True
    from sqlalchemy import text

    result = await db.execute(
        text("select role::text from public.workspace_members "
             "where user_id = :uid and workspace_id = :wid limit 1"),
        {"uid": user.id, "wid": str(document.workspace_id)},
    )
    row = result.first()
    return bool(row and row[0] in _EDIT_ROLES)


async def require_editable_document(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Load a visible document the caller may also modify (``404`` / ``403``)."""
    document = await require_accessible_document(document_id, db, user)
    if not await can_edit_document(db, document, user):
        await _audit_denial(db, user, "document", str(document.id), "edit")
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN,
                            detail="Editor access to this document is required.")
    return document
