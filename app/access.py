"""Central document authorization and query scoping for all backend workflows."""
from fastapi import HTTPException
from sqlalchemy import select, or_

from app.config import settings
from app.database.models import AuditEvent, Document, DocumentPermission, DocumentOwnership
from app.observability import get_request_id


async def accessible_document_ids(db, user_id: int | None, role: str | None) -> list[int]:
    """Return IDs visible to this identity; unowned legacy records are admin-only."""
    if not settings.AUTH_ENABLED:
        return [int(item) for item in (await db.scalars(select(Document.id))).all()]
    if not user_id:
        return []
    if role == "admin":
        return [int(item) for item in (await db.scalars(select(Document.id))).all()]
    grants = select(DocumentPermission.document_id).where(DocumentPermission.user_id == user_id)
    family_grants = select(Document.logical_document_id).join(
        DocumentPermission, DocumentPermission.document_id == Document.id
    ).where(DocumentPermission.user_id == user_id, Document.logical_document_id.is_not(None))
    owned = select(DocumentOwnership.document_id).where(DocumentOwnership.owner_id == user_id)
    result = await db.scalars(select(Document.id).where(
        or_(Document.owner_id == user_id, Document.id.in_(owned), Document.id.in_(grants),
            Document.logical_document_id.in_(family_grants))
    ))
    return [int(item) for item in result.all()]


async def _permission(db, document: Document, user_id: int | None, role: str | None) -> str | None:
    if not settings.AUTH_ENABLED:
        return "owner"
    if not user_id:
        return None
    if role == "admin":
        return "admin"
    owner_id = await _canonical_owner_id(db, document)
    if owner_id == user_id:
        return "owner"
    # NULL owner means a legacy record that has not been explicitly assigned.
    # Fail closed for ordinary accounts; administrators can adopt/reassign it.
    if document.owner_id is None:
        return None
    family_ids = select(Document.id).where(Document.id == document.id)
    if document.logical_document_id:
        family_ids = select(Document.id).where(Document.logical_document_id == document.logical_document_id)
    permissions = (await db.scalars(select(DocumentPermission.permission).where(
        DocumentPermission.document_id.in_(family_ids), DocumentPermission.user_id == user_id,
    ))).all()
    return "editor" if "editor" in permissions else ("viewer" if "viewer" in permissions else None)


async def _canonical_owner_id(db, document: Document) -> int | None:
    owner_id = await db.scalar(select(DocumentOwnership.owner_id).where(DocumentOwnership.document_id == document.id))
    return owner_id if owner_id is not None else document.owner_id


async def can_access_document(db, document: Document, user_id: int | None, role: str | None) -> bool:
    return await _permission(db, document, user_id, role) in {"owner", "admin", "viewer", "editor"}


async def can_edit_document(db, document: Document, user_id: int | None, role: str | None) -> bool:
    if not settings.AUTH_ENABLED:
        return True
    if role == "admin":
        return True
    if role != "editor":
        return False
    permission = await _permission(db, document, user_id, role)
    return permission in {"owner", "editor"}


async def _deny(db, request, document_id: int, action: str) -> None:
    user_id = getattr(request.state, "user_id", None)
    db.add(AuditEvent(
        user_id=user_id, action="authorization_denied", resource_type="document",
        resource_id=str(document_id), outcome="denied", request_id=get_request_id(),
        metadata_json={"operation": action},
    ))
    # The request dependency rolls back on HTTPException, so persist this event first.
    await db.commit()
    raise HTTPException(status_code=404, detail="Resource not found.")


async def require_document_access(db, document: Document | None, request, *, action: str = "read") -> Document:
    """Authorize a document read and return the object, hiding unauthorized IDs."""
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    if not await can_access_document(
        db, document, getattr(request.state, "user_id", None),
        getattr(request.state, "user_role", None),
    ):
        await _deny(db, request, document.id, action)
    return document


async def require_document_edit(db, document: Document | None, request, *, action: str = "edit") -> Document:
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    if not await can_edit_document(
        db, document, getattr(request.state, "user_id", None),
        getattr(request.state, "user_role", None),
    ):
        await _deny(db, request, document.id, action)
    return document


async def require_document_owner(db, document: Document | None, request, *, action: str = "manage_sharing") -> Document:
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    role = getattr(request.state, "user_role", None)
    if role == "admin":
        return document
    if not settings.AUTH_ENABLED:
        return document
    if role != "editor" or getattr(request.state, "user_id", None) != await _canonical_owner_id(db, document):
        await _deny(db, request, document.id, action)
    return document


async def require_document_scope(db, requested_ids: set[int] | list[int], allowed_ids: set[int] | list[int], request, *, action: str) -> None:
    requested = set(requested_ids)
    if requested.issubset(set(allowed_ids)):
        return
    user_id = getattr(request.state, "user_id", None)
    db.add(AuditEvent(
        user_id=user_id, action="authorization_denied", resource_type="document_set",
        resource_id=",".join(map(str, sorted(requested - set(allowed_ids)))),
        outcome="denied", request_id=get_request_id(), metadata_json={"operation": action},
    ))
    await db.commit()
    raise HTTPException(status_code=404, detail="One or more documents were not found.")


async def require_role(db, request, minimum_role: str, *, action: str) -> None:
    if not settings.AUTH_ENABLED:
        return
    rank = {"viewer": 0, "editor": 1, "admin": 2}
    role = getattr(request.state, "user_role", None)
    if rank.get(role, -1) >= rank[minimum_role]:
        return
    db.add(AuditEvent(
        user_id=getattr(request.state, "user_id", None), action="authorization_denied",
        resource_type="operation", resource_id=action, outcome="denied",
        request_id=get_request_id(), metadata_json={"required_role": minimum_role},
    ))
    await db.commit()
    raise HTTPException(status_code=403, detail=f"{minimum_role.title()} role required.")
