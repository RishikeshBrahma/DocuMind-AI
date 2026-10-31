"""Persistent conversations, messages, citations, and explicit answer feedback."""
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import select, or_
from sqlalchemy.orm import selectinload
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import AnswerFeedback, AuditEvent, Conversation, Message, MessageSource, User
from app.dependencies import get_db
from app.security import get_current_user
from app.access import accessible_document_ids, require_document_scope
from app.observability import get_request_id

router = APIRouter()


class ConversationCreate(BaseModel):
    title: str = Field(default="New conversation", min_length=1, max_length=200)
    document_ids: list[int] = Field(default_factory=list)


class ConversationUpdate(BaseModel):
    title: str = Field(min_length=1, max_length=200)


class FeedbackCreate(BaseModel):
    rating: str
    category: str | None = None
    comment: str | None = Field(default=None, max_length=2000)


def _serialize(conversation: Conversation, visible_documents: set[int]) -> dict:
    return {
        "id": conversation.id, "title": conversation.title,
        "document_ids": [item for item in (conversation.document_ids or []) if item in visible_documents],
        "created_at": conversation.created_at.isoformat(),
        "updated_at": conversation.updated_at.isoformat(),
        "messages": [{
            "id": message.id, "role": message.role,
            "content": (
                "This answer is hidden because access to one or more cited documents has changed."
                if any(source.document_id is None or source.document_id not in visible_documents for source in message.sources)
                else message.content
            ),
            "trace_id": message.trace_id, "created_at": message.created_at.isoformat(),
            "citations": [{
                "document_id": source.document_id, "document_name": source.document_name,
                "page_number": source.page_number, "chunk_id": source.chunk_id,
                "source_type": source.source_type, "text_snippet": source.text_snippet,
                "version_number": (source.metadata_json or {}).get("version_number"),
            } for source in message.sources if source.document_id is not None and source.document_id in visible_documents],
        } for message in sorted(conversation.messages, key=lambda item: item.id)],
    }


async def _owned(conversation_id: int, owner_id: int, db: AsyncSession) -> Conversation:
    result = await db.execute(select(Conversation).options(
        selectinload(Conversation.messages).selectinload(Message.sources)
    ).where(Conversation.id == conversation_id))
    item = result.scalar_one_or_none()
    if item is None or item.owner_id != owner_id:
        if item is not None:
            db.add(AuditEvent(user_id=owner_id, action="authorization_denied", resource_type="conversation", resource_id=str(conversation_id), outcome="denied", request_id=get_request_id(), metadata_json={"operation": "conversation_access"}))
            await db.commit()
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return item


@router.post("")
async def create_conversation(
    body: ConversationCreate, request: Request, db: AsyncSession = Depends(get_db),
    user: User = Depends(get_current_user),
):
    visible = set(await accessible_document_ids(db, user.id, user.role))
    await require_document_scope(db, body.document_ids, visible, request, action="create_conversation")
    item = Conversation(owner_id=user.id, title=body.title.strip(), document_ids=body.document_ids)
    db.add(item)
    await db.flush()
    db.add(AuditEvent(user_id=user.id, action="conversation_created", resource_type="conversation", resource_id=str(item.id), request_id=get_request_id(), metadata_json={"document_ids": body.document_ids}))
    await db.flush()
    return {"id": item.id, "title": item.title, "document_ids": body.document_ids, "messages": []}


@router.get("")
async def list_conversations(
    q: str | None = None, db: AsyncSession = Depends(get_db),
    user: User = Depends(get_current_user),
):
    visible = set(await accessible_document_ids(db, user.id, user.role))
    statement = select(Conversation).where(Conversation.owner_id == user.id)
    if q:
        statement = statement.where(or_(Conversation.title.ilike(f"%{q}%"), Conversation.id.in_(
            select(Message.conversation_id).where(Message.content.ilike(f"%{q}%"))
        )))
    result = await db.execute(statement.options(
        selectinload(Conversation.messages).selectinload(Message.sources)
    ).order_by(Conversation.updated_at.desc()))
    items = result.scalars().unique().all()
    db.add(AuditEvent(user_id=user.id, action="conversations_listed", resource_type="conversation", outcome="success", request_id=get_request_id(), metadata_json={"count": len(items)}))
    return {"conversations": [_serialize(item, visible) for item in items]}


@router.get("/{conversation_id}")
async def get_conversation(
    conversation_id: int, db: AsyncSession = Depends(get_db),
    user: User = Depends(get_current_user),
):
    item = await _owned(conversation_id, user.id, db)
    visible = set(await accessible_document_ids(db, user.id, user.role))
    db.add(AuditEvent(user_id=user.id, action="conversation_read", resource_type="conversation", resource_id=str(item.id), request_id=get_request_id()))
    return _serialize(item, visible)


@router.patch("/{conversation_id}")
async def rename_conversation(
    conversation_id: int, body: ConversationUpdate, db: AsyncSession = Depends(get_db),
    user: User = Depends(get_current_user),
):
    item = await _owned(conversation_id, user.id, db)
    item.title = body.title.strip()
    item.updated_at = datetime.utcnow()
    db.add(AuditEvent(user_id=user.id, action="conversation_renamed", resource_type="conversation", resource_id=str(item.id), request_id=get_request_id()))
    return {"id": item.id, "title": item.title}


@router.delete("/{conversation_id}")
async def delete_conversation(
    conversation_id: int, db: AsyncSession = Depends(get_db),
    user: User = Depends(get_current_user),
):
    item = await _owned(conversation_id, user.id, db)
    db.add(AuditEvent(user_id=user.id, action="conversation_deleted", resource_type="conversation", resource_id=str(item.id)))
    await db.delete(item)
    return {"deleted": True}


@router.post("/{conversation_id}/messages/{message_id}/feedback")
async def submit_feedback(
    conversation_id: int, message_id: int, body: FeedbackCreate,
    db: AsyncSession = Depends(get_db), user: User = Depends(get_current_user),
):
    conversation = await _owned(conversation_id, user.id, db)
    message = next((item for item in conversation.messages if item.id == message_id), None)
    if message is None or message.conversation_id != conversation.id or message.role != "assistant":
        raise HTTPException(status_code=404, detail="Assistant answer not found.")
    visible = set(await accessible_document_ids(db, user.id, user.role))
    if any(source.document_id is not None and source.document_id not in visible for source in message.sources):
        raise HTTPException(status_code=404, detail="Assistant answer not found.")
    rating = body.rating.casefold()
    categories = {"incorrect_answer", "missing_information", "irrelevant_sources", "incorrect_citation", "outdated_information", "poor_explanation"}
    if rating not in {"up", "down"}:
        raise HTTPException(status_code=422, detail="rating must be up or down.")
    if body.category and body.category not in categories:
        raise HTTPException(status_code=422, detail="Unsupported feedback category.")
    existing = await db.scalar(select(AnswerFeedback).where(
        AnswerFeedback.message_id == message_id, AnswerFeedback.user_id == user.id
    ))
    if existing:
        raise HTTPException(status_code=409, detail="Feedback was already submitted for this answer.")
    db.add(AnswerFeedback(
        message_id=message.id, conversation_id=conversation.id, user_id=user.id,
        rating=rating, category=body.category, comment=body.comment, trace_id=message.trace_id,
    ))
    db.add(AuditEvent(user_id=user.id, action="feedback_submitted", resource_type="message", resource_id=str(message.id), request_id=get_request_id(), metadata_json={"rating": rating, "category": body.category}))
    return {"submitted": True}
