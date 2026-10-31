"""SQLAlchemy database models."""
from datetime import datetime

from sqlalchemy import Column, Integer, String, Float, Text, DateTime, JSON, ForeignKey, Boolean, UniqueConstraint, Index, text
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    """Base class for all models."""
    pass


class Document(Base):
    """Uploaded document model."""
    __tablename__ = "documents"
    __table_args__ = (
        Index("uq_document_logical_version", "logical_document_id", "version_number", unique=True),
        Index("uq_document_one_current_version", "logical_document_id", unique=True,
              sqlite_where=text("is_current = 1")),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    filename = Column(String(255), nullable=False)
    file_path = Column(String(500), nullable=False)
    file_size = Column(Integer, default=0)
    status = Column(String(50), default="uploaded")
    progress = Column(Float, default=0.0)
    processed_text = Column(Text, nullable=True)
    page_count = Column(Integer, nullable=True)
    metadata_json = Column(JSON, nullable=True)
    owner_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    logical_document_id = Column(String(64), nullable=True, index=True)
    version_number = Column(Integer, nullable=False, default=1)
    content_hash = Column(String(64), nullable=True, index=True)
    is_current = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    extractions = relationship("Extraction", back_populates="document", cascade="all, delete-orphan")
    audit_logs = relationship("AuditLog", back_populates="document", cascade="all, delete-orphan")

    @property
    def processing_error(self) -> str | None:
        """Return the first stored processing error for API responses."""
        processing = (self.metadata_json or {}).get("processing", {})
        errors = processing.get("errors", [])
        return errors[0] if errors else None


class Extraction(Base):
    """Extracted data from a document."""
    __tablename__ = "extractions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey("documents.id"), nullable=False)
    schema_type = Column(String(50), default="default")
    extracted_data = Column(JSON, nullable=False)
    confidence = Column(Float, nullable=True)
    review_status = Column(String(50), default="pending")
    template_id = Column(Integer, nullable=True)
    template_version = Column(Integer, nullable=True)
    template_snapshot = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    document = relationship("Document", back_populates="extractions")


class AuditLog(Base):
    """Audit trail for document actions."""
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey("documents.id"), nullable=False)
    action = Column(String(50), nullable=False)
    reviewer = Column(String(100), default="anonymous")
    details = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    document = relationship("Document", back_populates="audit_logs")


class IndexBuildJob(Base):
    """Durable status for a background index build, without storing document text."""
    __tablename__ = "index_build_jobs"
    __table_args__ = (
        Index("uq_index_job_active_catalog_hash", "catalog_hash", unique=True,
              sqlite_where=text("status IN ('pending', 'running')")),
    )

    id = Column(String(32), primary_key=True)
    catalog_hash = Column(String(64), nullable=False, index=True)
    status = Column(String(20), nullable=False, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    started_at = Column(DateTime, nullable=True)
    finished_at = Column(DateTime, nullable=True)
    document_count = Column(Integer, nullable=True)
    chunk_count = Column(Integer, nullable=True)
    error_type = Column(String(100), nullable=True)
    owner_user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    authorized_user_ids = Column(JSON, nullable=False, default=list)
    document_scope = Column(JSON, nullable=False, default=list)


class User(Base):
    """Local account with a salted password hash; no public registration."""
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    email = Column(String(320), nullable=False, unique=True, index=True)
    password_hash = Column(String(256), nullable=False)
    role = Column(String(20), nullable=False, default="viewer")
    is_active = Column(Boolean, nullable=False, default=True)
    token_version = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class Conversation(Base):
    """A user's persistent research thread."""
    __tablename__ = "conversations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    owner_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True)
    title = Column(String(200), nullable=False, default="New conversation")
    document_ids = Column(JSON, nullable=False, default=list)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    messages = relationship("Message", back_populates="conversation", cascade="all, delete-orphan")


class Message(Base):
    """Persisted user or assistant turn; content is not written to application logs."""
    __tablename__ = "messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    conversation_id = Column(Integer, ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True)
    role = Column(String(20), nullable=False)
    content = Column(Text, nullable=False)
    trace_id = Column(String(64), nullable=True, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    conversation = relationship("Conversation", back_populates="messages")
    sources = relationship("MessageSource", back_populates="message", cascade="all, delete-orphan")


class MessageSource(Base):
    """Historical citation provenance survives a document deletion."""
    __tablename__ = "message_sources"

    id = Column(Integer, primary_key=True, autoincrement=True)
    message_id = Column(Integer, ForeignKey("messages.id", ondelete="CASCADE"), nullable=False, index=True)
    document_id = Column(Integer, nullable=True, index=True)
    document_name = Column(String(255), nullable=True)
    page_number = Column(Integer, nullable=True)
    chunk_id = Column(String(128), nullable=True)
    source_type = Column(String(32), nullable=True)
    text_snippet = Column(Text, nullable=True)
    metadata_json = Column(JSON, nullable=True)
    message = relationship("Message", back_populates="sources")


class AnswerFeedback(Base):
    """Explicit user feedback, kept separate from model/retrieval decisions."""
    __tablename__ = "answer_feedback"
    __table_args__ = (UniqueConstraint("message_id", "user_id", name="uq_feedback_message_user"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    message_id = Column(Integer, ForeignKey("messages.id", ondelete="CASCADE"), nullable=False, index=True)
    conversation_id = Column(Integer, ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True)
    rating = Column(String(8), nullable=False)
    category = Column(String(40), nullable=True)
    comment = Column(Text, nullable=True)
    trace_id = Column(String(64), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class ComparisonHistory(Base):
    """Owner-scoped saved comparison and the exact document versions it used."""
    __tablename__ = "comparison_history"
    __table_args__ = (Index("ix_comparison_history_owner_created", "owner_id", "created_at"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    owner_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True)
    comparison_type = Column(String(24), nullable=False, default="documents")
    title = Column(String(255), nullable=False)
    source_document_ids = Column(JSON, nullable=False, default=list)
    source_versions = Column(JSON, nullable=False, default=list)
    result_json = Column(JSON, nullable=False)
    request_id = Column(String(64), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class ResearchJob(Base):
    """Durable owner-scoped answer request; running jobs are never replayed blindly."""
    __tablename__ = "research_jobs"
    __table_args__ = (
        Index("uq_research_job_active_dedupe", "dedupe_key", unique=True,
              sqlite_where=text("status IN ('pending', 'waiting_for_index', 'running')")),
        Index("ix_research_job_owner_created", "owner_user_id", "created_at"),
    )

    id = Column(String(32), primary_key=True)
    dedupe_key = Column(String(64), nullable=False)
    owner_user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    question = Column(Text, nullable=False)
    document_scope = Column(JSON, nullable=False, default=list)
    source_versions = Column(JSON, nullable=False, default=list)
    conversation_id = Column(Integer, ForeignKey("conversations.id", ondelete="SET NULL"), nullable=True, index=True)
    conversation_history = Column(JSON, nullable=False, default=list)
    top_k = Column(Integer, nullable=False, default=5)
    corpus_fingerprint = Column(String(64), nullable=True, index=True)
    index_job_id = Column(String(32), nullable=True, index=True)
    status = Column(String(24), nullable=False, default="pending", index=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    result_json = Column(JSON, nullable=True)
    citation_references = Column(JSON, nullable=False, default=list)
    error_category = Column(String(64), nullable=True)
    safe_error_message = Column(String(255), nullable=True)
    trace_id = Column(String(64), nullable=False, index=True)


class ResearchJobEvent(Base):
    """Durable, replayable lifecycle and validated-answer events for SSE clients."""
    __tablename__ = "research_job_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(String(32), ForeignKey("research_jobs.id", ondelete="CASCADE"), nullable=False, index=True)
    event_type = Column(String(40), nullable=False)
    data_json = Column(JSON, nullable=False, default=dict)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class ExtractionTemplate(Base):
    """Reusable, versioned extraction schema owned by a user or provided by system."""
    __tablename__ = "extraction_templates"
    __table_args__ = (Index("ix_extraction_template_owner_archived", "owner_id", "archived"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    owner_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True)
    name = Column(String(120), nullable=False)
    description = Column(Text, nullable=False, default="")
    schema_version = Column(Integer, nullable=False, default=1)
    fields = Column(JSON, nullable=False, default=list)
    is_system = Column(Boolean, nullable=False, default=False)
    archived = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)


class DocumentPermission(Base):
    """Explicit document grants for viewer/editor access."""
    __tablename__ = "document_permissions"
    __table_args__ = (UniqueConstraint("document_id", "user_id", name="uq_document_permission_user"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    permission = Column(String(16), nullable=False, default="viewer")
    granted_by = Column(Integer, ForeignKey("users.id"), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class DocumentOwnership(Base):
    """Canonical ownership relation with enforceable document/user foreign keys."""
    __tablename__ = "document_ownership"

    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True)
    owner_id = Column(Integer, ForeignKey("users.id", ondelete="RESTRICT"), nullable=False, index=True)
    assigned_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    assignment_source = Column(String(40), nullable=False, default="upload")
    assigned_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class LoginRateLimit(Base):
    """Durable fixed-window counters keyed by opaque account/IP digests."""
    __tablename__ = "login_rate_limits"
    __table_args__ = (UniqueConstraint("key_type", "key_hash", name="uq_login_limit_key"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    key_type = Column(String(8), nullable=False)
    key_hash = Column(String(64), nullable=False)
    window_started_at = Column(Integer, nullable=False)
    attempt_count = Column(Integer, nullable=False, default=0)


class RuntimeLease(Base):
    """Exclusive local API/index-builder process lease."""
    __tablename__ = "runtime_leases"

    name = Column(String(64), primary_key=True)
    owner_id = Column(String(32), nullable=False, unique=True)
    hostname = Column(String(255), nullable=False)
    pid = Column(Integer, nullable=False)
    acquired_at = Column(DateTime, nullable=False, default=datetime.utcnow)


class AuditEvent(Base):
    """Security and product audit trail with bounded metadata, separate from debug logs."""
    __tablename__ = "audit_events"
    __table_args__ = (Index("ix_audit_event_created_action", "created_at", "action"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    action = Column(String(64), nullable=False, index=True)
    resource_type = Column(String(40), nullable=True)
    resource_id = Column(String(128), nullable=True)
    outcome = Column(String(20), nullable=False, default="success")
    request_id = Column(String(64), nullable=True, index=True)
    metadata_json = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
