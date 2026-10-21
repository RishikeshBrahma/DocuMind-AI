"""SQLAlchemy database models."""
from datetime import datetime

from sqlalchemy import Column, Integer, String, Float, Text, DateTime, JSON, ForeignKey
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    """Base class for all models."""
    pass


class Document(Base):
    """Uploaded document model."""
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, autoincrement=True)
    filename = Column(String(255), nullable=False)
    file_path = Column(String(500), nullable=False)
    file_size = Column(Integer, default=0)
    status = Column(String(50), default="uploaded")
    progress = Column(Float, default=0.0)
    processed_text = Column(Text, nullable=True)
    page_count = Column(Integer, nullable=True)
    metadata_json = Column(JSON, nullable=True)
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
