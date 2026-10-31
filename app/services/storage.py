"""Supabase Storage helpers for document bytes.

Uploaded PDFs live in the private ``documents`` bucket, keyed by
``{workspace_id}/{document_id}/{filename}``. The backend uses the service-role key
(server-side only) so it can write and read objects the anonymous client cannot.
"""
from __future__ import annotations

import tempfile
from functools import lru_cache
from pathlib import Path

from loguru import logger

from app.config import settings


class StorageError(RuntimeError):
    """Raised when a document object cannot be stored, read, or removed."""


@lru_cache(maxsize=1)
def _client():
    if (not settings.SUPABASE_URL
            or not settings.SUPABASE_SERVICE_ROLE_KEY
            or settings.SUPABASE_SERVICE_ROLE_KEY == "CHANGE_ME"):
        raise StorageError(
            "Supabase Storage is not configured; set SUPABASE_URL and "
            "SUPABASE_SERVICE_ROLE_KEY."
        )
    from supabase import create_client
    return create_client(settings.SUPABASE_URL, settings.SUPABASE_SERVICE_ROLE_KEY)


def object_path(workspace_id: str, document_id: str, filename: str) -> str:
    safe_name = Path((filename or "document.pdf").replace("\\", "/")).name
    return f"{workspace_id}/{document_id}/{safe_name}"


def upload_pdf(workspace_id: str, document_id: str, filename: str, data: bytes) -> str:
    """Store the PDF bytes and return the object path recorded on the row."""
    path = object_path(workspace_id, document_id, filename)
    try:
        _client().storage.from_(settings.SUPABASE_STORAGE_BUCKET).upload(
            path, data,
            file_options={"content-type": "application/pdf", "upsert": "true"},
        )
    except Exception as exc:
        raise StorageError(f"Document upload to storage failed ({type(exc).__name__}).") from exc
    logger.info("Uploaded document object {}", path)
    return path


def download_to_temp(storage_path: str) -> Path:
    """Download an object into a temporary PDF file and return its local path."""
    try:
        data = _client().storage.from_(settings.SUPABASE_STORAGE_BUCKET).download(storage_path)
    except Exception as exc:
        raise StorageError(f"Document download from storage failed ({type(exc).__name__}).") from exc
    handle = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    try:
        handle.write(data)
    finally:
        handle.close()
    return Path(handle.name)


def delete_object(storage_path: str | None) -> None:
    """Best-effort removal of a stored object; never raises for a missing path."""
    if not storage_path:
        return
    try:
        _client().storage.from_(settings.SUPABASE_STORAGE_BUCKET).remove([storage_path])
    except Exception as exc:  # pragma: no cover - cleanup path
        logger.warning("Could not delete storage object {} ({}).", storage_path, type(exc).__name__)
