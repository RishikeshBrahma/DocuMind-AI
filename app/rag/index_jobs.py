"""Durable status for admin-triggered re-embed index rebuilds.

The FAISS process-local build machinery is gone: chunks are embedded when a
document is processed (see ``DocumentProcessor`` + ``DocumentIndexer``). This
manager records the lifecycle of an explicit platform-admin rebuild so the
``/api/research/index`` action is observable and any build interrupted by a crash
is reconciled on the next startup. It also offers a narrow readiness check for
research jobs: a completed document is "indexed" once its chunks are stored, and
a completed document that has no chunks yet is embedded on demand.
"""
import hashlib
import json
from datetime import datetime, timezone

from loguru import logger
from sqlalchemy import update

from app.database.models import IndexBuildJob
from app.database.session import async_session_factory
from app.observability import get_request_id
from app.rag.indexer import DocumentIndexer


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _catalog_hash(documents) -> str:
    """A coarse, content-free fingerprint of the rebuilt corpus."""
    parts = sorted(f"{doc.id}:{doc.page_count or 0}" for doc in documents)
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:32]


class IndexBuildManager:
    """Persist observable status for rebuild runs (never stores document text)."""

    def __init__(self):
        self._stopping = False

    async def recover_abandoned(self) -> None:
        """Mark builds left pending/running by a prior process as interrupted."""
        async with async_session_factory() as session:
            await session.execute(
                update(IndexBuildJob)
                .where(IndexBuildJob.status.in_(["pending", "running"]))
                .values(status="interrupted", finished_at=_utcnow())
            )
            await session.commit()

    async def _set_status(self, job_id: str, status: str, **fields) -> None:
        async with async_session_factory() as session:
            await session.execute(
                update(IndexBuildJob).where(IndexBuildJob.id == job_id).values(status=status, **fields)
            )
            await session.commit()

    async def ensure_indexed(self, documents, vector_store) -> dict:
        """Make sure every given (completed, current) document has stored chunks.

        Returns ``{"status": "ready", "indexed_document_ids": [...]}`` listing the
        documents that had to be embedded now. Re-embedding is idempotent, so this
        is safe to repeat after a crash.
        """
        if self._stopping:
            raise RuntimeError("Index build service is shutting down.")
        ids = [str(doc.id) for doc in documents]
        counts = await vector_store.chunk_counts(ids)
        missing = [doc for doc in documents if counts.get(str(doc.id), 0) == 0]
        indexed = []
        if missing:
            indexer = DocumentIndexer(vector_store)
            for document in missing:
                if await indexer.index_document(document):
                    indexed.append(str(document.id))
        return {"status": "ready", "indexed_document_ids": indexed,
                "catalog_hash": DocumentIndexer.catalog_hash_for_documents(documents)}

    async def run_rebuild(self, db, vector_store, user_id: str | None = None) -> dict:
        """Re-embed every completed document and record the job's outcome."""
        if self._stopping:
            raise RuntimeError("Index build service is shutting down.")
        from app.database.repositories import DocumentRepository

        documents = await DocumentRepository(db).list_documents()
        catalog_hash = _catalog_hash(documents)
        job_id = hashlib.sha256(f"{catalog_hash}:{_utcnow().timestamp()}".encode()).hexdigest()[:32]
        await self._create_job(job_id, catalog_hash, user_id,
                               sorted(str(doc.id) for doc in documents))

        started = _utcnow()
        await self._set_status(job_id, "running", started_at=started)
        try:
            result = await DocumentIndexer(vector_store).rebuild(db)
        except Exception as exc:
            await self._set_status(
                job_id, "failed", finished_at=_utcnow(), error_type=type(exc).__name__,
            )
            logger.exception(json.dumps({
                "event": "rag_index_job_failed", "job_id": job_id,
                "catalog_hash": catalog_hash, "error_type": type(exc).__name__,
                "request_id": get_request_id(),
            }, sort_keys=True, separators=(",", ":")))
            raise
        finished = _utcnow()
        await self._set_status(
            job_id, "completed", finished_at=finished,
            document_count=result["document_count"], chunk_count=result["chunk_count"],
        )
        logger.info(json.dumps({
            "event": "rag_index_job_completed", "job_id": job_id,
            "catalog_hash": catalog_hash, "chunk_count": result["chunk_count"],
            "request_id": get_request_id(),
        }, sort_keys=True, separators=(",", ":")))
        return {**result, "job_id": job_id, "catalog_hash": catalog_hash}

    async def _create_job(self, job_id: str, catalog_hash: str, user_id: str | None = None,
                          document_scope: list[str] | None = None) -> None:
        async with async_session_factory() as session:
            session.add(IndexBuildJob(
                id=job_id, catalog_hash=catalog_hash, status="pending",
                created_at=_utcnow(), owner_user_id=user_id,
                authorized_user_ids=[user_id] if user_id else [],
                document_scope=document_scope or [],
            ))
            await session.commit()

    async def get_job(self, job_id: str) -> dict | None:
        async with async_session_factory() as session:
            job = await session.get(IndexBuildJob, job_id)
            if job is None:
                return None
            return {
                "job_id": job.id, "catalog_hash": job.catalog_hash,
                "status": job.status, "created_at": job.created_at.isoformat(),
                "started_at": job.started_at.isoformat() if job.started_at else None,
                "finished_at": job.finished_at.isoformat() if job.finished_at else None,
                "document_count": job.document_count, "chunk_count": job.chunk_count,
                "error": job.error_type,
            }

    async def shutdown(self) -> None:
        """Persist any active jobs as interrupted; the next startup can rebuild."""
        self._stopping = True
        await self.recover_abandoned()
