"""Persisted, coalesced background index builds for research requests."""
import asyncio
import contextvars
import json
from datetime import datetime
from uuid import uuid4

from loguru import logger
from sqlalchemy import update

from app.database.models import IndexBuildJob
from app.database.session import async_session_factory
from app.observability import (
    get_request_id, reset_build_id, set_build_id,
)
from app.rag.indexer import DocumentIndexer, INDEX_BUILD_EXECUTOR


class IndexBuildManager:
    """Runs one dedicated index build at a time and persists observable status."""

    def __init__(self):
        self._lock = asyncio.Lock()
        self._active: dict[str, tuple[str, asyncio.Task]] = {}
        self._tasks: set[asyncio.Task] = set()
        self._stopping = False

    async def recover_abandoned(self) -> None:
        """Mark builds left pending/running by a prior process as interrupted."""
        async with async_session_factory() as session:
            await session.execute(
                update(IndexBuildJob)
                .where(IndexBuildJob.status.in_(["pending", "running"]))
                .values(status="interrupted", finished_at=datetime.utcnow())
            )
            await session.commit()

    async def ready_or_enqueue(self, documents: list, vector_store) -> dict:
        """Return ready for an exact corpus hash, otherwise a durable build ID."""
        catalog_hash = DocumentIndexer.catalog_hash_for_documents(documents)
        async with self._lock:
            if self._stopping:
                raise RuntimeError("Index build service is shutting down.")
            active = self._active.get(catalog_hash)
            if active:
                return {"status": "pending", "job_id": active[0], "catalog_hash": catalog_hash}

            # Do not wait behind another cold build merely to load the prior
            # generation. A different corpus version can be queued immediately.
            current = vector_store.loaded and vector_store.catalog_hash == catalog_hash
            if not self._active and not vector_store.loaded:
                loop = asyncio.get_running_loop()
                loaded = await loop.run_in_executor(INDEX_BUILD_EXECUTOR, vector_store.load)
                current = loaded and vector_store.catalog_hash == catalog_hash
            if current:
                return {"status": "ready", "catalog_hash": catalog_hash}

            job_id = uuid4().hex
            async with async_session_factory() as session:
                session.add(IndexBuildJob(
                    id=job_id, catalog_hash=catalog_hash, status="pending",
                    created_at=datetime.utcnow(),
                ))
                await session.commit()
            task = asyncio.create_task(
                self._run(job_id, catalog_hash, list(documents), vector_store),
                name=f"rag-index-{job_id}",
            )
            self._active[catalog_hash] = (job_id, task)
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
            logger.info(json.dumps({
                "event": "rag_index_job_queued", "job_id": job_id,
                "catalog_hash": catalog_hash, "request_id": get_request_id(),
            }, sort_keys=True, separators=(",", ":")))
            return {"status": "pending", "job_id": job_id, "catalog_hash": catalog_hash}

    async def _set_status(self, job_id: str, status: str, **fields) -> None:
        async with async_session_factory() as session:
            await session.execute(
                update(IndexBuildJob).where(IndexBuildJob.id == job_id)
                .values(status=status, **fields)
            )
            await session.commit()

    async def _run(self, job_id: str, catalog_hash: str, documents: list, vector_store) -> None:
        loop = asyncio.get_running_loop()
        started = datetime.utcnow()
        build_token = set_build_id(job_id)
        try:
            await self._set_status(job_id, "running", started_at=started)
            indexer = DocumentIndexer(vector_store)
            context = contextvars.copy_context()
            result = await loop.run_in_executor(
                INDEX_BUILD_EXECUTOR,
                context.run,
                indexer.ensure_current_documents, documents, None,
            )
            if result["catalog_hash"] != catalog_hash:
                raise RuntimeError("Index build published an unexpected corpus version.")
            await self._set_status(
                job_id, "completed", finished_at=datetime.utcnow(),
                document_count=result["document_count"], chunk_count=result["chunk_count"],
            )
            logger.info(json.dumps({
                "event": "rag_index_job_completed", "job_id": job_id,
                "catalog_hash": catalog_hash, "chunk_count": result["chunk_count"],
                "request_id": get_request_id(),
            }, sort_keys=True, separators=(",", ":")))
        except asyncio.CancelledError:
            await self._set_status(job_id, "interrupted", finished_at=datetime.utcnow())
            raise
        except Exception as exc:
            await self._set_status(
                job_id, "failed", finished_at=datetime.utcnow(),
                error_type=type(exc).__name__,
            )
            logger.exception(json.dumps({
                "event": "rag_index_job_failed", "job_id": job_id,
                "catalog_hash": catalog_hash, "error_type": type(exc).__name__,
                "request_id": get_request_id(),
            }, sort_keys=True, separators=(",", ":")))
        finally:
            reset_build_id(build_token)
            async with self._lock:
                active = self._active.get(catalog_hash)
                if active and active[0] == job_id:
                    self._active.pop(catalog_hash, None)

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
        """Persist active jobs as interrupted; the next startup can safely rebuild."""
        self._stopping = True
        for task in tuple(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*tuple(self._tasks), return_exceptions=True)
        await self.recover_abandoned()

