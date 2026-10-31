"""Persisted, coalesced background index builds for research requests."""
import asyncio
import contextvars
import json
import os
import socket
from datetime import datetime
from uuid import uuid4

from loguru import logger
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError

from app.database.models import IndexBuildJob, RuntimeLease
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
        self._owner_id = uuid4().hex
        self._owns_runtime_lease = False

    @staticmethod
    def _pid_is_alive(pid: int) -> bool:
        if os.name == "nt":
            import ctypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            open_process = kernel32.OpenProcess
            open_process.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
            open_process.restype = ctypes.c_void_p
            get_exit_code = kernel32.GetExitCodeProcess
            get_exit_code.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
            get_exit_code.restype = ctypes.c_int
            close_handle = kernel32.CloseHandle
            close_handle.argtypes = [ctypes.c_void_p]
            close_handle.restype = ctypes.c_int

            handle = open_process(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                error = ctypes.get_last_error()
                if error == 5:  # Access denied still proves that the process exists.
                    return True
                if error in {6, 87}:  # Invalid handle or PID does not identify a process.
                    return False
                raise ctypes.WinError(error)
            try:
                exit_code = ctypes.c_uint32()
                if not get_exit_code(handle, ctypes.byref(exit_code)):
                    error = ctypes.get_last_error()
                    if error == 5:
                        return True
                    raise ctypes.WinError(error)
                return exit_code.value == 259  # STILL_ACTIVE
            finally:
                close_handle(handle)
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    async def start(self) -> None:
        """Take an exclusive durable process lease before recovery/building."""
        if self._owns_runtime_lease:
            return
        hostname, pid = socket.gethostname(), os.getpid()
        startup_error = None
        try:
            async with async_session_factory() as session:
                lease = await session.get(RuntimeLease, "api-index-builder")
                if lease is not None and lease.owner_id != self._owner_id:
                    if lease.hostname != hostname:
                        startup_error = RuntimeError("Another host owns the SQLite index-builder lease; manual recovery is required.")
                    elif self._pid_is_alive(lease.pid):
                        startup_error = RuntimeError("Another API process is active. DocuMind currently supports one API worker.")
                    else:
                        lease.owner_id = self._owner_id
                        lease.hostname = hostname
                        lease.pid = pid
                        lease.acquired_at = datetime.utcnow()
                elif lease is None:
                    session.add(RuntimeLease(
                        name="api-index-builder", owner_id=self._owner_id,
                        hostname=hostname, pid=pid, acquired_at=datetime.utcnow(),
                    ))
                if startup_error is None:
                    await session.commit()
                    self._owns_runtime_lease = True
                else:
                    await session.rollback()
                    await session.close()
        except IntegrityError as exc:
            # Another process won the no-row race. Fail closed; never recover its jobs.
            raise RuntimeError("Another API process acquired the runtime lease during startup.") from exc
        if startup_error is not None:
            raise startup_error
        # Recovery only runs while holding the singleton lease, so it cannot
        # interrupt a live builder in another worker.
        try:
            await self.recover_abandoned()
        except Exception:
            await self._release_runtime_lease()
            raise

    async def _release_runtime_lease(self) -> None:
        if not self._owns_runtime_lease:
            return
        async with async_session_factory() as session:
            lease = await session.get(RuntimeLease, "api-index-builder")
            if lease and lease.owner_id == self._owner_id:
                await session.delete(lease)
                await session.commit()
        self._owns_runtime_lease = False

    async def recover_abandoned(self) -> None:
        """Mark builds left pending/running by a prior process as interrupted."""
        if not self._owns_runtime_lease:
            raise RuntimeError("Acquire the runtime lease before recovering index jobs.")
        async with async_session_factory() as session:
            await session.execute(
                update(IndexBuildJob)
                .where(IndexBuildJob.status.in_(["pending", "running"]))
                .values(status="interrupted", finished_at=datetime.utcnow())
            )
            await session.commit()

    async def ready_or_enqueue(self, documents: list, vector_store, user_id: int | None = None) -> dict:
        """Return ready for an exact corpus hash, otherwise a durable build ID."""
        catalog_hash = DocumentIndexer.catalog_hash_for_documents(documents)
        async with self._lock:
            if self._stopping:
                raise RuntimeError("Index build service is shutting down.")
            active = self._active.get(catalog_hash)
            if active:
                if user_id is not None:
                    async with async_session_factory() as session:
                        job = await session.get(IndexBuildJob, active[0])
                        if job:
                            authorized = set(job.authorized_user_ids or [])
                            authorized.add(user_id)
                            job.authorized_user_ids = sorted(authorized)
                            await session.commit()
                return {"status": "pending", "job_id": active[0], "catalog_hash": catalog_hash}

            async with async_session_factory() as session:
                persisted = await session.scalar(select(IndexBuildJob).where(
                    IndexBuildJob.catalog_hash == catalog_hash,
                    IndexBuildJob.status.in_(["pending", "running"]),
                ))
                if persisted is not None:
                    authorized = set(persisted.authorized_user_ids or [])
                    if user_id is not None:
                        authorized.add(user_id)
                        persisted.authorized_user_ids = sorted(authorized)
                    await session.commit()
                    return {"status": "pending", "job_id": persisted.id, "catalog_hash": catalog_hash}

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
            try:
                async with async_session_factory() as session:
                    session.add(IndexBuildJob(
                    id=job_id, catalog_hash=catalog_hash, status="pending",
                    created_at=datetime.utcnow(),
                    owner_user_id=user_id,
                    authorized_user_ids=[user_id] if user_id is not None else [],
                    document_scope=sorted({doc.id for doc in documents}),
                    ))
                    await session.commit()
            except IntegrityError:
                async with async_session_factory() as session:
                    winner = await session.scalar(select(IndexBuildJob).where(
                        IndexBuildJob.catalog_hash == catalog_hash,
                        IndexBuildJob.status.in_(["pending", "running"]),
                    ))
                    if winner is None:
                        raise
                    if user_id is not None:
                        winner.authorized_user_ids = sorted(set(winner.authorized_user_ids or []) | {user_id})
                        await session.commit()
                    return {"status": "pending", "job_id": winner.id, "catalog_hash": catalog_hash}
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
        await self._release_runtime_lease()

