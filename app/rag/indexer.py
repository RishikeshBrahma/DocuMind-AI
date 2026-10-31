"""Shared page-aware indexing for API requests and the rebuild command."""
import hashlib
import json
import threading
import time
import asyncio
import contextvars
from concurrent.futures import ThreadPoolExecutor
from loguru import logger
from app.database.repositories import DocumentRepository
from app.rag.chunker import TextChunker
from app.rag.vector_store import VectorStore
from app.observability import get_build_id, get_request_id


# A dedicated single worker prevents index builds from consuming ASGI's shared
# thread pool or competing with one another. Python/FAISS/model work stays off-loop.
INDEX_BUILD_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rag-index")


def _table_content(page: dict) -> str:
    if page.get("table_text"):
        return str(page["table_text"])
    lines = []
    for table in page.get("tables", []) or []:
        headers = table.get("headers") or []
        rows = table.get("rows") or []
        if headers:
            lines.append(" | ".join(str(cell) for cell in headers))
        lines.extend(" | ".join(str(cell) for cell in row) for row in rows)
    return "\n".join(lines)


class DocumentIndexer:
    """Builds a stable full-corpus index from successfully processed records."""

    # get_vector_store creates request-scoped wrappers, but their files and
    # embedding model are process-shared. Serialize freshness/build/publish.
    _index_lock = threading.RLock()

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store

    @staticmethod
    def _document_sources(documents: list) -> list[dict]:
        """Collect only chunk inputs, without creating chunks or loading a model."""
        sources = []
        for document in sorted(documents, key=lambda item: item.id):
            if not getattr(document, "is_current", True):
                continue
            processing = (document.metadata_json or {}).get("processing", {})
            pages = (document.metadata_json or {}).get("pages") or []
            if (document.status != "completed" or processing.get("errors")
                    or processing.get("status") == "failed"):
                continue
            if not pages:
                # Only single-page legacy records have an unambiguous page reference.
                if document.processed_text and (document.page_count in (None, 1)):
                    pages = [{"page_number": 1, "text": document.processed_text}]
                else:
                    continue
            text_pages: dict[int, str] = {}
            table_pages: dict[int, str] = {}
            for page in pages:
                page_num = page.get("page_number")
                if not isinstance(page_num, int) or page_num < 1:
                    continue
                if page.get("text"):
                    text_pages[page_num] = str(page["text"])
                table_text = _table_content(page)
                if table_text.strip():
                    table_pages[page_num] = table_text
            sources.append({
                "document_id": document.id,
                "filename": document.filename,
                "version_number": getattr(document, "version_number", 1) or 1,
                "text_pages": text_pages,
                "table_pages": table_pages,
            })
        return sources

    @staticmethod
    def catalog_hash_for_documents(documents: list) -> str:
        """Hash source text, provenance, and chunking settings before chunking."""
        chunker = TextChunker()
        signature = {
            "chunker": {
                "algorithm": "page-split-sentence-boundary-v1",
                "chunk_size": chunker.chunk_size,
                "chunk_overlap": chunker.chunk_overlap,
            },
            "documents": DocumentIndexer._document_sources(documents),
        }
        payload = json.dumps(
            signature, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @staticmethod
    def chunks_for_documents(documents: list) -> tuple[list[dict], str]:
        chunker = TextChunker()
        chunks: list[dict] = []
        sources = DocumentIndexer._document_sources(documents)
        for source in sources:
            document_id = source["document_id"]
            filename = source["filename"]
            text_pages = source["text_pages"]
            table_pages = source["table_pages"]
            for source_type, content in (("text", text_pages), ("table", table_pages)):
                page_chunks = chunker.chunk_pages(
                    content, document_id=document_id, filename=filename,
                    source_type=source_type,
                )
                for chunk in page_chunks:
                    chunk["version_number"] = source["version_number"]
                    chunk.setdefault("metadata", {})["version_number"] = source["version_number"]
                chunks.extend(page_chunks)
        return chunks, DocumentIndexer.catalog_hash_for_documents(documents)

    async def rebuild(self, db) -> dict:
        """Rebuild from current DB state. Repeated calls replace, never append."""
        documents = await DocumentRepository(db).list_documents()
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(INDEX_BUILD_EXECUTOR, self.rebuild_documents, documents)

    def rebuild_documents(self, documents: list) -> dict:
        """Synchronous rebuild implementation for the dedicated worker thread."""
        with self._index_lock:
            chunks, catalog_hash = self.chunks_for_documents(documents)
            self.vector_store.build_index(chunks, catalog_hash=catalog_hash)
            self.vector_store.save()
        return {"document_count": len({c["document_id"] for c in chunks}), "chunk_count": len(chunks),
                "catalog_hash": catalog_hash}

    async def ensure_current_async(self, db) -> dict:
        """Fetch the DB snapshot asynchronously, then check/build off the ASGI loop."""
        started = time.perf_counter()
        documents = await DocumentRepository(db).list_documents()
        loop = asyncio.get_running_loop()
        context = contextvars.copy_context()
        return await loop.run_in_executor(
            INDEX_BUILD_EXECUTOR, context.run,
            self.ensure_current_documents, documents, started,
        )

    async def ensure_current(self, db) -> dict:
        """Load and compare catalog signature, rebuilding on missing/stale files."""
        started = time.perf_counter()
        documents = await DocumentRepository(db).list_documents()
        return self.ensure_current_documents(documents, started)

    def ensure_current_documents(self, documents: list, started: float | None = None) -> dict:
        """Synchronous freshness/build path; callers in ASGI should offload it."""
        started = started or time.perf_counter()
        with self._index_lock:
            return self._ensure_current_locked(documents, started)

    def _ensure_current_locked(self, documents: list, started: float) -> dict:
        """Check/rebuild/publish while holding the process-wide index lock."""
        hash_started = time.perf_counter()
        catalog_hash = self.catalog_hash_for_documents(documents)
        hash_ms = round((time.perf_counter() - hash_started) * 1000, 2)
        if not self.vector_store.loaded:
            self.vector_store.load()
        if self.vector_store.loaded and self.vector_store.catalog_hash == catalog_hash:
            result = {"document_count": len({c.get("document_id") for c in self.vector_store.metadata}),
                      "chunk_count": len(self.vector_store.metadata), "catalog_hash": catalog_hash,
                      "rebuilt": False, "chunk_generation_ms": 0.0, "catalog_hash_ms": hash_ms}
            logger.info(json.dumps({
                "event": "rag_index_current", **result,
                "request_id": get_request_id(), "build_id": get_build_id(),
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            }, sort_keys=True, separators=(",", ":")))
            return result
        chunk_started = time.perf_counter()
        logger.info(json.dumps({
            "event": "rag_index_stage_started", "stage": "chunk_generation",
            "request_id": get_request_id(), "build_id": get_build_id(),
            "catalog_hash": catalog_hash, "document_count": len(documents),
        }, sort_keys=True, separators=(",", ":")))
        chunks, generated_catalog_hash = self.chunks_for_documents(documents)
        chunk_ms = round((time.perf_counter() - chunk_started) * 1000, 2)
        # Both hashes derive from the same exact source/config inputs. Fail closed
        # if that invariant ever changes, rather than publishing mismatched data.
        if generated_catalog_hash != catalog_hash:
            raise RuntimeError("RAG catalog changed while preparing document chunks.")
        logger.info(json.dumps({
            "event": "rag_index_stage_complete", "stage": "chunk_generation",
            "request_id": get_request_id(), "build_id": get_build_id(),
            "catalog_hash": catalog_hash, "chunk_count": len(chunks),
            "latency_ms": chunk_ms,
        }, sort_keys=True, separators=(",", ":")))
        build_started = time.perf_counter()
        logger.info(json.dumps({
            "event": "rag_index_stage_started", "stage": "embedding_and_faiss_build",
            "request_id": get_request_id(), "build_id": get_build_id(),
            "catalog_hash": catalog_hash, "chunk_count": len(chunks),
        }, sort_keys=True, separators=(",", ":")))
        self.vector_store.build_index(chunks, catalog_hash=catalog_hash)
        build_ms = round((time.perf_counter() - build_started) * 1000, 2)
        persist_started = time.perf_counter()
        self.vector_store.save()
        persist_ms = round((time.perf_counter() - persist_started) * 1000, 2)
        logger.info(json.dumps({
            "event": "rag_index_stage_complete", "stage": "index_save",
            "request_id": get_request_id(), "build_id": get_build_id(),
            "catalog_hash": catalog_hash, "latency_ms": persist_ms,
            "embedding_and_faiss_build_ms": build_ms,
        }, sort_keys=True, separators=(",", ":")))
        result = {"document_count": len({c["document_id"] for c in chunks}),
                  "chunk_count": len(chunks), "catalog_hash": catalog_hash, "rebuilt": True,
                  "chunk_generation_ms": chunk_ms, "catalog_hash_ms": hash_ms,
                  "embedding_and_faiss_build_ms": build_ms, "index_save_ms": persist_ms}
        logger.info(json.dumps({
            "event": "rag_index_rebuilt", **result,
            "request_id": get_request_id(), "build_id": get_build_id(),
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }, sort_keys=True, separators=(",", ":")))
        return result
