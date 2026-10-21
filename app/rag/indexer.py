"""Shared page-aware indexing for API requests and the rebuild command."""
import hashlib
from app.database.repositories import DocumentRepository
from app.rag.chunker import TextChunker
from app.rag.vector_store import VectorStore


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

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store

    @staticmethod
    def chunks_for_documents(documents: list) -> tuple[list[dict], str]:
        chunker = TextChunker()
        chunks: list[dict] = []
        catalog = hashlib.sha256()
        for document in sorted(documents, key=lambda item: item.id):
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
            for source_type, content in (("text", text_pages), ("table", table_pages)):
                page_chunks = chunker.chunk_pages(
                    content, document_id=document.id, filename=document.filename,
                    source_type=source_type,
                )
                chunks.extend(page_chunks)
        for chunk in chunks:
            catalog.update(chunk["chunk_id"].encode("ascii"))
            catalog.update(chunk["text"].encode("utf-8"))
        return chunks, catalog.hexdigest()

    async def rebuild(self, db) -> dict:
        """Rebuild from current DB state. Repeated calls replace, never append."""
        documents = await DocumentRepository(db).list_documents()
        chunks, catalog_hash = self.chunks_for_documents(documents)
        self.vector_store.build_index(chunks, catalog_hash=catalog_hash)
        self.vector_store.save()
        return {"document_count": len({c["document_id"] for c in chunks}), "chunk_count": len(chunks),
                "catalog_hash": catalog_hash}

    async def ensure_current(self, db) -> dict:
        """Load and compare catalog signature, rebuilding on missing/stale files."""
        documents = await DocumentRepository(db).list_documents()
        chunks, catalog_hash = self.chunks_for_documents(documents)
        if not self.vector_store.loaded:
            self.vector_store.load()
        if self.vector_store.loaded and self.vector_store.catalog_hash == catalog_hash:
            return {"document_count": len({c["document_id"] for c in chunks}),
                    "chunk_count": len(chunks), "catalog_hash": catalog_hash, "rebuilt": False}
        self.vector_store.build_index(chunks, catalog_hash=catalog_hash)
        self.vector_store.save()
        return {"document_count": len({c["document_id"] for c in chunks}),
                "chunk_count": len(chunks), "catalog_hash": catalog_hash, "rebuilt": True}
