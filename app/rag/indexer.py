"""Page-aware indexing into the Postgres/pgvector chunk store."""
from loguru import logger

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
    """Build page-aware chunks from a processed document and store them in Postgres."""

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store

    @staticmethod
    def chunks_for_document(document) -> list[dict]:
        """Chunk the stored pages (text + tables) for one document."""
        chunker = TextChunker()
        pages = (document.doc_metadata or {}).get("pages") or []
        if not pages:
            # Only single-page legacy records have an unambiguous page reference.
            if document.page_count in (None, 1) and (document.doc_metadata or {}).get("text"):
                pages = [{"page_number": 1, "text": document.doc_metadata["text"]}]
            else:
                return []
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
        chunks: list[dict] = []
        for source_type, content in (("text", text_pages), ("table", table_pages)):
            chunks.extend(chunker.chunk_pages(
                content, document_id=document.id, filename=document.filename,
                source_type=source_type,
            ))
        return chunks

    async def index_document(self, document) -> int:
        """Embed and persist this document's chunks (idempotent replace)."""
        if document.workspace_id is None:
            logger.warning("Document {} has no workspace; skipping indexing.", document.id)
            return 0
        chunks = self.chunks_for_document(document)
        if not chunks:
            await self.vector_store.delete_document_chunks(document.id)
            return 0
        return await self.vector_store.upsert_chunks(document.id, document.workspace_id, chunks)

    async def rebuild(self, db) -> dict:
        """Re-embed every completed document into the chunk store."""
        documents = await DocumentRepository(db).list_documents()
        chunk_count = 0
        indexed = 0
        for document in documents:
            processing = (document.doc_metadata or {}).get("processing", {})
            if document.status != "completed" or processing.get("errors"):
                continue
            chunk_count += await self.index_document(document)
            indexed += 1
        return {"document_count": indexed, "chunk_count": chunk_count}
