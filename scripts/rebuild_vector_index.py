"""Rebuild the FAISS vector index from all processed documents."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import settings
from app.database.session import get_session
from app.database.repositories import DocumentRepository
from app.rag.chunker import TextChunker
from app.rag.vector_store import VectorStore


async def rebuild_index():
    """Rebuild the vector index from all documents."""
    print("Rebuilding vector index...")

    async with get_session() as db:
        repo = DocumentRepository(db)
        documents = await repo.list_documents()

    chunker = TextChunker()
    all_chunks = []

    for doc in documents:
        if doc.processed_text:
            # Assume processed_text is stored as a simple string
            pages = {1: doc.processed_text}
            chunks = chunker.chunk_pages(pages, document_id=doc.id)
            all_chunks.extend(chunks)

    if not all_chunks:
        print("No documents to index.")
        return

    vector_store = VectorStore(index_dir=str(settings.VECTOR_INDEX_DIR))
    vector_store.build_index(all_chunks)
    vector_store.save()

    print(f"Index rebuilt with {len(all_chunks)} chunks from {len(documents)} documents.")


if __name__ == "__main__":
    asyncio.run(rebuild_index())
