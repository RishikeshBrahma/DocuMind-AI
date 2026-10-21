"""Rebuild the persisted RAG index through the same service as the API."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from app.database.session import get_session
from app.rag.indexer import DocumentIndexer
from app.rag.vector_store import VectorStore


async def rebuild_index():
    print("Rebuilding vector index from successfully processed documents...")
    async with get_session() as db:
        result = await DocumentIndexer(
            VectorStore(index_dir=str(settings.VECTOR_INDEX_DIR))
        ).rebuild(db)
    print(f"Index rebuilt: {result['chunk_count']} chunks from "
          f"{result['document_count']} documents.")


if __name__ == "__main__":
    asyncio.run(rebuild_index())
