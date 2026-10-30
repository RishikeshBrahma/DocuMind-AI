"""Re-embed every completed document into the Postgres/pgvector chunk store."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.database.session import get_session
from app.dependencies import get_vector_store
from app.rag.indexer import DocumentIndexer


async def rebuild_index():
    print("Re-embedding successfully processed documents into pgvector...")
    async with get_session() as db:
        result = await DocumentIndexer(get_vector_store()).rebuild(db)
    print(f"Index rebuilt: {result['chunk_count']} chunks from "
          f"{result['document_count']} documents.")


if __name__ == "__main__":
    asyncio.run(rebuild_index())
