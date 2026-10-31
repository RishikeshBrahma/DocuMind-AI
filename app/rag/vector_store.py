"""Supabase Postgres + pgvector document-chunk store.

Replaces the former process-local FAISS index. Chunks and their embeddings live in
``public.document_chunks``; retrieval is an approximate-nearest-neighbour query over
pgvector with tenant scoping applied in SQL (defense-in-depth alongside the router's
allowed-document filtering). Embeddings are L2-normalized, so cosine distance ranks
the same as the previous inner-product FAISS index.
"""
from __future__ import annotations

import asyncio
from typing import Iterable

import numpy as np
from loguru import logger
from sqlalchemy import delete, select

from app.database.models import Chunk
from app.database.session import async_session_factory
from app.rag.embeddings import EmbeddingModel


class VectorStoreError(RuntimeError):
    """Raised when chunk data cannot safely be read or searched."""


def _uuid_tuple(values: Iterable) -> tuple[str, ...]:
    return tuple(str(value) for value in values if value is not None)


class VectorStore:
    """Postgres/pgvector-backed vector store for document chunks."""

    def __init__(self, embedding_model: EmbeddingModel | None = None, *, session_factory=None):
        self.embedding_model = embedding_model or EmbeddingModel()
        self._session_factory = session_factory or async_session_factory

    async def upsert_chunks(
        self, document_id: str, workspace_id: str, chunks: list[dict],
    ) -> int:
        """Embed ``chunks`` and replace the document's stored chunk rows."""
        if not chunks:
            async with self._session_factory() as session:
                await session.execute(delete(Chunk).where(Chunk.document_id == document_id))
                await session.commit()
            return 0
        texts = [str(chunk["text"]) for chunk in chunks]
        embeddings = await asyncio.to_thread(self.embedding_model.embed, texts)
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
            raise VectorStoreError("Embedding output does not match the chunk list.")

        async with self._session_factory() as session:
            await session.execute(delete(Chunk).where(Chunk.document_id == document_id))
            for ordinal, (chunk, vector) in enumerate(zip(chunks, embeddings)):
                session.add(Chunk(
                    document_id=document_id,
                    workspace_id=workspace_id,
                    page_number=chunk.get("page_number"),
                    ordinal=ordinal,
                    content=str(chunk.get("text", "")),
                    embedding=[float(value) for value in vector],
                    doc_metadata={
                        "filename": chunk.get("filename"),
                        "source_type": chunk.get("source_type", "text"),
                        "chunk_id": chunk.get("chunk_id"),
                        "version_number": chunk.get("version_number"),
                    },
                ))
            await session.commit()
        logger.info("Upserted {} chunks for document {}", len(chunks), document_id)
        return len(chunks)

    async def search(
        self, query: str, top_k: int = 5, *,
        document_ids: list[str] | None = None,
        workspace_ids: list[str] | tuple[str, ...] | None = None,
        fetch_multiplier: int = 4,
    ) -> list[dict]:
        """Return nearest chunks, always restricted to the caller's scope.

        ``document_ids`` is the authoritative answerable set chosen by the router;
        when present the query never touches other documents. ``workspace_ids`` is
        an optional additional narrowing.
        """
        if top_k <= 0 or document_ids == []:
            return []
        query_vector = np.asarray(self.embedding_model.embed_query(query), dtype=np.float32)
        limit = max(top_k * fetch_multiplier, top_k)

        async with self._session_factory() as session:
            distance = Chunk.embedding.cosine_distance([float(v) for v in query_vector])
            stmt = select(
                Chunk.document_id, Chunk.page_number, Chunk.content, Chunk.doc_metadata,
                (1.0 - distance).label("score"),
            ).order_by(distance).limit(limit)
            if document_ids is not None:
                stmt = stmt.where(Chunk.document_id.in_(_uuid_tuple(document_ids)))
            if workspace_ids:
                stmt = stmt.where(Chunk.workspace_id.in_(_uuid_tuple(workspace_ids)))
            result = await session.execute(stmt)
            rows = result.all()

        results = []
        for row in rows:
            metadata = row.doc_metadata or {}
            results.append({
                "text": row.content,
                "document_id": str(row.document_id),
                "page_number": row.page_number,
                "filename": metadata.get("filename"),
                "source_type": metadata.get("source_type", "text"),
                "chunk_id": metadata.get("chunk_id"),
                "version_number": metadata.get("version_number"),
                "score": float(row.score),
            })
        return results

    async def get_chunks(
        self, *, document_ids: list[str] | tuple[str, ...] | None = None,
        source_type: str | None = None,
    ) -> list[dict]:
        """Deterministic provenance lookups (e.g. labeled table chunks) with no embedding."""
        if document_ids == []:
            return []
        async with self._session_factory() as session:
            stmt = select(Chunk.document_id, Chunk.page_number, Chunk.content, Chunk.doc_metadata)
            if document_ids is not None:
                stmt = stmt.where(Chunk.document_id.in_(_uuid_tuple(document_ids)))
            if source_type is not None:
                stmt = stmt.where(Chunk.doc_metadata["source_type"].astext == source_type)
            result = await session.execute(stmt)
            rows = result.all()
        output = []
        for row in rows:
            metadata = row.doc_metadata or {}
            output.append({
                "text": row.content,
                "document_id": str(row.document_id),
                "page_number": row.page_number,
                "filename": metadata.get("filename"),
                "source_type": metadata.get("source_type", "text"),
                "chunk_id": metadata.get("chunk_id"),
                "version_number": metadata.get("version_number"),
            })
        return output

    async def delete_document_chunks(self, document_id: str) -> None:
        async with self._session_factory() as session:
            await session.execute(delete(Chunk).where(Chunk.document_id == document_id))
            await session.commit()

    async def chunk_counts(self, document_ids: list[str] | tuple[str, ...]) -> dict[str, int]:
        """Stored chunk count per document (documents without chunks map to ``0``)."""
        ids = _uuid_tuple(document_ids)
        if not ids:
            return {}
        from sqlalchemy import func
        async with self._session_factory() as session:
            result = await session.execute(
                select(Chunk.document_id, func.count())
                .where(Chunk.document_id.in_(ids))
                .group_by(Chunk.document_id)
            )
            counts = {str(row[0]): int(row[1]) for row in result.all()}
        return {doc_id: counts.get(doc_id, 0) for doc_id in ids}

    async def count_chunks(self, document_id: str) -> int:
        from sqlalchemy import func
        async with self._session_factory() as session:
            result = await session.execute(
                select(func.count()).select_from(Chunk).where(Chunk.document_id == document_id)
            )
            return int(result.scalar_one())
