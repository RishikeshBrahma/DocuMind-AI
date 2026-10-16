"""Retrieve relevant passages from the vector store."""
from loguru import logger

from app.rag.vector_store import VectorStore


class Retriever:
    """Retrieve relevant document passages for a query."""

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        document_ids: list[int] | None = None,
        min_score: float = 0.0,
    ) -> list[dict]:
        """Retrieve relevant passages.

        Args:
            query: The search query.
            top_k: Number of passages to retrieve.
            document_ids: Optionally filter by document IDs.
            min_score: Minimum relevance score threshold.

        Returns:
            List of relevant passage dictionaries.
        """
        results = self.vector_store.search(query, top_k=top_k * 2)

        # Filter by document IDs if specified
        if document_ids:
            results = [
                r for r in results if r.get("document_id") in document_ids
            ]

        # Filter by minimum score
        results = [r for r in results if r.get("score", 0) >= min_score]

        # Limit to top_k
        results = results[:top_k]

        logger.info(f"Retrieved {len(results)} passages for query: {query[:50]}...")
        return results

    def format_context(self, passages: list[dict]) -> str:
        """Format retrieved passages into a context string."""
        context_parts = []
        for i, passage in enumerate(passages, 1):
            doc_id = passage.get("document_id", "?")
            page = passage.get("page_number", "?")
            text = passage.get("text", "")
            context_parts.append(
                f"[Passage {i}] (Document {doc_id}, Page {page}):\n{text}"
            )
        return "\n\n".join(context_parts)
