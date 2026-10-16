"""FAISS vector store for document embeddings."""
from pathlib import Path
import json

import faiss
import numpy as np
from loguru import logger

from app.rag.embeddings import EmbeddingModel


class VectorStore:
    """FAISS-based vector store for document chunks."""

    def __init__(self, index_dir: str, embedding_model: EmbeddingModel | None = None):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_model = embedding_model or EmbeddingModel()
        self.index: faiss.IndexFlatIP | None = None
        self.metadata: list[dict] = []

    def build_index(self, chunks: list[dict]) -> None:
        """Build a FAISS index from document chunks.

        Args:
            chunks: List of chunk dicts with 'text' and metadata.
        """
        texts = [c["text"] for c in chunks]
        embeddings = self.embedding_model.embed(texts)

        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings.astype(np.float32))
        self.metadata = chunks

        logger.info(f"Built FAISS index with {len(chunks)} vectors (dim={dimension})")

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Search the vector store for relevant chunks.

        Args:
            query: Search query text.
            top_k: Number of results to return.

        Returns:
            List of result dicts with chunk data and scores.
        """
        if self.index is None:
            self.load()

        query_embedding = self.embedding_model.embed_query(query)
        scores, indices = self.index.search(
            query_embedding.reshape(1, -1).astype(np.float32), top_k
        )

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.metadata):
                result = dict(self.metadata[idx])
                result["score"] = float(score)
                results.append(result)

        return results

    def save(self) -> None:
        """Save the index and metadata to disk."""
        if self.index is None:
            return
        faiss.write_index(self.index, str(self.index_dir / "index.faiss"))
        with open(self.index_dir / "metadata.json", "w") as f:
            json.dump(self.metadata, f)
        logger.info("Vector store saved.")

    def load(self) -> None:
        """Load the index and metadata from disk."""
        index_path = self.index_dir / "index.faiss"
        meta_path = self.index_dir / "metadata.json"
        if index_path.exists() and meta_path.exists():
            self.index = faiss.read_index(str(index_path))
            with open(meta_path) as f:
                self.metadata = json.load(f)
            logger.info(f"Vector store loaded: {self.index.ntotal} vectors")
        else:
            logger.warning("No vector store found on disk.")
