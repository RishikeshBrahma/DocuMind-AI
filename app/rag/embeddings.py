"""Sentence Transformer embeddings."""
import time
import numpy as np
from sentence_transformers import SentenceTransformer
from loguru import logger

from app.config import settings


class EmbeddingModel:
    """Generate embeddings using Sentence Transformers."""

    def __init__(self, model_name: str | None = None, *, local_files_only: bool = False):
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self.local_files_only = local_files_only
        self._model = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy-load the embedding model."""
        if self._model is None:
            started = time.perf_counter()
            logger.info(f"Loading embedding model: {self.model_name}")
            self._model = SentenceTransformer(
                self.model_name, local_files_only=self.local_files_only
            )
            logger.info(
                "Embedding model ready: model={} initialization_ms={:.2f}",
                self.model_name, (time.perf_counter() - started) * 1000,
            )
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        """Generate embeddings for a list of texts.

        Args:
            texts: List of text strings.

        Returns:
            NumPy array of shape (len(texts), embedding_dim).
        """
        embeddings = self.model.encode(
            texts, show_progress_bar=False, normalize_embeddings=True
        )
        logger.debug(f"Generated {len(texts)} embeddings")
        return embeddings

    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding for a single query."""
        return self.model.encode(
            [query], show_progress_bar=False, normalize_embeddings=True
        )[0]

    @property
    def dimension(self) -> int:
        """Get embedding dimension."""
        return self.model.get_sentence_embedding_dimension()
