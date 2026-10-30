"""Shared dependencies for dependency injection."""
from functools import lru_cache

from app.config import Settings, settings
from app.database.session import get_session
from app.ai.groq_client import GroqClient
from app.rag.embeddings import EmbeddingModel
from app.rag.vector_store import VectorStore


@lru_cache()
def get_settings() -> Settings:
    """Get cached application settings."""
    return settings


async def get_db():
    """Get database session dependency."""
    async with get_session() as session:
        yield session


def get_groq_client() -> GroqClient:
    """Get Groq API client."""
    return GroqClient(api_key=settings.GROQ_API_KEY, model=settings.GROQ_MODEL)


@lru_cache(maxsize=1)
def get_embedding_model() -> EmbeddingModel:
    """Reuse the process-local embedding model across research requests."""
    return EmbeddingModel()


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    """Process-local Postgres/pgvector store sharing the cached embedding model."""
    return VectorStore(embedding_model=get_embedding_model())
