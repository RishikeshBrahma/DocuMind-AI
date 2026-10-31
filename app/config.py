"""Application configuration and settings."""
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Groq API
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "openai/gpt-oss-120b"

    # Database
    DATABASE_URL: str = "sqlite+aiosqlite:///./data/documind.db"

    # Embedding Model
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # Paths
    UPLOAD_DIR: Path = Path("data/uploads")
    PROCESSED_DIR: Path = Path("data/processed")
    VECTOR_INDEX_DIR: Path = Path("data/vector_index")
    EXPORT_DIR: Path = Path("data/exports")

    # Server
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_WORKERS: int = 1
    DEBUG: bool = True
    ENVIRONMENT: str = "development"
    AUTH_ENABLED: bool = False
    AUTH_TOKEN_SECRET: str = ""
    CORS_ALLOWED_ORIGINS: str = "http://localhost:8501,http://127.0.0.1:8501"
    MAX_UPLOAD_SIZE_MB: int = 50
    # Preserve the repository's already-shipped dense+lexical fusion default;
    # set false to reproduce dense-only retrieval for evaluation.
    HYBRID_SEARCH_ENABLED: bool = True
    RERANKER_ENABLED: bool = False
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    RETRIEVAL_CANDIDATE_COUNT: int = Field(default=20, ge=5, le=200)
    RETRIEVAL_FINAL_CONTEXT_COUNT: int = Field(default=5, ge=1, le=20)
    STREAMING_ENABLED: bool = False
    MULTI_DOCUMENT_REASONING_ENABLED: bool = False

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
