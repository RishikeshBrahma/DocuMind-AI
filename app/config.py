"""Application configuration and settings."""
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Groq API
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "openai/gpt-oss-120b"

    # Database. All persistence runs on Supabase Postgres (SQLite is not used).
    # Direct connection (session mode) for the ORM; the transaction pooler URL is
    # optional and used when serverless/connection pooling is preferred.
    DATABASE_URL: str = (
        "postgresql+asyncpg://postgres:CHANGE_ME@"
        "db.pzdtuzvrrgununrplgim.supabase.co:5432/postgres?ssl=require"
    )
    DATABASE_POOL_URL: str = ""

    # Supabase (auth token verification + storage signing). Secrets stay server-side only.
    SUPABASE_URL: str = ""
    SUPABASE_ANON_KEY: str = ""
    SUPABASE_SERVICE_ROLE_KEY: str = ""
    # Legacy HS256 signing secret used by Supabase JWTs. Preferred path is SUPABASE_JWT_JWKS_URL.
    SUPABASE_JWT_SECRET: str = ""
    # Preferred verification: fetch Supabase's public JWKS and validate RS256 tokens.
    SUPABASE_JWT_JWKS_URL: str = ""
    SUPABASE_JWT_AUDIENCE: str = "authenticated"
    SUPABASE_STORAGE_BUCKET: str = "documents"

    # Frontend origin(s) for narrow CORS. Comma-separated list.
    FRONTEND_ORIGIN: str = "http://localhost:3000"

    # Embedding Model
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION: int = 384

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

# Guard: the backend must never run on SQLite. Fail fast with an actionable message
# instead of silently creating a local file database.
if settings.DATABASE_URL.startswith("sqlite") or (settings.DATABASE_POOL_URL.startswith("sqlite")):
    raise RuntimeError(
        "DATABASE_URL points at SQLite. DocuMind-AI now requires Supabase Postgres "
        "(postgresql+asyncpg://...). Update .env DATABASE_URL."
    )
