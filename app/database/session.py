"""Database session management for Supabase Postgres (asyncpg).

The schema is owned entirely by versioned SQL migrations applied in Supabase
(``supabase/migrations/0001``-``0004``). We intentionally do NOT run
``Base.metadata.create_all`` at runtime: it must never fight the migration-owned
schema (enums, pgvector, triggers, RLS). ``init_db`` only verifies connectivity.
"""
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool
from loguru import logger

from app.config import settings


def _async_url(url: str) -> str:
    """Coerce any Supabase/Postgres scheme to the asyncpg driver."""
    if url.startswith("postgresql+asyncpg://"):
        return url
    for prefix in ("postgresql://", "postgres://", "postgresql+psycopg://", "postgresql+psycopg2://"):
        if url.startswith(prefix):
            return "postgresql+asyncpg://" + url[len(prefix):]
    return url


engine = create_async_engine(
    _async_url(settings.DATABASE_URL),
    echo=settings.DEBUG,
    pool_pre_ping=True,
    # Supabase's transaction pooler (port 6543) multiplexes connections and does
    # not support asyncpg's prepared-statement cache; NullPool avoids that state.
    poolclass=NullPool,
    connect_args={"server_settings": {"search_path": "public"}},
)

async_session_factory = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def init_db() -> None:
    """Verify the Supabase Postgres connection is reachable.

    Schema creation is not our job here; it comes from ``supabase db push`` /
    the numbered migrations. A failure to connect is fatal and explicit.
    """
    from sqlalchemy import text

    async with engine.connect() as conn:
        await conn.execute(text("SELECT 1"))
    logger.info("Connected to Supabase Postgres.")


@asynccontextmanager
async def get_session() -> AsyncSession:
    """Get an async database session."""
    async with async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
