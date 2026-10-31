"""Verify the Supabase Postgres connection.

Schema is owned by the versioned SQL migrations in ``supabase/migrations``
(0001-0006); apply them with ``supabase db push`` (or the dashboard SQL editor).
This script only checks that the configured ``DATABASE_URL`` reaches Postgres and
that pgvector is available.
"""
import asyncio
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database.session import async_session_factory, init_db
from sqlalchemy import text


async def main():
    """Run the connection and pgvector readiness check."""
    print("Checking the Supabase Postgres connection...")
    await init_db()
    async with async_session_factory() as session:
        result = await session.execute(text(
            "select count(*) from pg_extension where extname = 'vector'"
        ))
        installed = int(result.scalar_one())
    if not installed:
        print("WARNING: the 'vector' extension is not installed; run "
              "create extension if not exists vector (see migration 0001).")
    else:
        print("Connection OK and pgvector extension is installed.")


if __name__ == "__main__":
    asyncio.run(main())
