"""Shared pytest fixtures for the Supabase Postgres backend.

All persistence now runs on Supabase Postgres (there is no SQLite path). The ORM
models reference tables and native enum types owned by the versioned migrations
in ``supabase/migrations`` (0001-0006), including foreign keys to ``profiles``
(which in turn references ``auth.users``) and a pgvector ``vector`` column. That
means the schema must already exist before tests run; the backend never calls
``create_all`` against Postgres.

Point ``TEST_DATABASE_URL`` at a Postgres database that has those migrations
applied to run the DB-backed tests::

    export TEST_DATABASE_URL="postgresql+asyncpg://postgres:postgres@127.0.0.1:5433/postgres"

When it is unset, every DB-backed fixture calls :func:`pytest.skip`, so the pure
unit tests still run in any environment.
"""
from __future__ import annotations

import asyncio
import os
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool


def _test_database_url() -> str | None:
    url = os.environ.get("TEST_DATABASE_URL", "").strip()
    if not url or url.startswith("sqlite"):
        return None
    if url.startswith("postgres://") or url.startswith("postgresql://"):
        if not url.startswith("postgresql+asyncpg://"):
            url = "postgresql+asyncpg://" + url.split("://", 1)[1]
    return url


def _run(coro):
    return asyncio.run(coro)


@pytest.fixture(scope="session")
def test_database_url() -> str:
    url = _test_database_url()
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set; Postgres-backed tests are skipped.")
    return url


@pytest.fixture
def session_factory(test_database_url):
    """A per-test async session factory against the migrated Postgres test DB.

    Tables are truncated after each test for isolation; the schema itself comes
    from the migrations and is never created here.
    """
    engine = create_async_engine(test_database_url, poolclass=NullPool)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield factory
    _run(_truncate(engine))
    _run(engine.dispose())


async def _truncate(engine):
    tables = (
        "research_job_events", "research_jobs", "answer_feedback", "chat_message_sources",
        "chat_messages", "chat_sessions", "comparison_history", "extraction_templates",
        "audit_events",
        "document_chunks", "document_pages", "extractions",
        "extraction_audit_logs", "index_build_jobs", "documents",
        "workspace_members", "workspaces",
    )
    async with engine.begin() as conn:
        for table in tables:
            await conn.execute(text(f"truncate table public.{table} restart identity cascade"))


async def _ensure_auth_user(conn, user_id: str, email: str) -> None:
    """Create the ``auth.users`` + ``profiles`` rows a tenant needs (Supabase)."""
    await conn.execute(
        text("""
            insert into auth.users (id, instance_id, aud, role, email)
            values (:id, '00000000-0000-0000-0000-000000000000', 'authenticated',
                   'authenticated', :email)
            on conflict (id) do nothing
        """),
        {"id": user_id, "email": email},
    )
    await conn.execute(
        text("""
            insert into public.profiles (id, email)
            values (:id, :email)
            on conflict (id) do nothing
        """),
        {"id": user_id, "email": email},
    )


@pytest.fixture
def make_tenant(session_factory):
    """Return an async callable that provisions a user with a workspace.

    ``make_tenant(kind="personal")`` -> dict with ``user_id`` and ``workspace_id``
    already linked through ``workspace_members`` (role owner). Additional members
    can be attached via the returned factory's ``add_member`` coroutine.
    """
    created_users: list[str] = []

    async def _make(kind: str = "team") -> dict:
        user_id = str(uuid4())
        email = f"user-{user_id[:8]}@example.test"
        created_users.append(user_id)
        async with session_factory() as db:
            await _ensure_auth_user(db, user_id, email)
            result = await db.execute(
                text("insert into public.workspaces (name, kind, owner_id) "
                     "values (:name, :kind::workspace_kind, :owner) returning id"),
                {"name": f"{kind}-{user_id[:8]}", "kind": kind, "owner": user_id},
            )
            workspace_id = str(result.scalar_one())
            await db.execute(
                text("insert into public.workspace_members (workspace_id, user_id, role) "
                     "values (:ws, :user, 'owner')"),
                {"ws": workspace_id, "user": user_id},
            )
            await db.commit()
        return {"user_id": user_id, "workspace_id": workspace_id}

    return _make


@pytest.fixture
def add_member(session_factory):
    """Attach an existing user to an existing workspace (member only)."""
    async def _add(workspace_id: str, user_id: str, role: str = "editor") -> None:
        async with session_factory() as db:
            await db.execute(
                text("insert into public.workspace_members (workspace_id, user_id, role) "
                     "values (:ws, :user, :role::workspace_role) "
                     "on conflict (workspace_id, user_id) do nothing"),
                {"ws": workspace_id, "user": user_id, "role": role},
            )
            await db.commit()
    return _add
