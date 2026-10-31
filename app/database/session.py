"""Database session management."""
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
import json
import sqlite3
from urllib.parse import urlparse
from sqlalchemy import event

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from loguru import logger

from app.config import settings
from app.database.models import Base

engine = create_async_engine(
    settings.DATABASE_URL,
    # SQL echo logs bind parameters, which may include user questions and answers.
    echo=False,
)


if settings.DATABASE_URL.startswith("sqlite"):
    @event.listens_for(engine.sync_engine, "connect")
    def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

async_session_factory = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def init_db() -> None:
    """Back up existing SQLite data, apply additive migrations, and create tables."""
    database_url = settings.DATABASE_URL
    sqlite_path = None
    if database_url.startswith("sqlite"):
        parsed = urlparse(database_url.replace("sqlite+aiosqlite", "sqlite", 1))
        raw_path = parsed.path
        if raw_path and raw_path != "/:memory:":
            sqlite_path = Path(raw_path.lstrip("/")) if not raw_path.startswith("//") else Path(raw_path[1:])
            if not sqlite_path.is_absolute():
                sqlite_path = (Path.cwd() / sqlite_path).resolve()
    if sqlite_path and sqlite_path.exists():
        backup = sqlite_path.with_name(
            f"{sqlite_path.name}.pre-upgrade-{datetime.utcnow():%Y%m%d%H%M%S}.bak"
        )
        sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(sqlite_path)) as source, sqlite3.connect(str(backup)) as target:
            source.backup(target)
        logger.info("Created pre-upgrade database backup: {}", backup.name)

    async with engine.begin() as conn:
        if database_url.startswith("sqlite"):
            await conn.run_sync(_migrate_legacy_document_columns)
        await conn.run_sync(Base.metadata.create_all)
        if database_url.startswith("sqlite"):
            await conn.run_sync(_migrate_schema_v2)
            await conn.run_sync(_migrate_schema_v3)
    logger.info("Database schema initialized.")


def _migrate_legacy_document_columns(connection) -> None:
    """Apply repeatable additive schema version 1 without rewriting records."""
    from sqlalchemy import inspect

    connection.exec_driver_sql(
        "CREATE TABLE IF NOT EXISTS schema_migrations "
        "(version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
    )
    applied = connection.exec_driver_sql(
        "SELECT 1 FROM schema_migrations WHERE version = 1"
    ).first()
    if applied:
        return

    if "documents" not in inspect(connection).get_table_names():
        columns = set()
    else:
        columns = {column["name"] for column in inspect(connection).get_columns("documents")}
    document_additions = {
        "owner_id": "INTEGER", "logical_document_id": "VARCHAR(64)",
        "version_number": "INTEGER NOT NULL DEFAULT 1", "content_hash": "VARCHAR(64)",
        "is_current": "BOOLEAN NOT NULL DEFAULT 1",
    }
    for name, declaration in document_additions.items():
        if name not in columns and "documents" in inspect(connection).get_table_names():
            connection.exec_driver_sql(f"ALTER TABLE documents ADD COLUMN {name} {declaration}")
    if "documents" in inspect(connection).get_table_names():
        for index_name, column_name in (
            ("ix_documents_owner_id", "owner_id"),
            ("ix_documents_logical_document_id", "logical_document_id"),
            ("ix_documents_content_hash", "content_hash"),
        ):
            connection.exec_driver_sql(
                f"CREATE INDEX IF NOT EXISTS {index_name} ON documents ({column_name})"
            )
    for table, additions in {
        "users": {"token_version": "INTEGER NOT NULL DEFAULT 0"},
        "index_build_jobs": {
            "owner_user_id": "INTEGER", "authorized_user_ids": "JSON NOT NULL DEFAULT '[]'",
            "document_scope": "JSON NOT NULL DEFAULT '[]'",
        },
    }.items():
        if table not in inspect(connection).get_table_names():
            continue
        existing = {column["name"] for column in inspect(connection).get_columns(table)}
        for name, declaration in additions.items():
            if name not in existing:
                connection.exec_driver_sql(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}")
    connection.exec_driver_sql("INSERT OR IGNORE INTO schema_migrations (version) VALUES (1)")


def _migrate_schema_v2(connection) -> None:
    """Backfill only previously recorded valid owners into FK-backed ownership."""
    from sqlalchemy import inspect

    connection.exec_driver_sql(
        "CREATE TABLE IF NOT EXISTS schema_migrations "
        "(version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
    )
    if connection.exec_driver_sql("SELECT 1 FROM schema_migrations WHERE version = 2").first():
        return
    tables = set(inspect(connection).get_table_names())
    if "documents" not in tables or "users" not in tables or "document_ownership" not in tables:
        connection.exec_driver_sql("INSERT OR IGNORE INTO schema_migrations (version) VALUES (2)")
        return

    # Existing owner IDs are evidence only when they point to a real account.
    # Ownerless or dangling rows are left restricted to administrators.
    connection.exec_driver_sql("""
        INSERT OR IGNORE INTO document_ownership
            (document_id, owner_id, assigned_by, assignment_source, assigned_at)
        SELECT d.id, d.owner_id, NULL, 'legacy_recorded_owner_id', CURRENT_TIMESTAMP
        FROM documents AS d JOIN users AS u ON u.id = d.owner_id
        WHERE d.owner_id IS NOT NULL
    """)
    mapped = connection.exec_driver_sql(
        "SELECT COUNT(*) FROM document_ownership WHERE assignment_source = 'legacy_recorded_owner_id'"
    ).scalar_one()
    ownerless = connection.exec_driver_sql(
        "SELECT COUNT(*) FROM documents WHERE owner_id IS NULL"
    ).scalar_one()
    invalid = connection.exec_driver_sql("""
        SELECT COUNT(*) FROM documents AS d
        LEFT JOIN users AS u ON u.id = d.owner_id
        WHERE d.owner_id IS NOT NULL AND u.id IS NULL
    """).scalar_one()
    connection.exec_driver_sql("""
        UPDATE documents SET owner_id = NULL
        WHERE owner_id IS NOT NULL AND owner_id NOT IN (SELECT id FROM users)
    """)
    connection.exec_driver_sql(
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_document_logical_version "
        "ON documents (logical_document_id, version_number)"
    )
    connection.exec_driver_sql(
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_document_one_current_version "
        "ON documents (logical_document_id) WHERE is_current = 1"
    )
    # The unique active-job index makes enqueue coalescing safe across processes.
    connection.exec_driver_sql(
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_index_job_active_catalog_hash "
        "ON index_build_jobs (catalog_hash) WHERE status IN ('pending', 'running')"
    ) if "index_build_jobs" in tables else None
    if "audit_events" in tables:
        metadata = json.dumps({"mapped_recorded_owners": int(mapped), "ownerless_documents": int(ownerless),
                               "cleared_invalid_owner_references": int(invalid)}, separators=(",", ":"))
        connection.exec_driver_sql("""
            INSERT INTO audit_events
                (user_id, action, resource_type, resource_id, outcome, metadata_json, created_at)
            VALUES (NULL, 'legacy_ownership_migrated', 'migration', 'documents', 'success',
                    ?, CURRENT_TIMESTAMP)
        """, (metadata,))
    foreign_key_violations = connection.exec_driver_sql("PRAGMA foreign_key_check").fetchall()
    if foreign_key_violations:
        raise RuntimeError(
            f"SQLite foreign_key_check found {len(foreign_key_violations)} violations; "
            "schema version 2 was rolled back."
        )
    connection.exec_driver_sql("INSERT OR IGNORE INTO schema_migrations (version) VALUES (2)")


def _migrate_schema_v3(connection) -> None:
    """Add immutable extraction-template snapshots without rewriting old results."""
    from sqlalchemy import inspect

    connection.exec_driver_sql(
        "CREATE TABLE IF NOT EXISTS schema_migrations "
        "(version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
    )
    if connection.exec_driver_sql("SELECT 1 FROM schema_migrations WHERE version = 3").first():
        return
    tables = set(inspect(connection).get_table_names())
    if "extractions" in tables:
        columns = {column["name"] for column in inspect(connection).get_columns("extractions")}
        for name, declaration in {
            "template_id": "INTEGER",
            "template_version": "INTEGER",
            "template_snapshot": "JSON",
        }.items():
            if name not in columns:
                connection.exec_driver_sql(f"ALTER TABLE extractions ADD COLUMN {name} {declaration}")
        connection.exec_driver_sql(
            "CREATE INDEX IF NOT EXISTS ix_extractions_template_id ON extractions (template_id)"
        )
    connection.exec_driver_sql("INSERT OR IGNORE INTO schema_migrations (version) VALUES (3)")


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
