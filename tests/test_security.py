"""Focused offline checks for local credential handling."""
import pytest
from types import SimpleNamespace
from sqlalchemy import create_engine, inspect, text, event

from app.config import settings
from app.security import hash_password, issue_token, read_token, read_token_version, verify_password
from app.database.models import Base
from app.database.session import _migrate_legacy_document_columns, _migrate_schema_v2
from app.main import _validate_security_config


def test_password_hash_is_salted_and_verifiable():
    first = hash_password("correct-horse-battery-staple")
    second = hash_password("correct-horse-battery-staple")
    assert first != second
    assert verify_password("correct-horse-battery-staple", first)
    assert not verify_password("wrong-password", first)


def test_password_requires_reasonable_length():
    with pytest.raises(ValueError):
        hash_password("short")


def test_signed_token_expiry_and_tampering(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_TOKEN_SECRET", "a" * 48)
    token = issue_token(17, lifetime_seconds=30)
    assert read_token(token) == 17
    assert read_token_version(token) == 0
    assert read_token_version(issue_token(17, token_version=3)) == 3
    assert read_token(token + "x") is None
    monkeypatch.setattr("app.security.time.time", lambda: 10**12)
    assert read_token(token) is None


def test_additive_schema_migration_is_repeatable_and_preserves_rows(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'legacy.sqlite'}")
    with engine.begin() as connection:
        connection.exec_driver_sql("""
            CREATE TABLE documents (
                id INTEGER PRIMARY KEY, filename VARCHAR(255) NOT NULL, file_path VARCHAR(500) NOT NULL,
                file_size INTEGER, status VARCHAR(50), progress FLOAT, processed_text TEXT,
                page_count INTEGER, metadata_json JSON, created_at DATETIME, updated_at DATETIME
            )
        """)
        connection.exec_driver_sql("""
            CREATE TABLE users (
                id INTEGER PRIMARY KEY, email VARCHAR(320) NOT NULL, password_hash VARCHAR(256) NOT NULL,
                role VARCHAR(20) NOT NULL, is_active BOOLEAN NOT NULL, created_at DATETIME NOT NULL
            )
        """)
        connection.exec_driver_sql("""
            CREATE TABLE index_build_jobs (
                id VARCHAR(32) PRIMARY KEY, catalog_hash VARCHAR(64) NOT NULL, status VARCHAR(20) NOT NULL,
                created_at DATETIME NOT NULL, started_at DATETIME, finished_at DATETIME,
                document_count INTEGER, chunk_count INTEGER, error_type VARCHAR(100)
            )
        """)
        connection.exec_driver_sql("INSERT INTO documents (id, filename, file_path, file_size, status) VALUES (77, 'kept.pdf', '/safe/kept.pdf', 12, 'completed')")
        connection.exec_driver_sql("INSERT INTO index_build_jobs (id, catalog_hash, status, created_at) VALUES ('job77', 'abc', 'completed', CURRENT_TIMESTAMP)")
    with engine.begin() as connection:
        _migrate_legacy_document_columns(connection)
    with engine.begin() as connection:
        _migrate_legacy_document_columns(connection)
        Base.metadata.create_all(connection)
        _migrate_schema_v2(connection)
        from app.database.session import _migrate_schema_v3
        _migrate_schema_v3(connection)
    with engine.connect() as connection:
        document = connection.execute(text("SELECT id, filename, file_path, owner_id, version_number, is_current FROM documents WHERE id=77")).one()
        job = connection.execute(text("SELECT id, owner_user_id, authorized_user_ids, document_scope FROM index_build_jobs WHERE id='job77'")).one()
        assert document == (77, "kept.pdf", "/safe/kept.pdf", None, 1, 1)
        assert job[0] == "job77"
        assert inspect(connection).get_columns("documents")
        assert {item["name"] for item in inspect(connection).get_indexes("documents")} >= {"ix_documents_owner_id", "ix_documents_content_hash"}
        assert any(fk["constrained_columns"] == ["owner_id"] for fk in inspect(connection).get_foreign_keys("conversations"))
        assert {fk["referred_table"] for fk in inspect(connection).get_foreign_keys("document_ownership")} == {"documents", "users"}
        assert connection.execute(text("SELECT version FROM schema_migrations ORDER BY version")).scalars().all() == [1, 2, 3]
    engine.dispose()


def test_legacy_ownership_backfill_never_guesses_and_enforces_foreign_keys(tmp_path):
    from sqlalchemy.exc import IntegrityError

    engine = create_engine(f"sqlite:///{tmp_path / 'owners.sqlite'}")
    @event.listens_for(engine, "connect")
    def enable_fks(dbapi_connection, _):
        dbapi_connection.execute("PRAGMA foreign_keys=ON")
    with engine.begin() as connection:
        connection.exec_driver_sql("""CREATE TABLE users (
            id INTEGER PRIMARY KEY, email VARCHAR(320) NOT NULL, password_hash VARCHAR(256) NOT NULL,
            role VARCHAR(20) NOT NULL, is_active BOOLEAN NOT NULL, created_at DATETIME NOT NULL)""")
        connection.exec_driver_sql("""CREATE TABLE documents (
            id INTEGER PRIMARY KEY, filename VARCHAR(255) NOT NULL, file_path VARCHAR(500) NOT NULL,
            file_size INTEGER, status VARCHAR(50), progress FLOAT, processed_text TEXT,
            page_count INTEGER, metadata_json JSON, created_at DATETIME, updated_at DATETIME)""")
        connection.exec_driver_sql("INSERT INTO users VALUES (3, 'owner@example.test', 'synthetic', 'editor', 1, CURRENT_TIMESTAMP)")
        connection.exec_driver_sql("INSERT INTO documents (id, filename, file_path) VALUES (77, 'unknown.pdf', '/synthetic/77.pdf')")
        connection.exec_driver_sql("INSERT INTO documents (id, filename, file_path) VALUES (78, 'recorded.pdf', '/synthetic/78.pdf')")
        connection.exec_driver_sql("INSERT INTO documents (id, filename, file_path) VALUES (79, 'dangling.pdf', '/synthetic/79.pdf')")
    with engine.begin() as connection:
        _migrate_legacy_document_columns(connection)
        connection.exec_driver_sql("UPDATE documents SET owner_id=3 WHERE id=78")
        connection.exec_driver_sql("UPDATE documents SET owner_id=999 WHERE id=79")
        Base.metadata.create_all(connection)
        _migrate_schema_v2(connection)
        _migrate_schema_v2(connection)
    with engine.connect() as connection:
        assert connection.execute(text("SELECT id FROM documents ORDER BY id")).scalars().all() == [77, 78, 79]
        assert connection.execute(text("SELECT document_id, owner_id FROM document_ownership")).all() == [(78, 3)]
        assert connection.execute(text("SELECT owner_id FROM documents WHERE id=79")).scalar_one() is None
        assert connection.execute(text("PRAGMA foreign_key_check")).all() == []
        assert connection.execute(text("SELECT action FROM audit_events WHERE action='legacy_ownership_migrated'")).scalar_one() == "legacy_ownership_migrated"
        connection.exec_driver_sql("PRAGMA foreign_keys=ON")
        with pytest.raises(IntegrityError):
            with engine.begin() as tx:
                tx.execute(text("INSERT INTO document_ownership (document_id, owner_id, assignment_source, assigned_at) VALUES (77, 999, 'test', CURRENT_TIMESTAMP)"))
    engine.dispose()


def test_production_configuration_fails_closed_and_requires_narrow_origins():
    dev = SimpleNamespace(ENVIRONMENT="development", AUTH_ENABLED=False, AUTH_TOKEN_SECRET="", DEBUG=True,
                          CORS_ALLOWED_ORIGINS="*")
    _validate_security_config(dev)
    with pytest.raises(RuntimeError, match="AUTH_ENABLED=true"):
        _validate_security_config(SimpleNamespace(
            ENVIRONMENT="production", AUTH_ENABLED=False, AUTH_TOKEN_SECRET="", DEBUG=False,
            CORS_ALLOWED_ORIGINS="https://documind.example",
        ))
    with pytest.raises(RuntimeError, match="wildcard"):
        _validate_security_config(SimpleNamespace(
            ENVIRONMENT="production", AUTH_ENABLED=True, AUTH_TOKEN_SECRET="s" * 48, DEBUG=False,
            CORS_ALLOWED_ORIGINS="*",
        ))
    _validate_security_config(SimpleNamespace(
        ENVIRONMENT="production", AUTH_ENABLED=True, AUTH_TOKEN_SECRET="s" * 48, DEBUG=False,
        CORS_ALLOWED_ORIGINS="https://documind.example",
    ))
    with pytest.raises(RuntimeError, match="exactly one API worker"):
        _validate_security_config(SimpleNamespace(
            ENVIRONMENT="production", AUTH_ENABLED=True, AUTH_TOKEN_SECRET="s" * 48,
            DEBUG=False, CORS_ALLOWED_ORIGINS="https://documind.example", API_WORKERS=2,
        ))


@pytest.mark.asyncio
async def test_login_rate_limits_are_durable_across_database_sessions(tmp_path, monkeypatch):
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from app.rate_limit import ACCOUNT_LIMIT, clear_account_failures, is_login_limited, record_login_failure

    monkeypatch.setattr(settings, "AUTH_TOKEN_SECRET", "rate-limit-test-secret-" * 3)
    database = tmp_path / "rate-limits.sqlite"
    engine = create_async_engine(f"sqlite+aiosqlite:///{database}")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as db:
        for _ in range(ACCOUNT_LIMIT):
            await record_login_failure(db, " USER@example.test ", "192.0.2.25")
        limited, scope = await is_login_limited(db, "user@example.test", "192.0.2.25")
        assert limited and scope == "account"
    await engine.dispose()

    # A new engine/session simulates an application restart against the same DB.
    restarted = create_async_engine(f"sqlite+aiosqlite:///{database}")
    restarted_factory = async_sessionmaker(restarted, expire_on_commit=False)
    async with restarted_factory() as db:
        limited, scope = await is_login_limited(db, "user@example.test", "192.0.2.25")
        assert limited and scope == "account"
        await clear_account_failures(db, "user@example.test")
        await db.commit()
        limited, scope = await is_login_limited(db, "user@example.test", "192.0.2.25")
        assert not limited
    await restarted.dispose()


@pytest.mark.asyncio
async def test_login_ip_cooldown_expires_and_is_not_permanent(tmp_path, monkeypatch):
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    import app.rate_limit as rate_limit
    from app.rate_limit import IP_LIMIT, is_login_limited, record_login_failure

    monkeypatch.setattr(settings, "AUTH_TOKEN_SECRET", "rate-limit-test-secret-" * 3)
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'ip-rate-limits.sqlite'}")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as db:
        for n in range(IP_LIMIT):
            await record_login_failure(db, f"synthetic-{n}@example.test", "192.0.2.26")
        limited, scope = await is_login_limited(db, "new-account@example.test", "192.0.2.26")
        assert limited and scope == "ip"
        now = int(rate_limit.time.time())
        monkeypatch.setattr(rate_limit.time, "time", lambda: now + rate_limit.WINDOW_SECONDS + 1)
        limited, _ = await is_login_limited(db, "new-account@example.test", "192.0.2.26")
        assert not limited
    await engine.dispose()
