"""SQLite-backed login throttling shared by API worker processes."""
import hashlib
import hmac
import time

from sqlalchemy import case, delete, select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from app.config import settings
from app.database.models import AuditEvent, LoginRateLimit
from app.observability import get_request_id

WINDOW_SECONDS = 300
ACCOUNT_LIMIT = 10
IP_LIMIT = 30


def _opaque_key(kind: str, value: str) -> str:
    key = settings.AUTH_TOKEN_SECRET.encode("utf-8")
    return hmac.new(key, f"login-rate:{kind}:{value}".encode("utf-8"), hashlib.sha256).hexdigest()


async def is_login_limited(db, email: str, client_ip: str) -> tuple[bool, str | None]:
    now = int(time.time())
    for kind, raw, limit in (("account", email.strip().lower(), ACCOUNT_LIMIT), ("ip", client_ip, IP_LIMIT)):
        key_hash = _opaque_key(kind, raw)
        row = await db.scalar(select(LoginRateLimit).where(
            LoginRateLimit.key_type == kind, LoginRateLimit.key_hash == key_hash,
        ))
        if row and now - row.window_started_at < WINDOW_SECONDS and row.attempt_count >= limit:
            return True, kind
    return False, None


async def record_login_failure(db, email: str, client_ip: str) -> None:
    now = int(time.time())
    # Bound storage growth from requests using many synthetic account names/IPs.
    await db.execute(delete(LoginRateLimit).where(
        LoginRateLimit.window_started_at < now - (WINDOW_SECONDS * 2),
    ))
    for kind, raw in (("account", email.strip().lower()), ("ip", client_ip)):
        key_hash = _opaque_key(kind, raw)
        expired = now - LoginRateLimit.window_started_at >= WINDOW_SECONDS
        statement = sqlite_insert(LoginRateLimit).values(
            key_type=kind, key_hash=key_hash, window_started_at=now, attempt_count=1,
        ).on_conflict_do_update(
            index_elements=[LoginRateLimit.key_type, LoginRateLimit.key_hash],
            set_={
                "window_started_at": case((expired, now), else_=LoginRateLimit.window_started_at),
                "attempt_count": case((expired, 1), else_=LoginRateLimit.attempt_count + 1),
            },
        )
        await db.execute(statement)
    db.add(AuditEvent(action="login", outcome="denied", request_id=get_request_id(),
                      metadata_json={"reason": "invalid_credentials"}))
    await db.commit()


async def clear_account_failures(db, email: str) -> None:
    await db.execute(delete(LoginRateLimit).where(
        LoginRateLimit.key_type == "account",
        LoginRateLimit.key_hash == _opaque_key("account", email.strip().lower()),
    ))
