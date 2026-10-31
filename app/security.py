"""Password hashing and signed session tokens using Python's standard library."""
import base64
import hashlib
import hmac
import os
import time

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database.models import AuditEvent, User
from app.dependencies import get_db

_bearer = HTTPBearer(auto_error=False)
_ITERATIONS = 310_000


def hash_password(password: str) -> str:
    if len(password) < 12:
        raise ValueError("Password must contain at least 12 characters.")
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _ITERATIONS)
    return f"pbkdf2_sha256${_ITERATIONS}${base64.urlsafe_b64encode(salt).decode()}${base64.urlsafe_b64encode(digest).decode()}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, iterations, salt, expected = encoded.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode(), base64.urlsafe_b64decode(salt), int(iterations)
        )
        return hmac.compare_digest(base64.urlsafe_b64encode(digest).decode(), expected)
    except (ValueError, TypeError):
        return False


def _secret() -> bytes:
    if not settings.AUTH_TOKEN_SECRET or len(settings.AUTH_TOKEN_SECRET) < 32:
        raise RuntimeError("AUTH_TOKEN_SECRET must be configured with at least 32 characters.")
    return settings.AUTH_TOKEN_SECRET.encode()


def issue_token(user_id: int, lifetime_seconds: int = 28_800, token_version: int = 0) -> str:
    payload = f"{user_id}:{int(time.time()) + lifetime_seconds}:{token_version}"
    signature = hmac.new(_secret(), payload.encode(), hashlib.sha256).digest()
    return base64.urlsafe_b64encode(payload.encode()).decode().rstrip("=") + "." + base64.urlsafe_b64encode(signature).decode().rstrip("=")


def read_token(token: str) -> int | None:
    try:
        payload64, signature64 = token.split(".", 1)
        payload = base64.urlsafe_b64decode(payload64 + "=" * (-len(payload64) % 4))
        signature = base64.urlsafe_b64decode(signature64 + "=" * (-len(signature64) % 4))
        expected = hmac.new(_secret(), payload, hashlib.sha256).digest()
        user, expiry, _version = payload.decode().split(":", 2)
        if not hmac.compare_digest(signature, expected) or int(expiry) < time.time():
            return None
        return int(user)
    except (ValueError, UnicodeDecodeError, RuntimeError):
        return None


def read_token_version(token: str) -> int | None:
    if read_token(token) is None:
        return None
    try:
        payload64 = token.split(".", 1)[0]
        payload = base64.urlsafe_b64decode(payload64 + "=" * (-len(payload64) % 4))
        return int(payload.decode().split(":", 2)[2])
    except (ValueError, UnicodeDecodeError):
        return None


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    db: AsyncSession = Depends(get_db),
) -> User:
    if credentials is None:
        raise HTTPException(status_code=401, detail="Authentication required.", headers={"WWW-Authenticate": "Bearer"})
    user_id = read_token(credentials.credentials)
    user = await db.get(User, user_id) if user_id else None
    if (user is None or not user.is_active or user.role not in {"admin", "editor", "viewer"}
            or user.token_version != read_token_version(credentials.credentials)):
        raise HTTPException(status_code=401, detail="Session is invalid or expired.")
    return user


async def require_admin(
    request: Request, user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db),
) -> User:
    if user.role != "admin":
        from app.observability import get_request_id
        db.add(AuditEvent(user_id=user.id, action="authorization_denied", resource_type="admin_operation", outcome="denied", request_id=get_request_id(), metadata_json={"path": request.url.path, "method": request.method}))
        await db.commit()
        raise HTTPException(status_code=403, detail="Administrator role required.")
    return user
