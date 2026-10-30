"""Request authentication and authorization primitives.

The FastAPI service is the AI compute layer behind the Next.js app. Supabase
issues and validates user sessions, but every protected AI request must still
carry the caller's Supabase access token so this service can independently
confirm identity and scope. Identity is derived ONLY from a verified token;
client-supplied user IDs, workspace IDs, or role fields are never trusted.
"""
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import settings

_bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class CurrentUser:
    """Authenticated caller identity resolved from a verified Supabase JWT."""

    id: str
    email: str | None
    role: str | None
    claims: dict[str, Any]
    # Workspace ids the caller belongs to. Populated ONLY from trusted, server-set
    # token metadata (``app_metadata`` or a custom access-token claim) — a raw
    # client header is never trusted for authorization. Empty means owner-only.
    workspace_ids: frozenset[str] = frozenset()

    @property
    def is_platform_admin(self) -> bool:
        """Platform superadmin status comes from a trusted app_metadata flag, never
        from user-editable profile data. Provisioning sets app_metadata.platform_role."""
        app_meta = self.claims.get("app_metadata") or {}
        return app_meta.get("platform_role") in {"superadmin", "admin"}


class TokenError(HTTPException):
    def __init__(self, detail: str):
        super().__init__(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=detail,
            headers={"WWW-Authenticate": "Bearer"},
        )


@lru_cache(maxsize=1)
def _jwks_client() -> jwt.PyJWKClient | None:
    if not settings.SUPABASE_JWT_JWKS_URL:
        return None
    # PyJWKClient caches the signing keys and refreshes on unknown kid.
    return jwt.PyJWKClient(settings.SUPABASE_JWT_JWKS_URL, cache_keys=True)


def decode_access_token(token: str) -> dict[str, Any]:
    """Verify a Supabase access token and return its claims.

    Prefers asymmetric RS256 validation against Supabase's published JWKS. Falls
    back to the legacy HS256 shared secret only when JWKS is not configured.
    """
    try:
        header = jwt.get_unverified_header(token)
    except jwt.InvalidTokenError as exc:
        raise TokenError("Malformed authentication token.") from exc
    alg = header.get("alg")

    if alg == "RS256":
        client = _jwks_client()
        if client is None:
            raise TokenError("Token verification is not configured (missing JWKS URL).")
        try:
            signing_key = client.get_signing_key_from_jwt(token)
        except Exception as exc:  # unknown kid / network problem
            raise TokenError("Unable to resolve the token signing key.") from exc
        try:
            return jwt.decode(
                token,
                signing_key.key,
                algorithms=["RS256"],
                audience=settings.SUPABASE_JWT_AUDIENCE,
                options={"require": ["exp", "iat", "aud"]},
            )
        except jwt.ExpiredSignatureError as exc:
            raise TokenError("Token has expired.") from exc
        except jwt.InvalidTokenError as exc:
            raise TokenError("Invalid authentication token.") from exc

    if alg == "HS256":
        if not settings.SUPABASE_JWT_SECRET:
            raise TokenError("Token verification is not configured (missing JWT secret).")
        try:
            return jwt.decode(
                token,
                settings.SUPABASE_JWT_SECRET,
                algorithms=["HS256"],
                audience=settings.SUPABASE_JWT_AUDIENCE,
            )
        except jwt.ExpiredSignatureError as exc:
            raise TokenError("Token has expired.") from exc
        except jwt.InvalidTokenError as exc:
            raise TokenError("Invalid authentication token.") from exc

    raise TokenError("Unsupported token algorithm.")


def _extract_workspace_ids(claims: dict[str, Any]) -> frozenset[str]:
    """Read the caller's workspace memberships from trusted token metadata only.

    Prefers ``app_metadata.workspace_ids`` (server-set) and falls back to a custom
    top-level ``workspace_ids`` access-token claim. Anything non-list is ignored so
    an unconfigured token simply yields owner-only access (fail closed).
    """
    raw = (claims.get("app_metadata") or {}).get("workspace_ids")
    if raw is None:
        raw = claims.get("workspace_ids")
    if isinstance(raw, (list, tuple, set, frozenset)):
        return frozenset(str(value) for value in raw if value)
    return frozenset()


def _credentials_from_claims(claims: dict[str, Any]) -> CurrentUser:
    sub = claims.get("sub")
    if not sub:
        raise TokenError("Token is missing a subject identifier.")
    return CurrentUser(
        id=sub,
        email=claims.get("email"),
        role=(claims.get("app_metadata") or {}).get("role") or claims.get("role"),
        claims=claims,
        workspace_ids=_extract_workspace_ids(claims),
    )


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> CurrentUser:
    """FastAPI dependency: require and resolve a valid authenticated caller."""
    if credentials is None or not credentials.credentials:
        raise TokenError("Authentication is required.")
    claims = decode_access_token(credentials.credentials)
    return _credentials_from_claims(claims)


async def require_platform_admin(user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
    """Guard platform-administrative endpoints against ordinary users and workspace admins."""
    if not user.is_platform_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Platform administrator privileges are required.",
        )
    return user
