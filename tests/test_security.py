"""Offline unit coverage for Supabase JWT verification and identity derivation.

These tests use the HS256 fallback path so they run without network access.
They assert the security-critical property: caller identity comes ONLY from a
verified token's claims, never from a client-supplied field, and forged or
expired tokens are rejected.
"""
import time

import jwt
import pytest
from fastapi import HTTPException

from app.config import settings
from app.core import security


@pytest.fixture(autouse=True)
def _hs256_secret(monkeypatch):
    monkeypatch.setattr(settings, "SUPABASE_JWT_SECRET", TEST_SECRET, raising=False)
    monkeypatch.setattr(settings, "SUPABASE_JWT_JWKS_URL", "", raising=False)
    monkeypatch.setattr(settings, "SUPABASE_JWT_AUDIENCE", "authenticated", raising=False)
    # _jwks_client is cached; ensure a clean state for each test.
    security._jwks_client.cache_clear()
    yield
    security._jwks_client.cache_clear()


TEST_SECRET = "test-signing-secret-0123456789abcdef-32bytes"


def _token(claims: dict, secret: str = TEST_SECRET) -> str:
    payload = {"aud": "authenticated", "iat": int(time.time()), "exp": int(time.time()) + 3600}
    payload.update(claims)
    return jwt.encode(payload, secret, algorithm="HS256")


def test_valid_token_derives_identity_from_subject():
    token = _token({"sub": "user-uuid-123", "email": "a@example.com", "app_metadata": {"role": "authenticated"}})
    claims = security.decode_access_token(token)
    assert claims["sub"] == "user-uuid-123"


def test_wrong_signature_is_rejected():
    token = _token({"sub": "attacker"}, secret="not-the-real-secret")
    with pytest.raises(HTTPException) as exc:
        security.decode_access_token(token)
    assert exc.value.status_code == 401


def test_expired_token_is_rejected():
    payload = {"sub": "user-uuid-123", "aud": "authenticated", "iat": int(time.time()) - 7200,
               "exp": int(time.time()) - 3600}
    token = jwt.encode(payload, TEST_SECRET, algorithm="HS256")
    with pytest.raises(HTTPException) as exc:
        security.decode_access_token(token)
    assert "expired" in exc.value.detail.lower()


def test_missing_subject_is_rejected():
    token = _token({"email": "a@example.com"})
    # decode succeeds on claims, but building a CurrentUser requires a subject.
    claims = security.decode_access_token(token)
    with pytest.raises(HTTPException):
        security._credentials_from_claims(claims)


def test_platform_admin_only_from_trusted_app_metadata():
    admin = security._credentials_from_claims(
        security.decode_access_token(_token({"sub": "u1", "app_metadata": {"platform_role": "superadmin"}}))
    )
    assert admin.is_platform_admin is True

    regular = security._credentials_from_claims(
        security.decode_access_token(_token({"sub": "u2", "app_metadata": {"platform_role": "user"}}))
    )
    assert regular.is_platform_admin is False

    # A client-supplied top-level "platform_role" must NOT grant admin.
    spoofed = security._credentials_from_claims(
        security.decode_access_token(_token({"sub": "u3", "platform_role": "superadmin"}))
    )
    assert spoofed.is_platform_admin is False


def _config(**overrides):
    from types import SimpleNamespace

    values = dict(
        ENVIRONMENT="production", API_WORKERS=1, DEBUG=False,
        SUPABASE_JWT_JWKS_URL="https://project.supabase.co/auth/v1/.well-known/jwks.json",
        SUPABASE_JWT_SECRET="", FRONTEND_ORIGIN="https://documind.example",
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_production_configuration_fails_closed_and_requires_narrow_origins():
    from app.main import _validate_security_config

    # Development tolerates debug mode, missing JWT config and wildcard origins.
    _validate_security_config(_config(ENVIRONMENT="development", DEBUG=True,
                                      SUPABASE_JWT_JWKS_URL="", FRONTEND_ORIGIN="*"))
    _validate_security_config(_config())
    _validate_security_config(_config(SUPABASE_JWT_JWKS_URL="", SUPABASE_JWT_SECRET="s" * 48))
    _validate_security_config(_config(FRONTEND_ORIGIN="http://localhost:3000"))

    with pytest.raises(RuntimeError, match="ENVIRONMENT"):
        _validate_security_config(_config(ENVIRONMENT="staging"))
    with pytest.raises(RuntimeError, match="exactly one API worker"):
        _validate_security_config(_config(API_WORKERS=2))
    with pytest.raises(RuntimeError, match="DEBUG=false"):
        _validate_security_config(_config(DEBUG=True))
    with pytest.raises(RuntimeError, match="SUPABASE_JWT"):
        _validate_security_config(_config(SUPABASE_JWT_JWKS_URL="", SUPABASE_JWT_SECRET=""))
    with pytest.raises(RuntimeError, match="wildcard"):
        _validate_security_config(_config(FRONTEND_ORIGIN="*"))
    with pytest.raises(RuntimeError, match="wildcard"):
        _validate_security_config(_config(FRONTEND_ORIGIN=" , "))
    with pytest.raises(RuntimeError, match="HTTPS"):
        _validate_security_config(_config(FRONTEND_ORIGIN="http://documind.example"))
    with pytest.raises(RuntimeError, match="HTTPS"):
        _validate_security_config(_config(FRONTEND_ORIGIN="https://documind.example/app"))
