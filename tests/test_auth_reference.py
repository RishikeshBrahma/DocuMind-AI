"""End-to-end proof that a protected route resolves identity from the token.

A minimal FastAPI app is used so this runs without the heavy ML dependencies
that the full application import would pull in.
"""
import time

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes import auth as auth_routes
from app.config import settings

SECRET = "auth-reference-secret-0123456789-32byte"


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(settings, "SUPABASE_JWT_SECRET", SECRET, raising=False)
    monkeypatch.setattr(settings, "SUPABASE_JWT_JWKS_URL", "", raising=False)
    monkeypatch.setattr(settings, "SUPABASE_JWT_AUDIENCE", "authenticated", raising=False)
    app = FastAPI()
    app.include_router(auth_routes.router, prefix="/api/auth")
    return TestClient(app)


def _bearer(claims: dict) -> dict:
    payload = {"aud": "authenticated", "iat": int(time.time()), "exp": int(time.time()) + 3600}
    payload.update(claims)
    return {"Authorization": f"Bearer {jwt.encode(payload, SECRET, algorithm='HS256')}"}


def test_protected_route_requires_token(client):
    assert client.get("/api/auth/me").status_code == 401


def test_protected_route_returns_only_verified_identity(client):
    resp = client.get("/api/auth/me", headers=_bearer({"sub": "user-abc", "email": "u@example.com"}))
    assert resp.status_code == 200
    body = resp.json()
    assert body["id"] == "user-abc"
    assert body["email"] == "u@example.com"
    assert body["is_platform_admin"] is False


def test_forged_token_is_rejected(client):
    forged = {"Authorization": "Bearer not.a.real.token"}
    assert client.get("/api/auth/me", headers=forged).status_code == 401
