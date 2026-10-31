"""Authorization coverage for the Supabase/workspace access helpers and the
extraction/review/validation routes that depend on them.

Identity is a verified ``CurrentUser``; there are no local users, roles or
passwords. Pure unit tests use small fakes; the edit-rights test against real
``workspace_members`` rows needs a migrated Postgres (``TEST_DATABASE_URL``) and
is skipped otherwise. Repository-level owner/workspace filtering is covered in
``test_workspace_scope.py`` and route tenant isolation in
``test_extraction_provenance.py``.
"""
import asyncio
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from app.api import access
from app.api.routes import extraction as extraction_routes
from app.api.routes import review as review_routes
from app.core.security import CurrentUser, get_current_user
from app.database.models import AuditEvent, Document
from app.dependencies import get_db


def _user(user_id: str | None = None, email: str | None = "caller@example.test") -> CurrentUser:
    return CurrentUser(id=user_id or str(uuid4()), email=email, role=None, claims={})


class _Result:
    def __init__(self, row):
        self._row = row

    def first(self):
        return self._row


class FakeSession:
    """Records added objects; answers the workspace-role lookup with ``role``."""

    def __init__(self, role: str | None = None, objects: dict | None = None):
        self.role = role
        self.objects = objects or {}
        self.added = []
        self.commits = 0
        self.get_calls = 0

    async def execute(self, *_args, **_kwargs):
        return _Result((self.role,) if self.role else None)

    async def get(self, _model, key):
        self.get_calls += 1
        return self.objects.get(key)

    def add(self, item):
        self.added.append(item)

    async def commit(self):
        self.commits += 1


def _document(owner_id: str | None = None):
    return SimpleNamespace(id=str(uuid4()), owner_id=owner_id or str(uuid4()), workspace_id=str(uuid4()))


# ---------------------------------------------------------------------------
# can_edit_document / require_editable_document
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("role,expected", [
    ("owner", True), ("admin", True), ("editor", True),
    ("reviewer", False), ("viewer", False), (None, False),
])
def test_workspace_role_decides_edit_rights_for_non_owners(role, expected):
    assert asyncio.run(access.can_edit_document(FakeSession(role), _document(), _user())) is expected


def test_owner_can_edit_without_membership_lookup():
    user = _user()
    assert asyncio.run(access.can_edit_document(FakeSession(None), _document(owner_id=user.id), user)) is True


def test_platform_admin_gets_no_data_bypass():
    admin = CurrentUser(id=str(uuid4()), email=None, role=None,
                        claims={"app_metadata": {"platform_role": "superadmin"}})
    assert admin.is_platform_admin
    assert asyncio.run(access.can_edit_document(FakeSession(None), _document(), admin)) is False


def test_read_only_member_gets_403_and_denial_is_audited(monkeypatch):
    document = _document()
    user = _user()

    async def visible(*_args):
        return document

    monkeypatch.setattr(access, "require_accessible_document", visible)
    db = FakeSession("viewer")
    with pytest.raises(HTTPException) as exc:
        asyncio.run(access.require_editable_document(document.id, db, user))
    assert exc.value.status_code == 403
    [event] = db.added
    assert isinstance(event, AuditEvent)
    assert (event.user_id, event.action, event.outcome) == (user.id, "authorization_denied", "denied")
    assert event.resource_id == document.id
    assert db.commits == 1


def test_editor_member_passes_require_editable_document(monkeypatch):
    document = _document()

    async def visible(*_args):
        return document

    monkeypatch.setattr(access, "require_accessible_document", visible)
    db = FakeSession("editor")
    assert asyncio.run(access.require_editable_document(document.id, db, _user())) is document
    assert db.added == []


# ---------------------------------------------------------------------------
# require_document_scope (multi-document requests)
# ---------------------------------------------------------------------------

def test_document_scope_allows_only_accessible_ids(monkeypatch):
    allowed = [str(uuid4()), str(uuid4())]

    async def accessible(_db, _user):
        return allowed

    monkeypatch.setattr(access, "accessible_document_ids", accessible)
    db = FakeSession()
    assert asyncio.run(access.require_document_scope(db, reversed(allowed), _user(), action="compare")) == sorted(allowed)
    assert db.added == []

    foreign = str(uuid4())
    with pytest.raises(HTTPException) as exc:
        asyncio.run(access.require_document_scope(db, [allowed[0], foreign], _user(), action="compare"))
    assert exc.value.status_code == 404
    [event] = db.added
    assert event.resource_id == foreign
    assert event.metadata_json == {"operation": "compare"}


# ---------------------------------------------------------------------------
# Extraction templates: owner-scoped, system templates readable by everyone
# ---------------------------------------------------------------------------

def test_template_visibility_is_owner_scoped():
    owner = _user()
    own_id, foreign_id, system_id = str(uuid4()), str(uuid4()), str(uuid4())
    db = FakeSession(objects={
        own_id: SimpleNamespace(id=own_id, owner_id=owner.id, is_system=False),
        foreign_id: SimpleNamespace(id=foreign_id, owner_id=str(uuid4()), is_system=False),
        system_id: SimpleNamespace(id=system_id, owner_id=None, is_system=True),
    })
    assert asyncio.run(extraction_routes._visible_template(db, own_id, owner)).id == own_id
    assert asyncio.run(extraction_routes._visible_template(db, system_id, owner)).id == system_id
    for missing in (foreign_id, str(uuid4())):
        with pytest.raises(HTTPException) as exc:
            asyncio.run(extraction_routes._visible_template(db, missing, owner))
        assert exc.value.status_code == 404
    with pytest.raises(HTTPException) as exc:
        asyncio.run(extraction_routes._owned_template(db, system_id, owner))
    assert exc.value.status_code == 409

    calls = db.get_calls
    with pytest.raises(HTTPException):
        asyncio.run(extraction_routes._visible_template(db, "1 or 1=1", owner))
    assert db.get_calls == calls  # malformed ids never reach the database


# ---------------------------------------------------------------------------
# Review routes: edit rights required, reviewer identity from the token only
# ---------------------------------------------------------------------------

@pytest.fixture
def review_api(monkeypatch):
    user = _user(email="reviewer@example.test")
    document = _document()
    db = FakeSession()
    calls = []

    class FakeReviewService:
        def __init__(self, _db):
            pass

        async def approve(self, document_id, reviewer):
            calls.append(("approve", document_id, reviewer))
            return {"status": "approved", "document_id": document_id}

        async def reject(self, document_id, reason="", reviewer=""):
            calls.append(("reject", document_id, reviewer))
            return {"status": "rejected", "document_id": document_id, "reason": reason}

        async def edit(self, document_id, edits, reviewer):
            calls.append(("edit", document_id, reviewer))
            return {"status": "edited", "document_id": document_id}

        async def get_review_data(self, document_id):
            return {"document_id": document_id}

        async def get_audit_trail(self, document_id):
            return []

    monkeypatch.setattr(review_routes, "ReviewService", FakeReviewService)

    async def override_db():
        yield db

    app = FastAPI()
    app.include_router(review_routes.router, prefix="/review")
    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_current_user] = lambda: user
    app.dependency_overrides[access.require_accessible_document] = lambda: document
    app.dependency_overrides[access.require_editable_document] = lambda: document
    with TestClient(app) as client:
        yield SimpleNamespace(client=client, app=app, user=user, document=document, db=db, calls=calls)


def test_review_actions_record_verified_reviewer_and_audit_event(review_api):
    doc_id = review_api.document.id
    response = review_api.client.post(f"/review/{doc_id}/approve", params={"reviewer": "spoofed"})
    assert response.status_code == 200
    assert review_api.calls == [("approve", doc_id, "reviewer@example.test")]
    [event] = review_api.db.added
    assert (event.user_id, event.action, event.resource_id) == (review_api.user.id, "extraction_approved", doc_id)

    assert review_api.client.post(f"/review/{doc_id}/reject", params={"reason": "x"}).status_code == 200
    assert review_api.client.put(f"/review/{doc_id}/edit", json={"title": "New"}).status_code == 200
    assert [call[0] for call in review_api.calls] == ["approve", "reject", "edit"]
    assert review_api.db.added[-1].metadata_json == {"field_names": ["title"]}


def test_review_mutations_and_audit_trail_require_edit_rights(review_api):
    def forbidden():
        raise HTTPException(status_code=403, detail="Editor access to this document is required.")

    review_api.app.dependency_overrides[access.require_editable_document] = forbidden
    doc_id = review_api.document.id
    assert review_api.client.get(f"/review/{doc_id}").status_code == 200  # read stays open to viewers
    assert review_api.client.post(f"/review/{doc_id}/approve").status_code == 403
    assert review_api.client.post(f"/review/{doc_id}/reject").status_code == 403
    assert review_api.client.put(f"/review/{doc_id}/edit", json={"title": "x"}).status_code == 403
    assert review_api.client.get(f"/review/{doc_id}/audit").status_code == 403
    assert review_api.calls == []


def test_reviewer_falls_back_to_user_id_without_email(review_api):
    review_api.app.dependency_overrides[get_current_user] = lambda: _user(review_api.user.id, email=None)
    assert review_api.client.post(f"/review/{review_api.document.id}/approve").status_code == 200
    assert review_api.calls[-1][2] == review_api.user.id


# ---------------------------------------------------------------------------
# Postgres-backed: real workspace_members roles (skipped without TEST_DATABASE_URL)
# ---------------------------------------------------------------------------

def test_shared_viewer_can_read_but_not_edit_and_revocation_takes_effect(session_factory, make_tenant, add_member):
    owner = asyncio.run(make_tenant("team"))
    viewer = asyncio.run(make_tenant("personal"))
    editor = asyncio.run(make_tenant("personal"))
    asyncio.run(add_member(owner["workspace_id"], viewer["user_id"], "viewer"))
    asyncio.run(add_member(owner["workspace_id"], editor["user_id"], "editor"))

    async def exercise():
        from sqlalchemy import text

        async with session_factory() as db:
            document = Document(filename="shared.pdf", title="shared.pdf", status="completed",
                                workspace_id=owner["workspace_id"], owner_id=owner["user_id"])
            db.add(document)
            await db.commit()
            viewer_user = _user(viewer["user_id"])
            editor_user = _user(editor["user_id"])

            assert (await access.require_accessible_document(document.id, db, viewer_user)).id == document.id
            with pytest.raises(HTTPException) as exc:
                await access.require_editable_document(document.id, db, viewer_user)
            assert exc.value.status_code == 403
            assert (await access.require_editable_document(document.id, db, editor_user)).id == document.id
            assert document.id in await access.accessible_document_ids(db, viewer_user)

            await db.execute(text("delete from public.workspace_members where user_id = :uid "
                                  "and workspace_id = :wid"),
                             {"uid": viewer["user_id"], "wid": owner["workspace_id"]})
            await db.commit()
            with pytest.raises(HTTPException) as exc:
                await access.require_accessible_document(document.id, db, viewer_user)
            assert exc.value.status_code == 404
            assert document.id not in await access.accessible_document_ids(db, viewer_user)

    asyncio.run(exercise())
