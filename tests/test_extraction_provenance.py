"""Offline tests for structured extraction, evidence, errors, and review history.

Persistence runs on Supabase Postgres; these tests are backed by the shared
``session_factory``/``make_tenant`` fixtures in ``conftest.py`` and skip unless
``TEST_DATABASE_URL`` points at a migrated database.
"""
import asyncio
import json
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from groq import APITimeoutError, RateLimitError

from app.ai.evidence import build_provenance
from app.api.routes import extraction as extraction_routes
from app.config import settings
from app.core.security import CurrentUser, get_current_user
from app.database.models import AuditLog, Document, Extraction
from app.dependencies import get_db
from app.review.review_service import ReviewService


@pytest.fixture
def tenant(make_tenant):
    """A single owner + workspace provisioned in the migrated Postgres test DB."""
    return asyncio.run(make_tenant("personal"))


@pytest.fixture
def api_context(session_factory, tenant, monkeypatch):
    async def override_db():
        async with session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    app = FastAPI()
    app.include_router(extraction_routes.router, prefix="/api/extraction")
    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_current_user] = lambda: CurrentUser(
        id=tenant["user_id"], email="owner@example.com", role=None, claims={},
        workspace_ids=frozenset({tenant["workspace_id"]}),
    )
    monkeypatch.setattr(settings, "GROQ_API_KEY", "test-key")
    with TestClient(app) as client:
        yield client


def add_document(factory, tenant, *, status="completed", pages=None):
    async def create():
        async with factory() as session:
            document = Document(
                filename="paper.pdf", title="paper.pdf", status=status,
                workspace_id=tenant["workspace_id"], owner_id=tenant["user_id"],
                page_count=len(pages or []),
                doc_metadata={"pages": pages or [], "processing": {"status": status, "errors": []}},
            )
            session.add(document)
            await session.commit()
            return document.id
    return asyncio.run(create())


class MockGroq:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.prompt = None

    async def complete_json(self, prompt, system_prompt=""):
        self.prompt = prompt
        if self.error:
            raise self.error
        return self.response


def test_page_boundaries_evidence_and_missing_fields_are_returned(api_context, session_factory, tenant, monkeypatch):
    pages = [
        {"page_number": 1, "text": "Background and prior work."},
        {"page_number": 2, "text": "Title: Reliable Retrieval Study", "tables": [{"headers": ["DOI"], "rows": [["10.5555/123"]]}]},
    ]
    document_id = add_document(session_factory, tenant, pages=pages)
    model = MockGroq(json.dumps({
        "title": "Reliable Retrieval Study", "abstract": None, "doi": "10.5555/123",
        "_evidence": {"title": {"page_number": 99, "snippet": "Title: Reliable Retrieval Study"},
                      "doi": {"page_number": 2, "snippet": "10.5555/123"}},
    }))
    monkeypatch.setattr(extraction_routes, "get_groq_client", lambda: model)

    response = api_context.post(f"/api/extraction/{document_id}/extract", json={"schema_type": "default"})

    assert response.status_code == 200
    result = response.json()
    assert result["provenance"]["title"]["page_number"] == 2
    assert result["provenance"]["title"]["verification_status"] == "verified"
    assert result["provenance"]["title"]["source_filename"] == "paper.pdf"
    assert result["provenance"]["doi"]["verification_status"] == "verified"
    assert result["provenance"]["doi"]["page_number"] == 2
    assert result["validation"]["valid"] is True
    assert "[Page 1]" in model.prompt and "[Page 2]" in model.prompt
    assert "_evidence" not in result["extracted_data"]


def test_unverifiable_model_value_has_no_fabricated_evidence():
    document = SimpleNamespace(
        id=str(uuid4()), filename="x.pdf", doc_metadata={"pages": [
            {"page_number": 1, "text": "Source says a different value."}
        ]},
    )
    result = build_provenance({"title": "Invented claim"}, {"title": {"page_number": 1, "snippet": "Invented claim"}}, document)
    assert result["title"]["verification_status"] == "unverified"
    assert result["title"]["page_number"] is None
    assert result["title"]["evidence_snippet"] is None


def test_missing_document_returns_404(api_context):
    response = api_context.post(f"/api/extraction/{uuid4()}/extract", json={})
    assert response.status_code == 404


def test_document_owned_by_another_tenant_is_not_found(api_context, session_factory, make_tenant):
    """Tenant isolation: a caller must not reach (or even see) another owner's document."""
    other_tenant = asyncio.run(make_tenant("team"))
    other_document_id = add_document(
        session_factory, other_tenant, pages=[{"page_number": 1, "text": "Private content."}],
    )
    response = api_context.post(f"/api/extraction/{other_document_id}/extract", json={})
    assert response.status_code == 404
    results = api_context.get(f"/api/extraction/{other_document_id}/results")
    assert results.status_code == 404


@pytest.mark.parametrize("body", ["not json", "[]"])
def test_malformed_or_non_object_model_output_is_reported(api_context, session_factory, tenant, monkeypatch, body):
    document_id = add_document(session_factory, tenant, pages=[{"page_number": 1, "text": "Some content."}])
    monkeypatch.setattr(extraction_routes, "get_groq_client", lambda: MockGroq(body))
    response = api_context.post(f"/api/extraction/{document_id}/extract", json={})
    assert response.status_code == 502
    assert "malformed JSON" in response.json()["detail"]


def test_missing_required_field_remains_visible_in_validation(api_context, session_factory, tenant, monkeypatch):
    document_id = add_document(session_factory, tenant, pages=[{"page_number": 1, "text": "Only abstract content."}])
    monkeypatch.setattr(extraction_routes, "get_groq_client", lambda: MockGroq('{"abstract":"Only abstract content."}'))
    response = api_context.post(f"/api/extraction/{document_id}/extract", json={})
    assert response.status_code == 200
    assert response.json()["validation"]["valid"] is False
    assert any(issue["field"] == "title" for issue in response.json()["validation"]["errors"])
    assert response.json()["extracted_data"]["title"] is None
    assert response.json()["provenance"]["title"]["verification_status"] == "not_found"


def test_custom_extraction_template_validates_types_units_and_table_provenance(api_context, session_factory, tenant, monkeypatch):
    document_id = add_document(session_factory, tenant, pages=[{
        "page_number": 1, "text": "Quarterly operations report.",
        "table_text": "Occupancy | 80 percent | Workstations | not stated",
        "tables": [{"table_index": 2, "headers": ["Occupancy", "Workstations"],
                    "rows": [["80 percent", "not stated"]]}],
    }])
    model = MockGroq(json.dumps({
        "occupancy_rate": "eighty", "workstations": None,
        "_evidence": {"occupancy_rate": {"snippet": "80 percent | not stated"}},
    }))
    monkeypatch.setattr(extraction_routes, "get_groq_client", lambda: model)
    response = api_context.post(f"/api/extraction/{document_id}/extract", json={
        "schema_type": "custom",
        "field_specs": [
            {"name": "occupancy_rate", "data_type": "number", "unit": "percent", "required": True},
            {"name": "workstations", "data_type": "integer", "unit": "seats", "required": True},
        ],
    })
    assert response.status_code == 200, response.text
    result = response.json()
    assert "type: number; unit: percent" in model.prompt
    assert result["provenance"]["occupancy_rate"]["source_type"] == "table"
    assert result["provenance"]["occupancy_rate"]["source_table_id"] == "page-1-table-3"
    assert result["provenance"]["occupancy_rate"]["unit"] == "percent"
    assert result["provenance"]["occupancy_rate"]["verification_status"] == "invalid_format"
    assert result["provenance"]["workstations"]["verification_status"] == "not_found"
    assert result["validation"]["valid"] is False
    assert len(result["validation"]["errors"]) == 2


def test_saved_template_snapshot_survives_template_edit_and_review(api_context, session_factory, tenant, monkeypatch):
    document_id = add_document(session_factory, tenant, pages=[
        {"page_number": 1, "text": "Revenue: 20", "tables": []},
    ])
    monkeypatch.setattr(extraction_routes, "get_groq_client", lambda: MockGroq(json.dumps({
        "revenue": 20, "_evidence": {"revenue": {"snippet": "Revenue: 20"}},
    })))
    created = api_context.post("/api/extraction/templates", json={
        "name": "Finance snapshot", "fields": [
            {"name": "revenue", "data_type": "integer", "unit": "USD", "required": True},
        ],
    })
    assert created.status_code == 200, created.text
    template = created.json()
    extracted = api_context.post(f"/api/extraction/{document_id}/extract",
                                 json={"template_id": template["id"]})
    assert extracted.status_code == 200, extracted.text
    assert extracted.json()["template_version"] == 1
    edited = api_context.patch(f"/api/extraction/templates/{template['id']}", json={
        "fields": [
            {"name": "revenue", "data_type": "integer", "unit": "USD", "required": True},
            {"name": "headcount", "data_type": "integer"},
        ],
    })
    assert edited.status_code == 200
    assert edited.json()["schema_version"] == 2

    async def approve_and_reload():
        from sqlalchemy import select
        async with session_factory() as session:
            extraction = await session.scalar(select(Extraction).where(Extraction.document_id == document_id))
            assert extraction.template_version == 1
            assert len(extraction.template_snapshot["fields"]) == 1
            await ReviewService(session).approve(document_id, reviewer="reviewer@example.test")
            await session.commit()
        return api_context.get(f"/api/extraction/{document_id}/results").json()[0]

    result = asyncio.run(approve_and_reload())
    assert result["template_version"] == 1
    assert result["template_snapshot"]["schema_version"] == 1
    assert result["review_status"] == "approved"
    assert result["reviewer"] == "reviewer@example.test"
    assert result["reviewed_at"]
    assert result["provenance"]["revenue"]["page_number"] == 1


def test_system_templates_are_listed_read_only_and_duplicable(api_context, tenant):
    listed = api_context.get("/api/extraction/templates")
    assert listed.status_code == 200, listed.text
    system = next(item for item in listed.json()["templates"] if item["is_system"])
    assert api_context.patch(f"/api/extraction/templates/{system['id']}", json={"name": "Mine"}).status_code == 409
    assert api_context.post(f"/api/extraction/templates/{system['id']}/archive").status_code == 409
    duplicate = api_context.post(f"/api/extraction/templates/{system['id']}/duplicate")
    assert duplicate.status_code == 200
    assert duplicate.json()["owner_id"] == tenant["user_id"]
    assert duplicate.json()["is_system"] is False


def test_user_templates_are_invisible_to_other_users(api_context, make_tenant):
    created = api_context.post("/api/extraction/templates", json={
        "name": "Private", "fields": [{"name": "revenue", "data_type": "integer"}],
    })
    assert created.status_code == 200, created.text
    template_id = created.json()["id"]
    other = asyncio.run(make_tenant("team"))
    api_context.app.dependency_overrides[get_current_user] = lambda: CurrentUser(
        id=other["user_id"], email="other@example.com", role=None, claims={},
    )
    assert api_context.get(f"/api/extraction/templates/{template_id}").status_code == 404
    assert api_context.patch(f"/api/extraction/templates/{template_id}", json={"name": "x"}).status_code == 404
    listed = api_context.get("/api/extraction/templates").json()["templates"]
    assert template_id not in {item["id"] for item in listed}
    assert api_context.get("/api/extraction/templates/not-a-uuid").status_code == 404


def test_custom_extraction_rejects_unsafe_field_names(api_context, session_factory, tenant, monkeypatch):
    document_id = add_document(session_factory, tenant, pages=[{"page_number": 1, "text": "Source content."}])
    monkeypatch.setattr(extraction_routes, "get_groq_client", lambda: pytest.fail("provider must not run"))
    response = api_context.post(f"/api/extraction/{document_id}/extract", json={
        "field_specs": [{"name": "field\ninjection", "data_type": "text"}],
    })
    assert response.status_code == 422


def test_invalid_field_type_is_reported_by_schema_validation(api_context, session_factory, tenant, monkeypatch):
    document_id = add_document(session_factory, tenant, pages=[{"page_number": 1, "text": "A source page."}])
    monkeypatch.setattr(extraction_routes, "get_groq_client", lambda: MockGroq('{"title": 17}'))
    response = api_context.post(f"/api/extraction/{document_id}/extract", json={})
    assert response.status_code == 200
    assert response.json()["validation"]["valid"] is False
    assert response.json()["validation"]["errors"][0]["field"] == "title"


@pytest.mark.parametrize("error,expected", [
    (APITimeoutError(request=httpx.Request("POST", "https://api.groq.com")), 504),
    (RateLimitError("limited", response=httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com")), body=None), 429),
])
def test_provider_timeout_and_rate_limit(api_context, session_factory, tenant, monkeypatch, error, expected):
    document_id = add_document(session_factory, tenant, pages=[{"page_number": 1, "text": "Some content."}])
    monkeypatch.setattr(extraction_routes, "get_groq_client", lambda: MockGroq(error=error))
    response = api_context.post(f"/api/extraction/{document_id}/extract", json={})
    assert response.status_code == expected


def test_missing_api_key_is_clear_and_does_not_construct_client(api_context, session_factory, tenant, monkeypatch):
    document_id = add_document(session_factory, tenant, pages=[{"page_number": 1, "text": "Some content."}])
    monkeypatch.setattr(settings, "GROQ_API_KEY", "")
    monkeypatch.setattr(extraction_routes, "get_groq_client", lambda: pytest.fail("client must not be created"))
    response = api_context.post(f"/api/extraction/{document_id}/extract", json={})
    assert response.status_code == 503
    assert "not configured" in response.json()["detail"]


def test_failed_processing_stops_before_groq(api_context, session_factory, tenant, monkeypatch):
    document_id = add_document(session_factory, tenant, status="failed", pages=[])

    class FailedProcessor:
        async def process_document(self, db, ignored):
            return SimpleNamespace(
                status="failed",
                doc_metadata={"pages": [], "processing": {"errors": ["OCR unavailable"]}},
            )

    monkeypatch.setattr(extraction_routes, "document_processor", FailedProcessor())
    monkeypatch.setattr(extraction_routes, "get_groq_client", lambda: pytest.fail("Groq must not be called"))
    response = api_context.post(f"/api/extraction/{document_id}/extract", json={})
    assert response.status_code == 422
    assert response.json()["detail"] == "OCR unavailable"


def test_review_edit_keeps_raw_value_and_marks_corrected_value_unverified(session_factory, tenant):
    pages = [{"page_number": 1, "text": "The source title is Original Title."}]
    async def exercise():
        async with session_factory() as session:
            document = Document(filename="paper.pdf", title="paper.pdf", status="completed",
                                workspace_id=tenant["workspace_id"], owner_id=tenant["user_id"],
                                page_count=1, doc_metadata={"pages": pages})
            session.add(document)
            await session.flush()
            extraction = Extraction(document_id=document.id, workspace_id=tenant["workspace_id"],
                                    schema_type="default", extracted_data={"title": "Original Title"})
            session.add(extraction)
            await session.flush()
            session.add(AuditLog(document_id=document.id, workspace_id=tenant["workspace_id"],
                                 action="extraction_created", reviewer="anonymous",
                                 details={"extraction_id": extraction.id,
                                          "raw_data": {"title": "Original Title"},
                                          "provenance": {"title": {"raw_value": "Original Title", "normalized_value": "Original Title", "source_document_id": document.id, "source_filename": "paper.pdf", "page_number": 1, "evidence_snippet": "Original Title", "verification_status": "verified"}}}))
            await session.flush()
            service = ReviewService(session)
            await service.edit(document.id, {"title": "Reviewer correction"})
            result = await service.get_review_data(document.id)
            assert result["raw_extracted_data"] == {"title": "Original Title"}
            assert result["reviewed_data"] == {"title": "Reviewer correction"}
            assert result["provenance"]["title"]["raw_value"] == "Original Title"
            assert result["provenance"]["title"]["verification_status"] == "verified"
            assert result["provenance"]["title"]["page_number"] == 1
            assert result["provenance"]["title"]["reviewed_value"] == "Reviewer correction"
            assert result["provenance"]["title"]["reviewed_verification_status"] == "unverified"
            assert result["provenance"]["title"]["reviewed_page_number"] is None
            assert result["validation"]["quality_issues"]
            await service.approve(document.id)
            approved = await service.get_review_data(document.id)
            assert approved["provenance"]["title"]["raw_value"] == "Original Title"
            await service.reject(document.id, reason="needs correction")
            rejected = await service.get_review_data(document.id)
            assert rejected["provenance"]["title"]["raw_value"] == "Original Title"
            await session.rollback()
    asyncio.run(exercise())
