"""Tests for explicit conflict decisions and evidence-aware workbook exports."""
import asyncio
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from openpyxl import load_workbook
from sqlalchemy import select

from app.api.routes import exports as export_routes
from app.api.routes import validation as validation_routes
from app.config import settings
from app.core.security import CurrentUser, get_current_user
from app.database.models import AuditLog, Document, Extraction
from app.dependencies import get_db
from app.export.excel_exporter import ExcelExporter


def _tenant(make_tenant):
    return asyncio.run(make_tenant())


def _client_for(session_factory, user_id, tmp_path, monkeypatch):
    async def override_db():
        async with session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    monkeypatch.setattr(settings, "EXPORT_DIR", tmp_path / "exports")
    app = FastAPI()
    app.include_router(validation_routes.router, prefix="/api/validation")
    app.include_router(export_routes.router, prefix="/api/exports")
    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_current_user] = lambda: CurrentUser(
        id=user_id, email="owner@example.com", role=None, claims={}
    )
    return TestClient(app)


def add_same_entity_records(factory, workspace_id, owner_id):
    async def add():
        async with factory() as session:
            ids = []
            for filename, authors, page, evidence in (
                ("研究 one.pdf", ["Alice"], 2, "Alice authored the work."),
                ("研究 two.pdf", ["Bob"], 4, "Bob authored the work."),
            ):
                document = Document(
                    filename=filename, workspace_id=workspace_id, owner_id=owner_id,
                    status="completed", page_count=page,
                    doc_metadata={"pages": [{"page_number": page, "text": evidence}]},
                )
                session.add(document)
                await session.flush()
                extraction = Extraction(
                    document_id=document.id, workspace_id=workspace_id,
                    schema_type="research_paper",
                    extracted_data={"title": "Shared Paper", "doi": "10.1000/shared", "authors": authors},
                )
                session.add(extraction)
                await session.flush()
                session.add(AuditLog(
                    document_id=document.id, workspace_id=workspace_id,
                    action="extraction_created", reviewer="anonymous",
                    details={
                        "extraction_id": extraction.id,
                        "raw_data": extraction.extracted_data,
                        "provenance": {"authors": {
                            "raw_value": authors, "normalized_value": authors,
                            "source_document_id": document.id, "source_filename": filename,
                            "page_number": page, "evidence_snippet": evidence,
                            "verification_status": "verified",
                        }},
                        "validation": {"valid": True, "errors": [], "quality_issues": []},
                    },
                ))
                ids.append((document.id, extraction.id))
            await session.commit()
            return ids
    return asyncio.run(add())


def test_explicit_resolution_is_visible_and_does_not_overwrite_claims(session_factory, make_tenant, tmp_path, monkeypatch):
    tenant = _tenant(make_tenant)
    client = _client_for(session_factory, tenant["user_id"], tmp_path, monkeypatch)
    (doc_a, _), (doc_b, _) = add_same_entity_records(session_factory, tenant["workspace_id"], tenant["user_id"])
    with client:
        response = client.post("/api/validation/conflicts", json=[doc_a, doc_b])
        assert response.status_code == 200
        payload = response.json()
        assert payload["identity_ambiguities"] == []
        conflict = next(item for item in payload["conflicts"] if item["field"] == "authors")
        assert conflict["status"] == "unresolved"
        assert conflict["claims"][0]["filename"] == "研究 one.pdf"
        assert conflict["claims"][0]["page_number"] == 2
        assert conflict["claims"][1]["verification_status"] == "verified"

        resolved = client.post(
            f"/api/validation/conflicts/{conflict['conflict_id']}/resolve",
            json={"decision": "accept_claim", "selected_document_id": doc_a, "reviewer": "reviewer-1"},
        )
        assert resolved.status_code == 200
        refreshed = client.post("/api/validation/conflicts", json=[doc_a, doc_b]).json()
        resolved_conflict = next(item for item in refreshed["conflicts"] if item["field"] == "authors")
        assert resolved_conflict["status"] == "resolved"
        assert resolved_conflict["resolution"]["selected_document_id"] == doc_a

        custom = client.post(
            f"/api/validation/conflicts/{conflict['conflict_id']}/resolve",
            json={"decision": "custom_value", "value": "Manual decision"},
        )
        assert custom.status_code == 200
        assert custom.json()["resolution"]["resolution_evidence_status"] == "unverified"

        exported = client.get(f"/api/exports/{doc_a}/excel")
        assert exported.status_code == 200
        workbook = load_workbook(BytesIO(exported.content))
        assert workbook["Conflicts"].cell(2, 4).value == "resolved"
        assert {workbook["Source Documents"].cell(row, 1).value for row in range(2, 4)} == {doc_a, doc_b}

    csv_export = client.get(f"/api/exports/{doc_a}/csv")
    assert csv_export.status_code == 200
    csv_text = csv_export.content.decode("utf-8-sig")
    assert "Source page" in csv_text and "Document version" in csv_text
    assert "Alice authored the work." in csv_text
    batch_csv = client.get(f"/api/exports/batch/csv?document_ids={doc_a},{doc_b}")
    assert batch_csv.status_code == 200
    assert "研究 one.pdf" in batch_csv.content.decode("utf-8-sig")

    async def read_originals():
        async with session_factory() as session:
            rows = (await session.execute(
                select(Extraction).order_by(Extraction.document_id)
            )).scalars().all()
            return [row.extracted_data["authors"] for row in rows]
    assert asyncio.run(read_originals()) == [["Alice"], ["Bob"]]


def test_api_reports_same_title_with_conflicting_identifiers_as_ambiguous(session_factory, make_tenant, tmp_path, monkeypatch):
    tenant = _tenant(make_tenant)

    async def add_ambiguous_pair():
        async with session_factory() as session:
            ids = []
            for filename, trial_id in (("ambiguous-a.pdf", "TRIAL-A"), ("ambiguous-b.pdf", "TRIAL-B")):
                document = Document(
                    filename=filename, workspace_id=tenant["workspace_id"], owner_id=tenant["user_id"],
                    status="completed", page_count=1,
                )
                session.add(document)
                await session.flush()
                values = {"title": "Repeated Trial Report", "trial_id": trial_id, "enrollment": 10}
                extraction = Extraction(
                    document_id=document.id, workspace_id=tenant["workspace_id"],
                    schema_type="clinical_trial", extracted_data=values,
                )
                session.add(extraction)
                await session.flush()
                session.add(AuditLog(
                    document_id=document.id, workspace_id=tenant["workspace_id"],
                    action="extraction_created", reviewer="anonymous",
                    details={"extraction_id": extraction.id, "raw_data": values, "provenance": {}, "validation": {}},
                ))
                ids.append(document.id)
            await session.commit()
            return ids

    document_ids = asyncio.run(add_ambiguous_pair())
    client = _client_for(session_factory, tenant["user_id"], tmp_path, monkeypatch)
    with client:
        response = client.post("/api/validation/conflicts", json=document_ids)
        assert response.status_code == 200
        payload = response.json()
        assert payload["conflicts"] == []
        assert payload["ambiguous"] == 1
        ambiguity = payload["identity_ambiguities"][0]
        assert ambiguity["status"] == "ambiguous"
        assert "stable identifiers disagree" in ambiguity["reason"]


def test_workbook_sheets_export_original_reviewed_evidence_unicode_and_safe_values(tmp_path):
    exporter = ExcelExporter(str(tmp_path))
    extraction = SimpleNamespace(
        id=7, document_id=3, review_status="edited",
        extracted_data={"title": "Reviewed title", "publication_date": -12},
    )
    document = SimpleNamespace(id=3, filename="论文.pdf", status="completed", page_count=5)
    context = {
        "raw_extracted_data": {"title": "=HYPERLINK(\"https://bad\")", "publication_date": -12},
        "provenance": {
            "title": {"page_number": 5, "evidence_snippet": "原始标题", "verification_status": "verified",
                      "source_type": "table", "source_table_id": "page-5-table-1",
                      "reviewed_page_number": None, "reviewed_evidence_snippet": None,
                      "reviewed_verification_status": "unverified"},
            "publication_date": {"page_number": 2, "evidence_snippet": "-12", "verification_status": "verified"},
        },
        "validation": {"quality_issues": [{"field": "title", "issue_type": "review", "severity": "warning", "message": "Review needed"}]},
    }
    conflict = {"conflict_id": "c1", "entity_key": "doi:x", "field": "title", "status": "unresolved",
                "claims": [{"document_id": 3, "filename": "论文.pdf", "value": "Original", "page_number": 5,
                            "evidence_snippet": "原始标题", "verification_status": "verified"},
                           {"document_id": 4, "filename": "other.pdf", "value": "Other", "page_number": 1,
                            "evidence_snippet": "別のタイトル", "verification_status": "unverified"}]}
    path = exporter.export(extraction, document=document, context=context, conflicts=[conflict],
                           source_documents={3: document})
    workbook = load_workbook(path, data_only=False)
    assert workbook.sheetnames == ["Summary", "Records", "Source References", "Validation", "Conflicts", "Source Documents"]
    records = workbook["Records"]
    title_row = next(row for row in range(2, records.max_row + 1) if records.cell(row, 3).value == "title")
    assert records.cell(title_row, 4).value.startswith("'=")
    assert records.cell(title_row, 5).value == "Reviewed title"
    assert records.cell(title_row, 6).value == 5
    assert records.cell(title_row, 7).value == "原始标题"
    assert records.cell(title_row, 8).value == "verified"
    assert records.cell(title_row, 11).value == "unverified"
    date_row = next(row for row in range(2, records.max_row + 1) if records.cell(row, 3).value == "publication_date")
    assert records.cell(date_row, 4).value == -12
    assert workbook["Validation"].cell(2, 6).value == "Review needed"
    assert workbook["Conflicts"].cell(2, 4).value == "unresolved"
    assert workbook["Conflicts"].cell(2, 20).value == "別のタイトル"
    assert workbook["Source Documents"].cell(2, 2).value == "论文.pdf"
    references = workbook["Source References"]
    title_ref = next(row for row in range(2, references.max_row + 1) if references.cell(row, 3).value == "title")
    assert references.cell(title_ref, 9).value == 5
    assert references.cell(title_ref, 10).value == "table"
    assert references.cell(title_ref, 11).value == "page-5-table-1"
    assert references.cell(title_ref, 12).value == "原始标题"
    assert references.cell(title_ref, 13).value == "verified"
    summary = {workbook["Summary"].cell(row, 1).value: workbook["Summary"].cell(row, 2).value
               for row in range(2, workbook["Summary"].max_row + 1)}
    assert summary["Extraction records"] == 1
    assert summary["Edited fields"] == 2
    assert summary["Unresolved conflicts"] == 1
    assert Path(path).name.startswith("extraction_3_")

    csv_path = exporter.export_csv(extraction, document=document, context=context)
    csv_text = Path(csv_path).read_text(encoding="utf-8-sig")
    assert "Source page" in csv_text and "Unit" in csv_text
    assert "'=HYPERLINK" in csv_text
    assert "Reviewed title" in csv_text


def test_empty_export_has_all_sheets_and_unique_non_overwriting_filenames(tmp_path):
    exporter = ExcelExporter(str(tmp_path))
    first = exporter.export_batch([])
    second = exporter.export_batch([])
    assert first != second
    workbook = load_workbook(first)
    assert workbook.sheetnames == ["Summary", "Records", "Source References", "Validation", "Conflicts", "Source Documents"]
    assert workbook["Records"].max_row == 1
    assert workbook["Source References"].max_row == 1
    assert workbook["Summary"].cell(3, 2).value == 0
    assert list(tmp_path.glob("*.xlsx")) == [Path(first), Path(second)] or set(tmp_path.glob("*.xlsx")) == {Path(first), Path(second)}


def test_batch_api_returns_empty_workbook_when_no_ids_match(session_factory, make_tenant, tmp_path, monkeypatch):
    tenant = _tenant(make_tenant)
    client = _client_for(session_factory, tenant["user_id"], tmp_path, monkeypatch)
    with client:
        response = client.get("/api/exports/batch/excel?document_ids=999")
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        assert "batch_extraction_" in response.headers["content-disposition"]


def test_conflict_and_export_ignore_documents_owned_by_other_tenants(session_factory, make_tenant, tmp_path, monkeypatch):
    """Tenant isolation: another owner's document must never appear in the caller's scope."""
    owner = _tenant(make_tenant)
    foreign = _tenant(make_tenant)
    (doc_a, _), (doc_b, _) = add_same_entity_records(session_factory, owner["workspace_id"], owner["user_id"])

    async def add_foreign_record():
        async with session_factory() as session:
            document = Document(
                filename="foreign.pdf", workspace_id=foreign["workspace_id"], owner_id=foreign["user_id"],
                status="completed", page_count=1,
                doc_metadata={"pages": [{"page_number": 1, "text": "Foreign evidence."}]},
            )
            session.add(document)
            await session.flush()
            extraction = Extraction(
                document_id=document.id, workspace_id=foreign["workspace_id"],
                schema_type="research_paper",
                extracted_data={"title": "Shared Paper", "doi": "10.1000/shared", "authors": ["Mallory"]},
            )
            session.add(extraction)
            await session.commit()
            return document.id

    foreign_id = asyncio.run(add_foreign_record())

    client = _client_for(session_factory, owner["user_id"], tmp_path, monkeypatch)
    with client:
        assert client.get(f"/api/exports/{foreign_id}/excel").status_code == 404
        response = client.post("/api/validation/conflicts", json=[doc_a, foreign_id])
        assert response.status_code == 400
        payload = client.post("/api/validation/conflicts", json=[doc_a, doc_b]).json()
        authors_claim_values = {
            tuple(claim["value"]) if isinstance(claim["value"], list) else claim["value"]
            for conflict in payload["conflicts"] if conflict["field"] == "authors"
            for claim in conflict["claims"]
        }
        assert ("Mallory",) not in authors_claim_values


def test_batch_export_routes_are_not_captured_as_document_ids():
    """String document ids must not swallow the static /batch/... export routes."""
    paths = [route.path for route in export_routes.router.routes]
    assert paths.index("/batch/excel") < paths.index("/{document_id}/excel")
    assert paths.index("/batch/csv") < paths.index("/{document_id}/csv")
