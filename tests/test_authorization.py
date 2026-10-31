"""Two-user regression coverage for core document, conversation, and RAG isolation."""
import asyncio
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy import select
from sqlalchemy.pool import NullPool

from app.api.routes import documents, extraction, review, validation, conversations, auth, research, exports
from app.config import settings
from app.database.models import Base, Document, DocumentPermission, IndexBuildJob, ResearchJob, ResearchJobEvent, User
from app.dependencies import get_db
from app.rag.chunker import TextChunker
from app.rag.qa_chain import QAChain
from app.rag.retriever import Retriever
from app.rag.vector_store import VectorStore
from app.rag.indexer import DocumentIndexer
from app.security import hash_password, issue_token, read_token


class FakeEmbeddings:
    model_name = "authorization-test"

    def embed(self, texts):
        import numpy as np
        return np.asarray([[len(text), 1.0, 0.0] for text in texts], dtype="float32")

    def embed_query(self, text):
        return self.embed([text])[0]


class CaptureClient:
    async def complete(self, prompt, system_prompt=""):
        self.prompt = prompt
        return "Answer grounded in [Doc 101, Page 1]."


@pytest.fixture
def secure_api(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ENABLED", True)
    monkeypatch.setattr(settings, "AUTH_TOKEN_SECRET", "test-only-secret-" * 4)
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'isolation.sqlite'}", poolclass=NullPool)
    sessions = async_sessionmaker(engine, expire_on_commit=False)

    async def initialize():
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        pdf_a = tmp_path / "private-a.pdf"
        pdf_b = tmp_path / "shared-b.pdf"
        pdf_a.write_bytes(b"%PDF-1.4\nprivate A\n")
        pdf_b.write_bytes(b"%PDF-1.4\nshared B\n")
        async with sessions() as session:
            a = User(email="a@example.test", password_hash=hash_password("test-password-user-a"), role="editor")
            b = User(email="b@example.test", password_hash=hash_password("test-password-user-b"), role="viewer")
            admin = User(email="admin@example.test", password_hash=hash_password("test-password-admin"), role="admin")
            session.add_all([a, b, admin])
            await session.flush()
            session.add_all([
                Document(id=101, filename="private-a.pdf", file_path=str(pdf_a), file_size=20,
                         status="completed", processed_text="private A evidence", owner_id=a.id),
                Document(id=202, filename="shared-b.pdf", file_path=str(pdf_b), file_size=20,
                         status="completed", processed_text="shared B evidence", owner_id=a.id),
            ])
            await session.flush()
            session.add(DocumentPermission(document_id=202, user_id=b.id, permission="viewer", granted_by=a.id))
            session.add(IndexBuildJob(
                id="owned-job-a", catalog_hash="a" * 64, status="completed",
                owner_user_id=a.id, authorized_user_ids=[a.id], document_scope=[101],
            ))
            await session.commit()
            return a.id, b.id, admin.id

    user_a, user_b, admin_id = asyncio.run(initialize())
    app = FastAPI()
    app.include_router(documents.router, prefix="/documents")
    app.include_router(extraction.router, prefix="/extraction")
    app.include_router(review.router, prefix="/review")
    app.include_router(validation.router, prefix="/validation")
    app.include_router(conversations.router, prefix="/conversations")
    app.include_router(auth.router, prefix="/auth")
    app.include_router(research.router, prefix="/research")
    app.include_router(exports.router, prefix="/exports")

    @app.middleware("http")
    async def test_auth(request, call_next):
        header = request.headers.get("authorization", "")
        token = header[7:] if header.lower().startswith("bearer ") else ""
        if request.url.path == "/auth/login":
            return await call_next(request)
        uid = read_token(token) if token else None
        if uid:
            async with sessions() as session:
                account = await session.get(User, uid)
                if not account or not account.is_active:
                    return JSONResponse(status_code=401, content={"detail": "Session invalid."})
                request.state.user_id = account.id
                request.state.user_role = account.role
                request.state.user_email = account.email
        else:
            return JSONResponse(status_code=401, content={"detail": "Authentication required."})
        return await call_next(request)

    async def override_db():
        async with sessions() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    app.dependency_overrides[get_db] = override_db
    with TestClient(app) as client:
        yield client, issue_token(user_a), issue_token(user_b), issue_token(admin_id), user_a, user_b, admin_id, sessions
    asyncio.run(engine.dispose())


def test_private_document_and_extraction_routes_are_isolated(secure_api):
    client, token_a, token_b, *_ = secure_api
    owner_response = client.get("/documents/101", headers={"Authorization": f"Bearer {token_a}"})
    assert owner_response.status_code == 200
    assert "file_path" not in owner_response.json()
    for path in ("/documents/101", "/documents/101/status", "/documents/101/preview",
                 "/extraction/101/results", "/review/101", "/validation/101/issues"):
        assert client.get(path, headers={"Authorization": f"Bearer {token_b}"}).status_code == 404
    assert client.get("/documents/101/citations/source/preview?page=1",
                      headers={"Authorization": f"Bearer {token_b}"}).status_code == 404
    assert client.delete("/documents/101", headers={"Authorization": f"Bearer {token_b}"}).status_code == 404
    assert client.get("/exports/101/excel", headers={"Authorization": f"Bearer {token_b}"}).status_code == 404
    assert client.get("/exports/101/csv", headers={"Authorization": f"Bearer {token_b}"}).status_code == 404
    assert client.get("/exports/batch/excel?document_ids=101", headers={"Authorization": f"Bearer {token_b}"}).status_code == 404
    assert client.post("/research/ask", headers={"Authorization": f"Bearer {token_b}"},
                       json={"question": "what is private?", "document_ids": [101]}).status_code == 404
    assert client.post("/research/compare", headers={"Authorization": f"Bearer {token_b}"},
                       json={"document_ids": [101, 202]}).status_code == 404
    assert client.post("/research/summarize", headers={"Authorization": f"Bearer {token_b}"},
                       json={"document_ids": [101]}).status_code == 404


def test_background_job_status_is_scoped_to_requesters(secure_api):
    client, token_a, token_b, token_admin, *_ = secure_api
    assert client.get("/research/index-jobs/owned-job-a", headers={"Authorization": f"Bearer {token_a}"}).status_code == 200
    assert client.get("/research/index-jobs/owned-job-a", headers={"Authorization": f"Bearer {token_b}"}).status_code == 404
    admin = client.get("/research/index-jobs/owned-job-a", headers={"Authorization": f"Bearer {token_admin}"})
    assert admin.status_code == 200


def test_extraction_template_crud_versioning_and_owner_isolation(secure_api):
    client, token_a, token_b, *_ = secure_api
    headers_a = {"Authorization": f"Bearer {token_a}"}
    headers_b = {"Authorization": f"Bearer {token_b}"}
    fields = [{"name": "revenue", "description": "Annual revenue", "data_type": "currency",
               "unit": "USD", "required": True, "aliases": ["sales"],
               "instructions": "Use the fiscal year total.",
               "validation_rules": {"minimum": 0}}]
    created = client.post("/extraction/templates", headers=headers_a,
                          json={"name": "Finance", "description": "Annual report", "fields": fields})
    assert created.status_code == 200, created.text
    template = created.json()
    template_id = template["id"]
    assert template["schema_version"] == 1
    retrieved_fields = client.get(f"/extraction/templates/{template_id}", headers=headers_a).json()["fields"]
    assert {key: retrieved_fields[0][key] for key in fields[0]} == fields[0]
    assert client.get(f"/extraction/templates/{template_id}", headers=headers_b).status_code == 404
    assert all(row["id"] != template_id for row in client.get("/extraction/templates", headers=headers_b).json()["templates"])

    changed = client.patch(f"/extraction/templates/{template_id}", headers=headers_a,
                           json={"fields": fields + [{"name": "headcount", "data_type": "integer"}]})
    assert changed.status_code == 200, changed.text
    assert changed.json()["schema_version"] == 2
    duplicate = client.post(f"/extraction/templates/{template_id}/duplicate", headers=headers_a)
    assert duplicate.status_code == 200, duplicate.text
    assert duplicate.json()["schema_version"] == 1
    assert duplicate.json()["fields"] == changed.json()["fields"]
    assert client.post(f"/extraction/templates/{template_id}/archive", headers=headers_a).status_code == 200
    assert client.get("/extraction/templates", headers=headers_a).json()["templates"]
    assert client.get(f"/extraction/templates/{template_id}", headers=headers_a).status_code == 404


def test_research_job_http_202_owner_polling_and_sse_replay(secure_api, monkeypatch):
    from datetime import datetime
    from app.api.routes import research as research_routes

    client, token_a, token_b, *_rest, sessions = secure_api
    headers_a = {"Authorization": f"Bearer {token_a}"}
    headers_b = {"Authorization": f"Bearer {token_b}"}

    class NoopManager:
        submitted = []

        def submit(self, job_id):
            self.submitted.append(job_id)

    manager = NoopManager()
    client.app.state.research_job_manager = manager
    monkeypatch.setattr(research_routes, "async_session_factory", sessions)

    accepted = client.post("/research/ask/jobs", headers=headers_a,
                           json={"question": "What does the private report say?", "document_ids": [101]})
    assert accepted.status_code == 202, accepted.text
    payload = accepted.json()
    job_id = payload["job_id"]
    assert payload["question"] == "What does the private report say?"
    assert payload["document_scope"] == [101]
    assert payload["status"] == "pending"
    assert manager.submitted == [job_id]
    assert client.get(f"/research/jobs/{job_id}", headers=headers_b).status_code == 404
    assert client.get(f"/research/jobs/{job_id}", headers=headers_a).json()["question"] == payload["question"]

    async def finish_job():
        async with sessions() as session:
            job = await session.get(ResearchJob, job_id)
            job.status = "completed"
            job.completed_at = datetime.utcnow()
            job.result_json = {"answer": "Validated answer", "citations": []}
            session.add(ResearchJobEvent(job_id=job_id, event_type="answer_validated",
                                         data_json={"answer": "Validated answer"}))
            await session.commit()

    asyncio.run(finish_job())
    listed = client.get("/research/jobs", headers=headers_a).json()["jobs"]
    assert any(item["job_id"] == job_id for item in listed)
    events = client.get(f"/research/jobs/{job_id}/events", headers=headers_a).json()
    assert [item["event"] for item in events["events"]] == ["job_accepted", "answer_validated"]
    assert client.get(f"/research/jobs/{job_id}/events", headers=headers_b).status_code == 404
    replay = client.get(f"/research/jobs/{job_id}/stream", headers={**headers_a, "Last-Event-ID": "1"})
    assert replay.status_code == 200
    assert "id: 2\nevent: answer_validated\ndata:" in replay.text
    assert "Validated answer" in client.get(f"/research/jobs/{job_id}", headers=headers_a).json()["result"]["answer"]


def test_shared_viewer_can_read_but_cannot_edit_and_revocation_takes_effect(secure_api):
    client, token_a, token_b, *_ = secure_api
    headers_a = {"Authorization": f"Bearer {token_a}"}
    headers_b = {"Authorization": f"Bearer {token_b}"}
    listing = client.get("/documents/", headers=headers_b).json()
    assert [item["id"] for item in listing["documents"]] == [202]
    assert client.get("/documents/202/preview", headers=headers_b).status_code == 200
    assert client.post("/review/202/approve", headers=headers_b).status_code == 404
    revoked = client.delete("/documents/202/permissions/2", headers=headers_a)
    assert revoked.status_code == 200
    assert client.get("/documents/202/preview", headers=headers_b).status_code == 404


def test_conversations_are_owned_and_document_scopes_are_validated(secure_api):
    client, token_a, token_b, *_ = secure_api
    created = client.post("/conversations", headers={"Authorization": f"Bearer {token_a}"},
                          json={"title": "Private research", "document_ids": [101]})
    assert created.status_code == 200
    conversation_id = created.json()["id"]
    headers_b = {"Authorization": f"Bearer {token_b}"}
    assert client.get(f"/conversations/{conversation_id}", headers=headers_b).status_code == 404
    assert client.patch(f"/conversations/{conversation_id}", headers=headers_b,
                        json={"title": "stolen"}).status_code == 404
    assert client.delete(f"/conversations/{conversation_id}", headers=headers_b).status_code == 404
    denied = client.post("/conversations", headers=headers_b,
                         json={"title": "illegal scope", "document_ids": [101]})
    assert denied.status_code == 404


def test_comparison_history_persists_versions_and_rechecks_owner_and_document_access(secure_api, monkeypatch):
    import app.api.routes.research as research_routes

    client, token_a, token_b, _token_admin, _user_a, user_b, _admin_id, sessions = secure_api
    async def add_second_grant():
        async with sessions() as session:
            session.add(DocumentPermission(document_id=101, user_id=user_b, permission="viewer", granted_by=1))
            await session.commit()

    asyncio.run(add_second_grant())

    async def ready_index(_self, _db):
        return {"rebuilt": False, "document_count": 2, "chunk_count": 2}

    async def fake_compare(_self, document_ids, aspects=None):
        return {"document_ids": document_ids, "aspects": [], "overall_summary": "Synthetic comparison."}

    monkeypatch.setattr(research_routes, "get_vector_store", lambda: object())
    monkeypatch.setattr(research_routes.DocumentIndexer, "ensure_current_async", ready_index)
    monkeypatch.setattr(research_routes.PaperComparison, "compare", fake_compare)
    headers_b = {"Authorization": f"Bearer {token_b}"}
    created = client.post(
        "/research/compare", headers=headers_b,
        json={"document_ids": [101, 202], "title": "Quarterly comparison"},
    )
    assert created.status_code == 200
    comparison_id = created.json()["comparison_id"]

    listed = client.get("/research/comparisons", headers=headers_b)
    assert listed.status_code == 200
    assert [item["id"] for item in listed.json()["comparisons"]] == [comparison_id]
    detail = client.get(f"/research/comparisons/{comparison_id}", headers=headers_b)
    assert detail.status_code == 200
    versions = detail.json()["source_versions"]
    assert [(item["document_id"], item["version_number"]) for item in versions] == [(101, 1), (202, 1)]

    headers_a = {"Authorization": f"Bearer {token_a}"}
    assert client.get(f"/research/comparisons/{comparison_id}", headers=headers_a).status_code == 404
    assert client.delete("/documents/101/permissions/2", headers=headers_a).status_code == 200
    assert client.get(f"/research/comparisons/{comparison_id}", headers=headers_b).status_code == 404
    assert client.get("/research/comparisons", headers=headers_b).json()["comparisons"] == []


def test_dense_hybrid_table_and_reranker_stay_inside_authorized_scope(tmp_path, monkeypatch):
    from app.rag import retriever as retriever_module
    chunks = TextChunker().chunk_pages({1: "Owner A secret unit price is 700 USD."}, 101, "a.pdf")
    chunks += TextChunker().chunk_pages({1: "Owner B secret unit price is 900 USD."}, 202, "b.pdf")
    store = VectorStore(str(tmp_path / "index"), FakeEmbeddings())
    store.build_index(chunks)
    monkeypatch.setattr(settings, "HYBRID_SEARCH_ENABLED", True)
    monkeypatch.setattr(settings, "RERANKER_ENABLED", True)

    class FavorEverything:
        def predict(self, pairs):
            return [1000 if "Owner B" in text else -1 for _, text in pairs]

    monkeypatch.setattr(retriever_module, "_reranker", FavorEverything())
    results = Retriever(store).retrieve("unit price", document_ids=[101], top_k=2)
    assert results and all(row["document_id"] == 101 for row in results)
    assert all(row["document_id"] == 101 for row in store.get_chunks(document_ids=[101], source_type="text"))

    client = CaptureClient()
    answer = asyncio.run(QAChain(Retriever(store), client).answer("unit price", document_ids=[101]))
    assert "Owner A secret" in client.prompt
    assert "Owner B secret" not in client.prompt
    assert all(item["document_id"] == 101 for item in answer["citations"])


def test_login_revocation_and_role_administration(secure_api):
    client, token_a, token_b, token_admin, *_ = secure_api
    denied = client.post("/auth/login", json={"email": "missing@example.test", "password": "incorrect-password"})
    assert denied.status_code == 401
    assert denied.json()["detail"] == "Email or password is incorrect."
    login = client.post("/auth/login", json={"email": "b@example.test", "password": "test-password-user-b"})
    assert login.status_code == 200
    assert "password_hash" not in login.json()["user"]
    token = login.json()["access_token"]
    assert client.get("/conversations", headers={"Authorization": "Bearer invalid"}).status_code == 401

    logout = client.post("/auth/logout", headers={"Authorization": f"Bearer {token}"})
    assert logout.status_code == 200
    assert client.get("/conversations", headers={"Authorization": f"Bearer {token}"}).status_code == 401

    changed = client.patch("/auth/users/2", headers={"Authorization": f"Bearer {token_admin}"},
                           json={"role": "editor"})
    assert changed.status_code == 200
    assert changed.json()["role"] == "editor"
    assert client.get("/conversations", headers={"Authorization": f"Bearer {token_b}"}).status_code == 401
    fresh = client.post("/auth/login", json={"email": "b@example.test", "password": "test-password-user-b"})
    assert fresh.status_code == 200
    assert fresh.json()["user"]["role"] == "editor"


def test_admin_can_assign_ownerless_legacy_document_without_exposing_it_first(secure_api, tmp_path):
    client, token_a, token_b, token_admin, user_a, user_b, admin_id, sessions = secure_api
    legacy_pdf = tmp_path / "ownerless.pdf"
    legacy_pdf.write_bytes(b"%PDF-1.4\nsynthetic legacy\n")

    async def insert_legacy():
        async with sessions() as db:
            db.add(Document(id=303, filename="ownerless.pdf", file_path=str(legacy_pdf),
                            file_size=20, status="completed", processed_text="legacy secret"))
            await db.commit()
    asyncio.run(insert_legacy())

    assert client.get("/documents/303", headers={"Authorization": f"Bearer {token_b}"}).status_code == 404
    queue = client.get("/documents/legacy/unassigned", headers={"Authorization": f"Bearer {token_admin}"})
    assert queue.status_code == 200
    assert [item["id"] for item in queue.json()["documents"]] == [303]
    assigned = client.post("/documents/legacy/303/assign-owner", headers={"Authorization": f"Bearer {token_admin}"},
                           json={"owner_id": user_b})
    assert assigned.status_code == 200
    assert client.get("/documents/303", headers={"Authorization": f"Bearer {token_b}"}).status_code == 200
    assert client.get("/documents/303", headers={"Authorization": f"Bearer {token_a}"}).status_code == 404


def test_version_workflow_keeps_history_and_restricts_cross_user_access(secure_api, tmp_path, monkeypatch):
    from app.database.models import AuditEvent
    from app.api.routes import documents as document_routes

    client, token_a, token_b, _, _, _, _, sessions = secure_api
    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path / "version-uploads")

    async def get_original_hash():
        async with sessions() as db:
            original = await db.get(Document, 101)
            return DocumentIndexer.catalog_hash_for_documents([original])
    before_hash = asyncio.run(get_original_hash())

    async def fake_process(db, document_id):
        item = await db.get(Document, document_id)
        item.status = "completed"
        item.processed_text = "updated version evidence"
        item.page_count = 1
        item.metadata_json = {"pages": [{"page_number": 1, "text": item.processed_text}],
                              "processing": {"status": "completed", "errors": []}}
        await db.flush()
        return item
    monkeypatch.setattr(document_routes.document_processor, "process_document", fake_process)

    created = client.post("/documents/101/versions", headers={"Authorization": f"Bearer {token_a}"},
                          files={"file": ("updated.pdf", b"%PDF-1.4\nnew synthetic version\n", "application/pdf")})
    assert created.status_code == 201, created.text
    version = created.json()
    assert version["version_number"] == 2 and version["is_current"] is True
    async def version_file_path():
        async with sessions() as db:
            return (await db.get(Document, version["id"])).file_path
    assert Path(asyncio.run(version_file_path())).read_bytes().startswith(b"%PDF")
    listed = client.get("/documents/101/versions", headers={"Authorization": f"Bearer {token_a}"})
    assert [item["version_number"] for item in listed.json()["versions"]] == [1, 2]
    detail = client.get(f"/documents/101/versions/{version['id']}", headers={"Authorization": f"Bearer {token_a}"})
    assert detail.status_code == 200 and detail.json()["processed_text"] == "updated version evidence"
    assert client.get(f"/documents/101/versions/{version['id']}/file", headers={"Authorization": f"Bearer {token_a}"}).status_code == 200
    assert client.delete(f"/documents/{version['id']}", headers={"Authorization": f"Bearer {token_a}"}).status_code == 409
    assert client.get(f"/documents/101/versions/{version['id']}", headers={"Authorization": f"Bearer {token_b}"}).status_code == 404
    assert client.get(f"/documents/101/versions/101/compare/{version['id']}", headers={"Authorization": f"Bearer {token_b}"}).status_code == 404

    async def read_state():
        async with sessions() as db:
            family = (await db.scalars(select(Document).where(Document.logical_document_id == version["logical_document_id"]))).all()
            return family, DocumentIndexer.catalog_hash_for_documents(family), (await db.scalars(select(AuditEvent.action).where(AuditEvent.action == "document_version_created"))).all()
    family, after_hash, audit_actions = asyncio.run(read_state())
    assert len(family) == 2 and sum(bool(item.is_current) for item in family) == 1
    assert before_hash != after_hash
    assert "document_version_created" in audit_actions
    read_only = client.get(f"/documents/101/versions/101/compare/{version['id']}",
                           headers={"Authorization": f"Bearer {token_a}"})
    assert read_only.status_code == 200 and "comparison_id" not in read_only.json()
    comparison = client.post(f"/documents/101/versions/101/compare/{version['id']}",
                             headers={"Authorization": f"Bearer {token_a}"})
    assert comparison.status_code == 200 and comparison.json()["text_diff"]
    comparison_id = comparison.json()["comparison_id"]
    history = client.get(f"/research/comparisons/{comparison_id}",
                         headers={"Authorization": f"Bearer {token_a}"})
    assert history.status_code == 200
    assert history.json()["comparison_type"] == "versions"
    assert [item["version_number"] for item in history.json()["source_versions"]] == [1, 2]
    restored = client.post("/documents/101/versions/101/activate", headers={"Authorization": f"Bearer {token_a}"})
    assert restored.status_code == 200 and restored.json()["is_current"] is True
    assert asyncio.run(read_state())[1] == before_hash


def test_citation_preview_highlights_unique_text_and_falls_back_safely(secure_api, tmp_path):
    import fitz

    client, token_a, token_b, *_rest, sessions = secure_api
    source = tmp_path / "citation-source.pdf"
    pdf = fitz.open()
    first = pdf.new_page()
    first.insert_text((72, 72), "Occupancy was reported at 82 percent for this period.")
    pdf.new_page().insert_text((72, 72), "Other page evidence.")
    pdf.save(source)
    pdf.close()
    page_text = "Occupancy was reported at 82 percent for this period."
    chunk = TextChunker().chunk_pages({1: page_text}, document_id=101,
                                      filename="private-a.pdf", source_type="text")[0]

    async def update_document():
        async with sessions() as db:
            item = await db.get(Document, 101)
            item.file_path = str(source)
            item.page_count = 2
            item.version_number = 7
            item.metadata_json = {"pages": [{"page_number": 1, "text": page_text,
                                               "text_blocks": [{"bbox": [72, 60, 290, 75], "text": page_text}]}]}
            await db.commit()
    asyncio.run(update_document())

    from app.rag.citations import CitationExtractor
    citation = CitationExtractor().extract_citations(
        "Use [Doc 101, Page 1] for the current report.",
        [{**chunk, "score": 0.92, "version_number": 7}],
    )[0]
    assert citation["version_number"] == 7

    response = client.get(
        f"/documents/101/citations/{chunk['chunk_id']}/preview?page=1&source_type=text",
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert response.status_code == 200
    assert response.headers["x-citation-highlight"] == "applied"
    highlighted = fitz.open(stream=response.content, filetype="pdf")
    annotations = list(highlighted[0].annots())
    assert len(annotations) == 1
    rect = highlighted.xref_get_key(annotations[0].xref, "Rect")[1]
    coordinates = [float(value) for value in rect.strip("[]").split()]
    assert len(coordinates) == 4
    assert coordinates[0] >= 60 and coordinates[0] < 320
    page_height = highlighted[0].rect.height
    assert page_height - coordinates[3] >= 55
    assert page_height - coordinates[1] < 90
    highlighted.close()

    ranged = client.get("/documents/101/preview?page=1", headers={
        "Authorization": f"Bearer {token_a}", "Range": "bytes=0-15",
    })
    assert ranged.status_code == 206
    assert ranged.headers.get("content-range", "").startswith("bytes 0-15/")

    denied = client.get(
        f"/documents/101/citations/{chunk['chunk_id']}/preview?page=1",
        headers={"Authorization": f"Bearer {token_b}"},
    )
    assert denied.status_code == 404

    repeated = fitz.open()
    repeated_page = repeated.new_page()
    repeated_page.insert_text((72, 72), page_text)
    repeated_page.insert_text((72, 120), page_text)
    repeated.new_page().insert_text((72, 72), "Other page evidence.")
    repeated.save(source)
    repeated.close()
    repeated_match = client.get(
        f"/documents/101/citations/{chunk['chunk_id']}/preview?page=1",
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert repeated_match.status_code == 200
    assert repeated_match.headers["x-citation-highlight"] == "unavailable"

    async def change_text():
        async with sessions() as db:
            item = await db.get(Document, 101)
            item.metadata_json = {"pages": [{"page_number": 1, "text": "Recognized by OCR but not present in PDF layer."}]}
            await db.commit()
    asyncio.run(change_text())
    stale_chunk = TextChunker().chunk_pages(
        {1: "Recognized by OCR but not present in PDF layer."}, document_id=101,
        filename="private-a.pdf", source_type="text",
    )[0]
    fallback = client.get(
        f"/documents/101/citations/{stale_chunk['chunk_id']}/preview?page=1",
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert fallback.status_code == 200
    assert fallback.headers["x-citation-highlight"] == "unavailable"
    page_only = client.get("/documents/101/citations/page/preview?page=2",
                           headers={"Authorization": f"Bearer {token_a}"})
    assert page_only.status_code == 200
    assert page_only.headers["x-citation-highlight"] == "unavailable"
    page_two = fitz.open(stream=page_only.content, filetype="pdf")
    assert "Other page evidence" in page_two[1].get_text()
    page_two.close()

    async def set_table_citation():
        async with sessions() as db:
            item = await db.get(Document, 101)
            item.metadata_json = {"pages": [{"page_number": 2, "text": "",
                                               "table_text": "Occupancy | 82 percent"}]}
            await db.commit()
    asyncio.run(set_table_citation())
    table_chunk = TextChunker().chunk_pages(
        {2: "Occupancy | 82 percent"}, document_id=101,
        filename="private-a.pdf", source_type="table",
    )[0]
    table_preview = client.get(
        f"/documents/101/citations/{table_chunk['chunk_id']}/preview?page=2&source_type=table",
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert table_preview.status_code == 200
    assert table_preview.headers["x-citation-highlight"] == "unavailable"
    table_pdf = fitz.open(stream=table_preview.content, filetype="pdf")
    assert "Other page evidence" in table_pdf[1].get_text()
    table_pdf.close()
