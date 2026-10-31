# DocuMind-AI

**Intelligent Document Processing & Research Platform**

DocuMind-AI is an AI-powered platform for extracting structured data from PDFs, validating information, detecting conflicts across documents, and conducting RAG-based research with evidence-grounded answers.

## Features

- **PDF Ingestion**: Extract text, tables, and OCR from PDF documents
- **AI Extraction**: Convert unstructured PDF data into structured JSON using Groq LLMs
- **Validation**: Schema validation, data quality checks, and cross-document conflict detection
- **RAG Research**: Ask questions across authorized documents with page citations, version-aware PDF previews, and supporting evidence
- **Persistent conversations**: Search, resume, rename, and delete saved research conversations
- **Paper Comparison**: Compare authorized documents or versions and reopen saved, cited comparison history
- **Human Review**: Approve, edit, or reject extracted data with full audit trails
- **Excel and CSV Export**: Download structured extraction results with source and review provenance
- **Next.js Web App**: Multi-user SaaS UI (`web/`) with Supabase Auth, workspaces, and role-based access control

## Quick Start

This project is now a monorepo: a **Next.js** web app (`web/`), a **Supabase**
backend (Postgres + Auth + Storage + RLS), and the **FastAPI** AI service (`app/`).

See **[doc/SETUP.md](doc/SETUP.md)** for the full, ordered setup (Supabase
migrations → web env → FastAPI env → run/verify). The FastAPI service is started with:

```powershell
cd C:\DocuMind-AI
.\.venv-1\Scripts\Activate.ps1

Copy-Item .env.example .env
# Edit .env and replace the GROQ_API_KEY placeholder with your own key.
# Never commit .env or paste its contents into logs or issue reports.

python scripts\setup_database.py
```

Start the FastAPI AI service (the web UI runs from `web/`; see doc/SETUP.md):

```powershell
cd C:\DocuMind-AI
.\.venv-1\Scripts\Activate.ps1
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

The launcher is also available with `python run.py`.

Runtime configuration uses these variable names: `GROQ_API_KEY`, `GROQ_MODEL`, `DATABASE_URL`, `EMBEDDING_MODEL`, `UPLOAD_DIR`, `PROCESSED_DIR`, `VECTOR_INDEX_DIR`, `EXPORT_DIR`, `API_HOST`, `API_PORT`, `DEBUG`, the `SUPABASE_*` settings, and `FRONTEND_ORIGIN` (see `.env.example`). Supabase Postgres is the only supported database. A Groq key is needed for structured extraction and generated research answers, but not PDF upload/processing. The Sentence Transformers model named by `EMBEDDING_MODEL` is needed for indexing and retrieval.

### Authentication, tenancy, and schema

Every API route except `/health` requires a Supabase access token (`Authorization: Bearer <token>`); `app/core/security.py` verifies it against the project JWKS (or the legacy HS256 secret). Callers can reach documents they own or that belong to a workspace they are a member of; editing requires ownership or an owner/admin/editor workspace role. Out-of-scope resources return `404`. Accounts, sign-in, and sharing are handled by Supabase Auth and workspaces in the Next.js app; there are no local passwords. Authorization denials and key product actions are written to `public.audit_events`.

The schema is owned by the numbered migrations in `supabase/migrations/`; the API never creates tables. `0006_research_features.sql` adds document versioning, extraction templates, conversation provenance and feedback, saved comparisons, durable research jobs, and audit events. Production startup (`ENVIRONMENT=production`) fails closed unless `DEBUG=false`, `API_WORKERS=1`, JWT verification is configured, and `FRONTEND_ORIGIN` lists explicit HTTPS origins.

Version APIs are under `/api/documents/{document_id}/versions`. Each version is a separate document row; citations keep that stable document ID, and only the active version is used for research by default.

Hybrid dense/lexical reciprocal-rank fusion was already active in the repository and remains enabled by default; set `HYBRID_SEARCH_ENABLED=false` to measure dense-only behavior. `RERANKER_ENABLED=true` attempts to load the optional local cross-encoder configured by `RERANKER_MODEL`; the application falls back to the existing ranking if initialization fails. The first run may need model weights already cached or explicitly downloaded. Reranking is off by default.

New API groups include `/api/auth`, `/api/conversations`, owner-scoped `/api/research/comparisons`, citation previews under `/api/documents/{id}/citations/{source_id}/preview`, and CSV/XLSX exports. See the [evidence-grounded upgrade progress report](doc/evidence_grounded_upgrade_progress.md) for tested scope, benchmark results, and remaining limitations; the earlier [product upgrade record](doc/product_upgrade_progress.md) and [security audit](doc/security_audit.md) document related implementation history.

Requests uses separate connect and read timeouts. These are not strict overall wall-clock deadlines: the read timeout limits the wait between response bytes, and a timeout does not cancel synchronous backend work already started. Check document status or the current research result before resubmitting.

When a research question needs a new corpus index, `POST /api/research/ask` returns HTTP `202` with a `job_id`, `catalog_hash`, and `status_url`. Poll `GET /api/research/index-jobs/{job_id}` until `status` is `completed`; failed and interrupted builds are reported explicitly. The Research Chat keeps the original question, selected document IDs, and conversation context while it waits, then submits that question once after the exact index version is ready. A request that times out before receiving `202` is still ambiguous and is never automatically retried.

In development, the API docs are at http://127.0.0.1:8000/docs (disabled in production) and the web app is at http://localhost:3000.

## Manual end-to-end smoke checklist

1. Upload a non-private PDF in **Documents**. Confirm status `completed` and the expected page count. Confirm page text/tables are persisted under the document's `metadata_json.pages` (page records are stored in `public.document_pages`).
2. Run structured extraction with a configured Groq key. Check extracted fields, source filename/page/snippet provenance, and visible missing/invalid field findings.
3. Extract two documents that make competing claims about the same entity and field. In **Extraction Review**, inspect both source claims and resolve only through an explicit decision. Confirm the original values remain unchanged.
4. Export the reviewed document or a batch. Open the downloaded `.xlsx` and check Summary, Records, Source References, Validation, Conflicts, and Source Documents sheets; compare original and reviewed values.
5. In **Research Chat**, ask a question across at least two completed documents. Check that each citation filename/page corresponds to a displayed evidence snippet. Ask an unsupported question and confirm the response says the available documents do not establish it.
6. In **Paper Comparison**, select authorized current documents or two versions. Check cited aspect findings, inspect the version text diff, reopen the saved comparison, and verify its source versions.

Automated offline coverage for these steps is in `tests/test_document_processor.py`, `tests/test_extraction_provenance.py`, `tests/test_conflicts.py`, `tests/test_export_workflow.py`, and `tests/test_rag_workflow.py`. These tests mock provider calls and embeddings. They do not verify a live Groq account or browser interaction.

## Evaluation

The base benchmark remains separate from the evidence-grounded synthetic fixtures. Dense and hybrid modes were measured independently on a 28-question field-aware generalization set and a 19-question paraphrase set; their label sets were not merged. Results show no recall gain from hybrid, and reranking was not measured because no cross-encoder checkpoint was locally cached. See the [comparison artifact](evaluation/strategy-comparison.evidence-grounded-20261030.json), [evaluation instructions](evaluation/README.md), and [full methodology and limitations](doc/evidence_grounded_upgrade_progress.md). Private PDFs in `data/` were not used as benchmark sources.

## Runtime prerequisites and limitations

- OCR fallback requires the Tesseract executable installed and discoverable on `PATH`; the Python `pytesseract` package alone is not the OCR engine.
- The configured Sentence Transformers model must already be cached or downloaded on first use. The audit did not download model files.
- No live UI/API smoke test, OCR run against a system Tesseract binary, model download, or paid Groq request was performed as part of the offline test suite. Run the manual checklist locally when these prerequisites are configured.
```

- **API**: http://localhost:8000/docs
- **Web app**: http://localhost:3000

## Architecture

- **Frontend**: Next.js 14 (App Router, TypeScript) + Supabase SSR
- **Auth / DB / Storage / Realtime**: Supabase (Postgres with Row Level Security)
- **AI service**: FastAPI + SQLAlchemy + LangGraph (Python)
- **AI / LLM**: Groq
- **RAG**: Sentence Transformers + FAISS (chunk embeddings also persist to pgvector)
- **Export**: OpenPyXL

## Project Structure

See the full directory layout in the project root.

## Current status

This repository is being transformed from a single-user FastAPI + Streamlit MVP
into a secure multi-user SaaS. Implemented and **verified in this repo**:

- **Security/tenancy foundation (code):** version-controlled Supabase migrations
  (`supabase/migrations/`) defining users/profiles, personal + team workspaces,
  memberships, invitations, documents, chunks (pgvector), chats, papers, sections,
  versions, citations, comments, notifications, activity, jobs, and an admin audit
  log — with Row Level Security on every private table, private Storage policies,
  Realtime, and security-definer RPCs (`create_workspace`, `accept_invitation`,
  `transfer_workspace_ownership`, `record_admin_access`).
- **Backend auth (verified):** Supabase JWT verification in `app/core/security.py`,
  a protected reference endpoint `/api/auth/me`, narrowed CORS, and passing tests
  (`tests/test_security.py`, `tests/test_auth_reference.py`).
- **Next.js app (builds):** `web/` compiles and builds clean (`tsc --noEmit` and
  `next build`, 19 routes) with Supabase SSR auth, protected routes, dashboard,
  document library + private-storage upload, and an evidence chat proxying to FastAPI.

**Not yet done / requires your infrastructure:** running the Supabase migrations
against a real project (no provisioned project/keys here), running the
Postgres-backed test suite (`TEST_DATABASE_URL`) against those migrations, the full paper-authoring wizard/editor with PDF/DOCX/
LaTeX export, live realtime CRDT collaboration, and the browser/E2E security
isolation tests. These are tracked as the next phases.

## License

MIT
