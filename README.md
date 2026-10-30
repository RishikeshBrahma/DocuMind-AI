# DocuMind-AI

**Intelligent Document Processing & Research Platform**

DocuMind-AI is an AI-powered platform for extracting structured data from PDFs, validating information, detecting conflicts across documents, and conducting RAG-based research with evidence-grounded answers.

## Features

- **PDF Ingestion**: Extract text, tables, and OCR from PDF documents
- **AI Extraction**: Convert unstructured PDF data into structured JSON using Groq LLMs
- **Validation**: Schema validation, data quality checks, and cross-document conflict detection
- **RAG Research**: Ask questions across your document corpus with page-level citations
- **Paper Comparison**: Compare research papers side-by-side
- **Human Review**: Approve, edit, or reject extracted data with full audit trails
- **Excel Export**: Download structured data as formatted Excel files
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

Start the backend and UI in separate PowerShell windows from `C:\DocuMind-AI`:

```powershell
# Window 1: FastAPI backend
cd C:\DocuMind-AI
.\.venv-1\Scripts\Activate.ps1
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```powershell
# Window 2: Streamlit frontend
cd C:\DocuMind-AI
.\.venv-1\Scripts\Activate.ps1
python -m streamlit run app/ui/Home.py --server.port 8501
```

The combined launcher is also available with `python run.py`.

Runtime configuration uses these variable names: `GROQ_API_KEY`, `GROQ_MODEL`, `DATABASE_URL`, `EMBEDDING_MODEL`, `UPLOAD_DIR`, `PROCESSED_DIR`, `VECTOR_INDEX_DIR`, `EXPORT_DIR`, `API_HOST`, `API_PORT`, `DEBUG`, and the bounded Streamlit request timeouts `API_CONNECT_TIMEOUT_SECONDS`, `API_UPLOAD_READ_TIMEOUT_SECONDS`, `API_RESEARCH_READ_TIMEOUT_SECONDS`, and `API_SUMMARIZE_READ_TIMEOUT_SECONDS`. The UI uses separate connection/read limits; defaults are 5/180 seconds for uploads, 5/90 for questions, and 5/120 for summaries. A read timeout does not cancel synchronous work already started by the backend, so check the document list or existing result before resubmitting. SQLite is the default database. A Groq key is needed for structured extraction and generated research answers, but not PDF upload/processing. The Sentence Transformers model named by `EMBEDDING_MODEL` is needed for indexing and retrieval.

Requests uses separate connect and read timeouts. These are not strict overall wall-clock deadlines: the read timeout limits the wait between response bytes, and a timeout does not cancel synchronous backend work already started. Check document status or the current research result before resubmitting.

When a research question needs a new corpus index, `POST /api/research/ask` returns HTTP `202` with a `job_id`, `catalog_hash`, and `status_url`. Poll `GET /api/research/index-jobs/{job_id}` until `status` is `completed`; failed and interrupted builds are reported explicitly. The Research Chat keeps the original question, selected document IDs, and conversation context while it waits, then submits that question once after the exact index version is ready. A request that times out before receiving `202` is still ambiguous and is never automatically retried.

Index freshness checks and builds run on a dedicated single-worker thread executor. This preserves the ASGI event loop for health, document-status, and job-status requests and coalesces callers for the same corpus fingerprint. The current launch configuration runs one API worker; each API process owns its job manager and executor. Jobs are recorded in the existing SQLite database, and pending/running jobs found after restart are marked `interrupted` so a later request can safely enqueue the current corpus version again. Index generations use immutable index/metadata files and a manifest replacement as the publication point; previous snapshots are retained so a failed publication cannot destroy the last known-good pair.

The API docs are at http://127.0.0.1:8000/docs and the UI is at http://127.0.0.1:8501.

## Manual end-to-end smoke checklist

1. Upload a non-private PDF in **Documents**. Confirm status `completed` and the expected page count. Confirm page text/tables are persisted under the document's `metadata_json.pages` (the uploaded document endpoint returns status and page count; page records are stored in SQLite).
2. Run structured extraction with a configured Groq key. Check extracted fields, source filename/page/snippet provenance, and visible missing/invalid field findings.
3. Extract two documents that make competing claims about the same entity and field. In **Extraction Review**, inspect both source claims and resolve only through an explicit decision. Confirm the original values remain unchanged.
4. Export the reviewed document or a batch. Open the downloaded `.xlsx` and check Records, Validation, Conflicts, and Source Documents sheets.
5. In **Research Chat**, ask a question across at least two completed documents. Check that each citation filename/page corresponds to a displayed evidence snippet. Ask an unsupported question and confirm the response says the available documents do not establish it.
6. In **Paper Comparison**, check methods, datasets, reported results, and limitations. Unsupported items should say “Not reported”; supported claims should show source pages.

Automated offline coverage for these steps is in `tests/test_document_processor.py`, `tests/test_extraction_provenance.py`, `tests/test_conflicts.py`, `tests/test_export_workflow.py`, and `tests/test_rag_workflow.py`. These tests mock provider calls and embeddings. They do not verify a live Groq account or browser interaction.

## Evaluation

No sample PDF was available in `evaluation/datasets` when this dataset was audited. There are PDFs in local `data/`, but they may be private uploads and were not copied into the benchmark or inspected for labeling. `evaluation/ground_truth.json` therefore has no labeled records, and the metrics are correctly reported as unavailable until manually verified labels and prediction outputs are added. See [evaluation/README.md](evaluation/README.md) for the schema, metric definitions, and commands.

## Runtime prerequisites and limitations

- OCR fallback requires the Tesseract executable installed and discoverable on `PATH`; the Python `pytesseract` package alone is not the OCR engine.
- The configured Sentence Transformers model must already be cached or downloaded on first use. The audit did not download model files.
- No live UI/API smoke test, OCR run against a system Tesseract binary, model download, or paid Groq request was performed as part of the offline test suite. Run the manual checklist locally when these prerequisites are configured.
```

- **API**: http://localhost:8000/docs
- **UI**: http://localhost:8501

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
against a real project (no provisioned project/keys here), applying auth +
per-user ownership to every remaining FastAPI AI router and migrating its SQLite
persistence onto Postgres, the full paper-authoring wizard/editor with PDF/DOCX/
LaTeX export, live realtime CRDT collaboration, and the browser/E2E security
isolation tests. These are tracked as the next phases.

## License

MIT
