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
- **Streamlit UI**: Interactive dashboard for all operations

## Quick Start

Use the existing virtual environment from PowerShell:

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
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

```powershell
# Window 2: Streamlit frontend
cd C:\DocuMind-AI
.\.venv-1\Scripts\Activate.ps1
python -m streamlit run app/ui/Home.py --server.port 8501
```

The combined launcher is also available with `python run.py`.

Runtime configuration uses these variable names: `GROQ_API_KEY`, `GROQ_MODEL`, `DATABASE_URL`, `EMBEDDING_MODEL`, `UPLOAD_DIR`, `PROCESSED_DIR`, `VECTOR_INDEX_DIR`, `EXPORT_DIR`, `API_HOST`, `API_PORT`, `DEBUG`, and the bounded Streamlit request timeouts `API_CONNECT_TIMEOUT_SECONDS`, `API_UPLOAD_READ_TIMEOUT_SECONDS`, `API_RESEARCH_READ_TIMEOUT_SECONDS`, and `API_SUMMARIZE_READ_TIMEOUT_SECONDS`. The UI uses separate connection/read limits; defaults are 5/180 seconds for uploads, 5/90 for questions, and 5/120 for summaries. A read timeout does not cancel synchronous work already started by the backend, so check the document list or existing result before resubmitting. SQLite is the default database. A Groq key is needed for structured extraction and generated research answers, but not PDF upload/processing. The Sentence Transformers model named by `EMBEDDING_MODEL` is needed for indexing and retrieval.

### Authentication and safe schema upgrades

Local development retains the single-user workflow with `ENVIRONMENT=development` and `AUTH_ENABLED=false`. Production requires `ENVIRONMENT=production`, `AUTH_ENABLED=true`, `DEBUG=false`, `API_WORKERS=1`, a random `AUTH_TOKEN_SECRET` of at least 32 characters, and explicit non-wildcard `CORS_ALLOWED_ORIGINS` (HTTPS origins except localhost). Startup fails closed if these checks fail. Production API routes require bearer authentication. There is no public registration. Login is `POST /api/auth/login`; administrators create accounts with `POST /api/auth/users`. Roles are Admin (all documents and user/audit administration), Editor (owned documents plus documents shared with editor permission; can edit, export, review, and share owned documents), and Viewer (owned documents plus explicitly shared documents; read, preview, research, and export). Owners retain access after sharing. A grant on any version applies to the complete logical version family, and revoking from any version removes the grant family-wide. Tokens last eight hours; logout and role/deactivation changes revoke existing tokens. Passwords use salted PBKDF2-SHA256 hashes; the Streamlit client keeps the token in session state and sends it as a bearer header.

On SQLite startup, the application takes a timestamped copy of an existing database before applying versioned additive migrations and creating new tables. Backups use the adjacent `*.pre-upgrade-*.bak` naming pattern. Keep the application stopped before manual restoration: copy the chosen backup over the database file, then restart. Uploads, existing document records, vector generations, and evaluation artifacts are not cleared by the migration. Legacy records with no owner are inaccessible to regular authenticated users and can only be managed by an administrator until ownership is assigned. The migration does not rebuild legacy tables to add every new foreign-key constraint; see [security audit](doc/security_audit.md) for the exact remaining database and deployment limitations.

The schema v2 migration records valid legacy `documents.owner_id` values in the FK-backed `document_ownership` registry. It does not infer ownership for NULL or dangling owner IDs; those documents remain admin-only. Admins can review `GET /api/documents/legacy/unassigned` and assign an active account with `POST /api/documents/legacy/{document_id}/assign-owner`. Assignments are audited. The historical `documents.owner_id` column remains as a compatibility mirror because SQLite cannot add a foreign key to it in place; the registry is the canonical constrained relationship.

Version APIs are under `/api/documents/{document_id}/versions`: create with multipart `POST`, list with `GET`, inspect details/PDF with `GET /{version_id}` and `/file`, read a diff with `GET /{version_a}/compare/{version_b}`, and save it to comparison history with `POST` on that route. Activate a processed version with `POST /{version_id}/activate`. Each version is a separate document row and file; citations keep that stable document ID. Family permissions apply to every version and revoking a grant from any version removes the family grant. Only the active version is indexed by default. Activating another version changes the corpus fingerprint so the next research request rebuilds the index. Failed/unprocessed uploads remain non-current and do not displace a successful version.

Login throttling uses a durable SQLite fixed window: 10 attempts per normalized account and 30 attempts per client IP in 5 minutes. Counters are opaque HMAC digests in the database, survive process restarts, and expire lazily; a successful login resets the account counter, while the IP counter remains until its window expires. This is a bounded cooldown, not a permanent account lock.

Hybrid dense/lexical reciprocal-rank fusion was already active in the repository and remains enabled by default; set `HYBRID_SEARCH_ENABLED=false` to measure dense-only behavior. `RERANKER_ENABLED=true` attempts to load the optional local cross-encoder configured by `RERANKER_MODEL`; the application falls back to the existing ranking if initialization fails. The first run may need model weights already cached or explicitly downloaded. Reranking is off by default.

New API groups include `/api/auth`, `/api/conversations`, owner-scoped `/api/research/comparisons`, citation previews under `/api/documents/{id}/citations/{source_id}/preview`, and CSV/XLSX exports. See the [evidence-grounded upgrade progress report](doc/evidence_grounded_upgrade_progress.md) for tested scope, benchmark results, and remaining limitations; the earlier [product upgrade record](doc/product_upgrade_progress.md) and [security audit](doc/security_audit.md) document related implementation history.

Requests uses separate connect and read timeouts. These are not strict overall wall-clock deadlines: the read timeout limits the wait between response bytes, and a timeout does not cancel synchronous backend work already started. Check document status or the current research result before resubmitting.

When a research question needs a new corpus index, `POST /api/research/ask` returns HTTP `202` with a `job_id`, `catalog_hash`, and `status_url`. Poll `GET /api/research/index-jobs/{job_id}` until `status` is `completed`; failed and interrupted builds are reported explicitly. The Research Chat keeps the original question, selected document IDs, and conversation context while it waits, then submits that question once after the exact index version is ready. A request that times out before receiving `202` is still ambiguous and is never automatically retried.

Index freshness checks and builds run on a dedicated single-worker thread executor. This preserves the ASGI event loop for health, document-status, and job-status requests. A SQLite active-job unique index coalesces the same corpus fingerprint across processes, and an exclusive database runtime lease prevents a second API process from starting builders or marking a live job abandoned. The supported deployment uses exactly one API worker (`API_WORKERS=1`); direct `uvicorn --workers N` configurations above one fail at startup when workers contend for the lease. `run.py` uses reload only in development and starts one configured worker. Graceful shutdown marks that process's builds interrupted and releases the lease; a later process checks the previous host/PID before recovery. If the host differs or the PID is still alive, startup fails closed for operator review. Index generations use immutable index/metadata files and a manifest replacement as the publication point; previous snapshots are retained so a failed publication cannot destroy the last known-good pair.

In development, the API docs are at http://127.0.0.1:8000/docs and the UI is at http://127.0.0.1:8501. API docs are disabled in production.

## Manual end-to-end smoke checklist

1. Upload a non-private PDF in **Documents**. Confirm status `completed` and the expected page count. Confirm page text/tables are persisted under the document's `metadata_json.pages` (the uploaded document endpoint returns status and page count; page records are stored in SQLite).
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
- **UI**: http://localhost:8501

## Architecture

- **Backend**: FastAPI + SQLAlchemy + LangGraph
- **AI**: Groq API (Llama 3.1)
- **RAG**: Sentence Transformers + FAISS
- **Frontend**: Streamlit
- **Export**: OpenPyXL

## Project Structure

See the full directory layout in the project root.

## License

MIT
