# Product upgrade implementation record

This is a progress record for the requested 15-feature upgrade. It distinguishes existing foundations from work completed in this change. “Partial” means the feature has a usable foundation but still misses one or more requirements in the product brief.

## Feature status

| # | Feature | Status | Tests / evidence | Changed or existing files | Remaining limitations |
|---|---|---|---|---|---|
| 1 | Interactive PDF citations and preview | Partially implemented | Existing citation tests; PDF preview route added | `app/api/routes/documents.py`, `app/rag/citations.py`, `app/ui/components/research_chat.py` | Opens the original PDF at a page and shows evidence text. Text bounding boxes/highlights and preview access through an authenticated UI session are not implemented. Table/text source type is preserved when retrieval provides it. |
| 2 | Persistent conversation history | Partially implemented | API routes and ownership queries; Streamlit list/create/search/rename/delete/reopen flow added | `app/database/models.py`, `app/api/routes/conversations.py`, `app/api/routes/research.py`, `app/ui/pages/6_Conversations.py`, `app/ui/pages/3_Research_Chat.py` | CRUD, search, saved message/citation display, selected scope, and owner checks exist. Saved turns continue through Research Chat when auth is enabled. |
| 3 | Streaming responses and job progress | Partially implemented | Existing background index job tests and UI status polling | `app/rag/index_jobs.py`, `app/ui/pages/3_Research_Chat.py` | Index jobs are durable and report actual states. Token streaming, resumable research jobs after generation starts, and a full UI progress state machine remain unimplemented. `STREAMING_ENABLED` is reserved and currently has no effect. |
| 4 | Answer feedback | Partially implemented | Persistence and duplicate checks; answer-level Streamlit buttons added | `app/database/models.py`, `app/api/routes/conversations.py`, `app/ui/components/research_chat.py` | Authenticated feedback is stored with category/comment/trace and one submission per user/message. Editing feedback and dashboard reporting are pending. |
| 5 | Evidence-based abstention | Partially implemented | Existing `tests/test_chat_rag.py`, `tests/test_rag_workflow.py`, and completeness/citation tests | `app/rag/qa_chain.py`, `app/rag/answer_completeness.py` | Existing no-evidence abstention, citation filtering, and comparison completeness guards remain. Calibrated evidence coverage, systematic conflicting-value gating, and the full requested regression matrix remain pending. Similarity is not calibrated correctness. |
| 6 | Hybrid search | Partially implemented | Existing retrieval-strategy artifacts and retrieval tests | `app/rag/retriever.py`, `app/config.py` | Existing dense plus lexical RRF behavior is now switchable with `HYBRID_SEARCH_ENABLED`; dense-only remains available. A fresh side-by-side benchmark with Recall@5, passage/table recall, MRR/NDCG, false additions, and latency was not run in this change. |
| 7 | Reranking | Partially implemented | Optional code path with fail-open fallback; no model weights loaded | `app/rag/retriever.py`, `app/config.py` | A cached optional Sentence Transformers cross-encoder can rerank a bounded candidate set. Model resource evaluation and benchmark comparison remain pending; the default is off and no weights are downloaded at startup. |
| 8 | Multi-document reasoning | Partially implemented | Existing comparison/completeness/retrieval tests | `app/rag/qa_chain.py`, `app/rag/answer_completeness.py`, `app/rag/comparison.py` | Scoped multi-document retrieval and paper comparison already exist. Explicit decomposition, version-aware conflict resolution, and full new regression coverage remain pending. `MULTI_DOCUMENT_REASONING_ENABLED` is reserved and currently has no effect. |
| 9 | Document comparison | Partially implemented | Existing comparison and source provenance tests | `app/rag/comparison.py`, `app/api/routes/research.py` | Existing aspect comparison cites source pages. Version-to-version table/numeric change classification and side-by-side UI remain pending. |
| 10 | Structured extraction and Excel export | Partially implemented | Existing `tests/test_extraction.py`, `tests/test_export_workflow.py` | `app/ai/extraction_chain.py`, `app/export/excel_exporter.py`, `app/api/routes/exports.py` | Existing extraction, provenance, validation, conflict, and multi-sheet export are retained. Asynchronous extraction job progress and richer extraction schema controls remain pending. |
| 11 | Authentication and roles | Partially implemented | New password/token tests; login/admin APIs and a shared Streamlit sign-in gate | `app/security.py`, `app/api/routes/auth.py`, `scripts/create_admin.py`, `app/main.py`, `app/ui/auth.py`, `app/ui/api_requests.py` | PBKDF2 password hashes, signed 8-hour bearer tokens, admin/editor/viewer roles, controlled admin creation, and UI login/logout exist. `AUTH_ENABLED` defaults false for compatibility; token revocation/rate limiting and secure deployment defaults remain pending. |
| 12 | Document permissions | Partially implemented | Permission persistence and checks on listing, research, metadata, preview, and share routes | `app/access.py`, `app/database/models.py`, `app/api/routes/documents.py`, `app/api/routes/research.py` | Owner/share grants and backend filtering on core read/retrieval paths exist. Extraction, review, export, summary, comparison, and every indirect access path still need authorization retrofits. Legacy ownerless documents remain visible after auth is enabled. |
| 13 | Evaluation and monitoring dashboard | Partially implemented | Existing evaluation runner/reports and UI page | `app/ui/pages/5_Evaluation.py`, `evaluation/` | Offline retrieval/QA metrics and operational trace logs exist. Dashboard filters, feedback metrics, deeper index/cache/job metrics, and a refreshed strategy comparison are pending. |
| 14 | Document versioning | Partially implemented | Additive migration and content hashing compile; no version workflow tests yet | `app/database/models.py`, `app/database/session.py`, `app/api/routes/documents.py` | Document rows gain logical ID, version, hash, current flag, and owner fields. Uploading a replacement does not yet identify the logical document, increment a version, keep current/history semantics, or expose version comparison. |
| 15 | Audit logs and operational analytics | Partially implemented | Audit event schema and selected actions wired; no full audit tests yet | `app/database/models.py`, `app/api/routes/auth.py`, `app/api/routes/conversations.py`, `app/api/routes/documents.py` | Security event table is separate from debug logs; login/logout, user, conversation, permission, deletion, and feedback actions are recorded. Upload/view/export/research/compare/index events, administrator filters, and retention tooling remain pending. |

## Safe database changes

On SQLite startup, a pre-upgrade backup is created beside an existing database before additive document columns are applied. New entities are created with SQLAlchemy metadata. No existing database, document, vector index, or evaluation artifact was intentionally reset or deleted. Restore by stopping the application and copying the selected adjacent backup over the configured database file. A backup-retention and cleanup policy still needs an operator decision.

## API additions

- `POST /api/auth/login`, `POST /api/auth/logout`, `POST /api/auth/users` (admin only)
- `GET/POST /api/conversations`, `GET/PATCH/DELETE /api/conversations/{id}`
- `POST /api/conversations/{id}/messages/{message_id}/feedback`
- `GET /api/documents/{id}/preview?page=...`
- `POST/DELETE /api/documents/{id}/permissions/...`
- `POST /api/research/ask` accepts optional `conversation_id` for persistent turns

## Current verification

The final offline test run passed: **199 passed, 133 warnings**. Python compilation completed successfully. `git diff --check` completed successfully. The warnings are existing Pydantic configuration and naive-UTC deprecations; no test failure or live provider call occurred.

Evaluation reports already in `evaluation/` are historical artifacts and were not regenerated. No new retrieval-quality or latency claim is made by this implementation record.
