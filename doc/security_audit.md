# Security audit and authorization completion

**Scope:** FastAPI, Streamlit API calls, document authorization, RAG, indexing jobs, conversations, review, exports, audit records, version management, rate limiting, and SQLite schema changes in this repository. This is an implementation and regression-test report, not a penetration-test certification.

## Findings and fixes

| Finding | Root cause | Change |
|---|---|---|
| Auth was opt-in with no production-mode guard. | Development compatibility settings could be carried into a deployed server. | `ENVIRONMENT=production` now requires enabled auth, a non-placeholder signing secret of at least 32 characters, `DEBUG=false`, and explicit HTTPS CORS origins; API docs are disabled. |
| Authentication and authorization were inconsistent across API workflows. | Resource checks were implemented route by route or were missing. | Added signed, expiring bearer tokens with password hashing, active-account/role/token-version validation, logout and role-change revocation; centralized document access helpers and denial audit events. |
| Document IDs could be substituted across users. | Several repository queries and routes used global document/extraction lists. | Lists, metadata/status, preview, extraction/review, conflicts, research, comparisons, exports, and conversation citations now validate caller scope. Private-resource denials return 404. |
| RAG candidates could cross document boundaries. | Retrieval and related evidence paths needed a caller-specific document filter. | Authorized IDs flow into retrieval before results reach the model; table/hybrid/rerank paths use the same scope, citation IDs are checked before response, and access is revalidated after generation. |
| Index status and conversation records needed ownership checks. | Job IDs and conversation IDs are client-addressable. | Jobs record requester IDs and document scope; status checks ownership and current access. Conversations are owner-scoped and responses suppress historical content/citations whose source is no longer visible. |
| Export and source file responses needed path/scope checks. | Generated paths and source URLs can be manipulated or opened without UI credentials. | Exports validate every selected document and constrain downloads to the configured export directory. Streamlit requests now pass bearer tokens, including source PDF fetches. |
| SQL debug output could expose bind data. | Engine SQL echo logs parameters. | SQL echo is disabled; application operation logs contain request metadata and failure classes, not prompts or document content. |
| Existing SQLite tables need additive security fields. | `create_all` does not add columns or indexes to existing tables. | Timestamped adjacent backup precedes migration. Version 1 adds fields/indexes; version 2 backfills only valid recorded owner IDs into an FK-backed ownership registry, records migration counts, and creates uniqueness constraints for versions and active index jobs. NULL/dangling owners remain restricted. |

## Role and document permission matrix

| Identity | Read/preview/research/export | Edit/review/extract/delete | Share/revoke | Admin/users/audit/index rebuild |
|---|---|---|---|---|
| Admin | All documents, including legacy ownerless records | All documents | All documents | Yes; admin audit views and job access are audited |
| Editor who owns the document | Yes | Yes | Yes | No |
| Editor with explicit `editor` grant | Yes | Yes | No | No |
| Editor with explicit `viewer` grant | Yes | No | No | No |
| Viewer who owns the document | Yes | No | No | No |
| Viewer with explicit `viewer` or `editor` grant | Yes | No | No | No |
| Unauthenticated / no grant | No | No | No | No |

Sharing does not change ownership. A grant on any version applies to its complete logical document family, and revoking from any family version removes the grant family-wide. Legacy records with no valid recorded owner are admin-only until explicitly assigned. In development with `AUTH_ENABLED=false`, the existing single-user compatibility path is intentionally unrestricted and must not be exposed as a multi-user deployment.

## API authorization matrix

All `/api/*` endpoints require a valid bearer token when `AUTH_ENABLED=true` (required in production). `OPTIONS` preflight and login are the only middleware exceptions. The `/health` endpoint is public and returns service health only. When authentication is disabled in development, middleware does not authenticate requests; document helpers retain the legacy unrestricted behavior.

| Route | Access rule with auth enabled |
|---|---|
| `POST /api/auth/login` | Public; generic credential errors and SQLite-backed account/IP rate limits |
| `POST /api/auth/logout` | Authenticated; revokes current token version for the account |
| `GET/POST /api/auth/users`, `PATCH /api/auth/users/{id}` | Admin only |
| `GET /api/auth/audit` | Admin only |
| `POST /api/documents/upload` | Editor or admin; new document is owned by caller |
| `GET /api/documents/legacy/unassigned` | Admin only; lists ownerless/dangling-owner documents without file paths or content |
| `POST /api/documents/legacy/{id}/assign-owner` | Admin only; explicit assignment to an active account, audited |
| `GET /api/documents/` | Authenticated; returns only caller-visible documents |
| `GET /api/documents/{id}`, `/status`, `/preview` | Owner, explicit share, or admin; preview audits page access |
| `DELETE /api/documents/{id}` | Owner-editor or admin; a shared editor cannot delete another owner’s document |
| `POST /api/documents/{id}/permissions`, `DELETE .../permissions/{user_id}` | Owner-editor or admin; target account and permission validated |
| `POST /api/documents/{id}/versions` | Owning editor or admin; stores a new file and stable document ID; only successful processing activates it |
| `GET /api/documents/{id}/versions` | Owner, family-shared user, or admin |
| `GET /api/documents/{id}/versions/{version_id}` and `/file` | Caller must access parent and exact family version; citations retain that version's document ID |
| `GET /api/documents/{id}/versions/{a}/compare/{b}` | Caller must access parent and both versions |
| `POST /api/documents/{id}/versions/{version_id}/activate` | Owning editor or admin; failed/unprocessed versions cannot be activated |
| `POST /api/extraction/{id}/extract` | Owner-editor, shared editor, or admin |
| `GET /api/extraction/{id}/results` | Owner, shared user, or admin |
| `GET /api/review/{id}` | Owner, shared user, or admin |
| `POST /api/review/{id}/approve`, `/reject`; `PUT /api/review/{id}/edit` | Owner-editor, shared editor, or admin |
| `GET /api/review/{id}/audit` | Owner-editor or admin |
| `GET /api/validation/{id}/issues` | Owner, shared user, or admin |
| `POST /api/validation/conflicts` | Authenticated; every requested document must be visible |
| `POST /api/validation/conflicts/{id}/resolve` | Must have edit access to every claim document |
| `POST /api/research/ask`, `/compare`, `/summarize` | Authenticated; every selected source document must be visible; output citations are checked |
| `GET /api/research/comparisons`, `GET/DELETE /api/research/comparisons/{id}` | Comparison owner only; list/read/delete revalidate access to every source document and hide history when access is revoked |
| `GET/POST /api/documents/{id}/versions/{a}/compare/{b}` | Caller must access the parent and both exact versions; `GET` is read-only and `POST` persists an owner-scoped comparison snapshot |
| `POST /api/research/index` | Admin only |
| `GET /api/research/index-jobs/{id}` | Requesting user whose current access still covers the job scope; admin access audited |
| `GET /api/exports/{id}/excel`, `/api/exports/batch/excel` | Authenticated; every requested document must be visible |
| `POST /api/conversations`, `GET /api/conversations`, `GET/PATCH/DELETE /api/conversations/{id}` | Authenticated; conversation owner only |
| `POST /api/conversations/{id}/messages/{message_id}/feedback` | Conversation owner; message and source access are revalidated |

## Protected data paths

- Central authorization is in `app/access.py`; denied document/scope and role operations are recorded before returning an error.
- Dense retrieval takes a document ID filter. Hybrid results, reranking, table retrieval, and model context use the same authorized scope. Unauthorized result provenance fails closed. The checked integration test verifies a second owner’s secret text does not enter the answer model prompt.
- Research scope is checked before index/model work, and rechecked before returning generated output. Index jobs preserve both initiating user IDs and the exact document scope; revoking a grant invalidates subsequent status access for non-admin users.
- Conversation serialization filters document IDs and citations against current access. If an assistant response has a missing or inaccessible source, the response body is withheld rather than exposing historical text without its evidence scope.
- Export paths must resolve directly under `EXPORT_DIR`. Export content is generated only from authorized source documents.
- Passwords use salted PBKDF2-SHA256. Tokens are HMAC signed, expire after eight hours, and include a revocable token version. API responses omit hashes. Secrets and document/prompt content are not deliberately added to security audit metadata.

## Database migration and audit storage

The migration is versioned through `schema_migrations` and additive. On startup, an existing SQLite file is copied to an adjacent `*.pre-upgrade-*.bak` before schema changes. Version 2 copies only valid, pre-existing `documents.owner_id` relationships into `document_ownership`, whose `document_id`, `owner_id`, and `assigned_by` have database foreign keys. It clears dangling legacy owner IDs so they cannot accidentally grant access, and leaves truly ownerless records unassigned. Admin assignment writes both the compatibility `documents.owner_id` mirror and the ownership registry in the same request transaction. Migration tests verify preserved IDs/data, repeatability, FK constraints and FK checks. A local backup was created and the migration was run twice on a temporary copy of the configured database: all 12 document IDs and existing table counts were preserved, FK check returned zero violations, and all 12 documents remained unassigned/admin-only. The live database was not migrated.

The legacy `documents.owner_id` compatibility column itself still has no FK, because rebuilding a table with existing foreign-key dependents would require a more invasive migration. Access uses the canonical `document_ownership` table first and falls back to the legacy column for compatibility; migration clears dangling references, and future admin assignments create the FK-backed row. Direct database edits to the legacy mirror can still create inconsistency, so operators must use the API workflow. The migration does not have a configured audit retention/purge policy; administrators can read audit events, while ordinary API routes expose no audit mutation operation. Backups contain the same sensitive data as the database and must be protected accordingly.

## Verification

- Authorization, authentication, ownership migration, rate-limit, and versioning tests: **16 passed**.
- Research route tests: **3 passed**. Index-job checks for background coalescing, interrupted-job recovery, database-backed manager coalescing, live runtime lease protection, and consistent concurrent snapshot publication: **5 passed** across focused invocations.
- The full offline suite was attempted but interrupted by `KeyboardInterrupt` after 151 tests had passed; it did not complete, so no full-suite pass is claimed. `compileall` and `git diff --check` were run after the final edits; Git printed only its expected LF-to-CRLF working-copy notices.
- Version and legacy assignment API tests use synthetic documents; rate limiting is tested across new database sessions; index coalescing is tested with concurrent managers and startup lease protection is tested against a live PID.
- Tests use temporary SQLite state and mocked model/index behavior. No Groq credential is needed. No real database, uploaded PDF, or index generation is modified.
- No live production deployment, external penetration test, multi-worker load test, or browser-driven end-to-end run was performed.

## Remaining gaps and deployment limits

1. Version access, rate limits, and job uniqueness are SQLite-backed; this release is restricted to one API worker on one host. `API_WORKERS` is validated as exactly `1`, and the database runtime lease rejects a second live API process. A different host holding the runtime lease causes startup to fail closed for operator recovery. PID reuse can also require manual lease review. This is not a multi-process or multi-host validation.
2. Extractions run synchronously and are protected by document permission checks, but there is no separate persistent extraction-job owner model. Saved comparisons are owner-scoped and access-revalidated, but semantic version-difference classification and comparison decomposition remain incomplete.
3. The legacy `documents.owner_id` column remains a compatibility mirror without a direct FK; the ownership registry is constrained and canonical. Avoid direct database edits to ownership.
4. Login throttling is durable on SQLite: 10 failed attempts per normalized account and 30 per client IP per 5-minute fixed window. Successful login clears that account's failure counter; the IP counter expires with its window. Opaque HMAC keys survive application restart, and expired rows are pruned on failure. Secret rotation resets recognition of prior counters. The durable counters work across processes sharing the same SQLite file, but deployment remains single-worker/single-host because index executor coordination and SQLite operations are not certified for multi-host use.
5. Streamlit’s source action fetches the protected PDF through the bearer-authenticated API and offers it as a download; it does not embed an inline PDF viewer. The UI/API origin is currently configured in code as localhost and should be made deployment-configurable before remote hosting.
6. Authentication is bearer-token based; secure cookie/CSRF settings do not apply because no auth cookies are used. TLS termination, secret storage/rotation, filesystem permissions, database backup encryption, audit retention, and operational monitoring must be configured by the deployer.
7. Auth is deliberately optional in development. Production mode must be explicitly set; deployments must not rely on `ENVIRONMENT=development` on an internet-facing host.

The code is suitable for a **restricted, single-host pilot** after the operator configures production secrets/TLS, starts the app so the backed-up v2 migration applies, and reviews the 12 currently ownerless documents through the admin queue. It is not a multi-worker or multi-host deployment, and it has not had external penetration testing or a browser-driven production rehearsal.

## Evidence-grounded upgrade security follow-up

The comparison-history follow-up adds a `comparison_history` row with the initiating owner, source document IDs, source version/content-hash snapshots, result, and request trace. History list/read/delete filters by the initiating owner and rechecks current source-document permissions; a lost grant or deleted source makes the historical result unavailable. The version-diff `GET` remains read-only; `POST` saves the comparison after checking access to both exact versions. Focused two-user regression tests cover owner isolation and grant revocation. The table is created additively by `Base.metadata.create_all`; no existing table is rebuilt.

## Production enablement

1. Set `ENVIRONMENT=production`, `AUTH_ENABLED=true`, `DEBUG=false`, and `API_WORKERS=1`. The app refuses a different configured worker count; the runtime lease rejects a second live API process.
2. Set `AUTH_TOKEN_SECRET` to a generated random value with at least 32 characters. Store it in the deployment secret manager; do not check it into source control.
3. Set `CORS_ALLOWED_ORIGINS` to the exact HTTPS origin(s) serving Streamlit. Wildcards are rejected.
4. Configure a protected production database and dedicated upload, processed, vector index, and export paths. Restrict filesystem access, encrypt/protect backups, and define audit retention.
5. Start the API once to apply the backed-up additive migration, then create the first admin with `python scripts\create_admin.py`; use a unique strong password and do not enable public registration.
6. Use TLS and one API worker on one host. Start the API with `python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1` (or `python run.py` when starting the paired Streamlit UI). Verify login cooldowns, admin reassignment of unowned records, version history/access, sharing/revocation, audit access, and document scoping in dedicated staging.
