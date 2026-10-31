# DocuMind AI — Evidence-Grounded Upgrade Progress

**Updated:** 2026-10-30  
**Repository:** `C:\DocuMind-AI`  
**Status:** Partially implemented; semantic comparison, saved extraction templates, and durable research jobs now have implementation and focused regression coverage. Full acceptance, reranker measurements, and complete end-to-end rehearsal remain outstanding. This report describes this working tree, not a production certification.

## Feature status

| Workstream | Status | Implemented | Remaining acceptance gaps |
|---|---|---|---|
| Interactive PDF citations | **Partial, usable** | Research citations carry source type and version. Authorized preview routes serve PDFs with range support. A citation preview resolves the source against the requested document version and page, adds highlights only for uniquely matched native PDF text, and falls back to the supporting passage when coordinates are absent or ambiguous. The chat UI fetches protected PDFs using the bearer token and opens to the cited page. | The UI uses an inline browser PDF embed and a supporting-passage fallback; richer multi-citation navigation and zoom controls are browser-native rather than app-managed. OCR/table geometry and repeated or multi-block text do not always yield precise highlights. |
| Persistent conversational workspace | **Partial, usable** | Owner-scoped conversation APIs and UI persist messages, citations, scope, trace IDs, and feedback. Durable owner-scoped research jobs persist lifecycle events and validated results; startup recovery resumes safe pre-generation jobs and marks interrupted generation. Replayable SSE and polling endpoints are available; answer text is buffered until validation, then delivered in answer events. | Buffered delivery is not token-by-token generation streaming. Browser E2E for index waiting, reconnect, polling fallback, and conversation-question preservation remains unverified. |
| Hybrid retrieval and reranking | **Partial, measured** | Existing dense retrieval remains available. The existing lexical fusion path is switchable and combines candidates using reciprocal-rank-style fusion; caller document scope is enforced before evidence reaches the answer model. Candidate and final-context counts are configurable. Optional cross-encoder reranking is lazy, bounded, and disabled by default. | Reranker and field-aware reranker modes were not measured because the checkpoint is not cached locally. No weights were downloaded. MRR/NDCG, wrong-field/entity additions, scope violations for reranking, memory and reranking latency remain unmeasured. Hybrid showed no recall gain in the available small fixtures. |
| Multi-document reasoning and comparison | **Partial, usable** | Comparisons persist exact source version snapshots and enforce owner/current-source access when reopened. Version comparisons now include conservative explicit-value changes with Added, Removed, Modified, Unchanged, and Unable to determine classes, normalized values/deltas where valid, and source document/version/page/table/passage evidence. The UI renders each value with its evidence. | Extraction is limited to explicit labels and table cells; arbitrary prose inference and general entity aliases are unsupported. The extracted-text diff remains alongside the semantic values. Broader historical-version and cross-user semantic-result E2E coverage remains. |
| Structured extraction and Excel reporting | **Partial, usable** | Typed extraction fields and provenance integrate with authorized review/edit/approve. Persistent owner-scoped templates support create/list/get/edit/version/duplicate/archive and system schemas. Field descriptions, units, required flags, aliases, instructions, and validation rules are saved. Each extraction snapshots the schema/version; reviewer and timestamp are retained. Streamlit consumes template APIs; CSV/XLSX contain source, template, and review metadata. | Extraction remains synchronous. Full template → extraction → review/approval → CSV/XLSX integration and immutable-snapshot-after-edit coverage remain. |

No workstream is reported as complete. The full acceptance criteria also require wider end-to-end regression coverage and a complete offline test run.

## Architecture and data changes

- Added actual PyMuPDF text geometry extraction to page metadata. Geometry is used only after the citation source is matched to stored text on the requested page and document version; table, OCR, ambiguous, and stale source matches fall back without fabricated coordinates.
- Added citation version metadata to indexed sources, API citation schemas, persisted message sources, and conversation serialization.
- Added configurable retrieval candidate/final context counts and recorded per-query retrieval/context timing and context size in evaluation predictions.
- Added typed extraction field specs, validation, provenance, and CSV generation alongside the existing multi-sheet XLSX exporter.
- Expanded XLSX export with a value-only Summary worksheet and a field-level Source References worksheet while keeping original and reviewed values distinct.
- Added the `comparison_history`, durable research-job/event, and extraction-template models. Version 3 additive SQLite migration adds extraction template snapshot columns and creates supporting schema without rebuilding existing tables. Focused migration tests use temporary SQLite databases; the configured application database was not migrated by these tests.
- Existing authentication, ownership/grants, conversation, feedback, audit, document version, and durable index-job models/migrations remain in place. Migration setup is additive and versioned; the configured application database was not opened or migrated by the benchmark runs. The adjacent backup `data/documind.db.pre-schema-v2-20261030155415.bak` remains present.
- Deployment remains restricted to **one API worker on one host**. The SQLite coordination and runtime lease are not multi-worker or multi-host validation.

### Migration instructions

Schema migration v3 adds extraction template snapshot columns to `extractions`; new durable-job, event, and template tables are created additively from model metadata. Focused migration tests cover repeatability and preservation of legacy rows. These tests use temporary SQLite files. Existing startup migrations create an adjacent backup before altering an existing SQLite database. Use the security audit's staging procedure and review the ownerless-document admin queue before enabling authenticated production use. Do not apply experimental schema changes to the configured production database without a separate verified backup and staging run.

## API changes

Added or extended routes include:

- `GET /api/documents/{document_id}/citations/{source_id}/preview?page=...&source_type=...` — authenticated, document-authorized citation preview PDF with a highlight-status response header and safe fallback.
- Existing `GET /api/documents/{document_id}/preview?page=...` — authenticated page preview; PDF range requests are handled by the file response stack.
- Existing `/api/conversations` create/list/search and `/{conversation_id}` read/rename/delete routes, plus answer feedback route — persistent owner-scoped research history.
- `POST /api/research/ask` — persists conversation turns and versioned citation metadata; existing index build/status endpoints retain the HTTP 202 workflow.
- `POST /api/research/compare` — now saves the comparison and returns its history ID; `GET /api/research/comparisons`, `GET /api/research/comparisons/{id}`, and `DELETE /api/research/comparisons/{id}` provide owner-scoped history with document-access revalidation.
- `GET /api/documents/{document_id}/versions/{version_a}/compare/{version_b}` — read-only authorized diff; `POST` on the same route saves the diff with both version snapshots.
- `POST /api/extraction/{document_id}/extract` — accepts typed `field_specs` while preserving the legacy request shape.
- `GET/POST /api/extraction/templates`, `GET/PATCH /api/extraction/templates/{id}`, and duplicate/archive actions — owner-scoped reusable templates with schema versioning and historical extraction snapshots.
- `POST /api/research/ask/jobs`, job list/detail/events/stream routes — durable owner-scoped research lifecycle, replayable events and buffered validated answer delivery.
- `GET /api/exports/{document_id}/csv` and `GET /api/exports/batch/csv?document_ids=...` — authenticated, document-authorized CSV export.
- Existing `GET /api/exports/{document_id}/excel` and batch Excel routes remain available.

Comparison history is owned by the initiating user and omitted or denied if any source document is no longer accessible.

## UI changes

- Research Chat citation cards show document, page, source type, version, and evidence passage; a click fetches the protected PDF and opens at the cited page with a highlight where supported.
- Conversations page provides history browse/search, create, rename, delete, and resume.
- Structured Extraction page supports saved template selection, schema editing/versioning, create/duplicate/archive, document extraction, provenance review, authorized manual edits, approve/reject, and CSV/XLSX export. XLSX source references include template and reviewer metadata.
- Paper Comparison offers selectors for authorized current documents or versions, displays cited cross-document findings or a side-by-side version text diff, and lists/reopens/deletes saved history.
- Existing login gate and bearer-token API helper are retained.

## Retrieval benchmark

The new aggregate artifact is `evaluation/strategy-comparison.evidence-grounded-20261030.json`; individual prediction artifacts are listed below. Runs used the locally cached `sentence-transformers/all-MiniLM-L6-v2` embedding model in offline mode, isolated synthetic PDF/SQLite fixtures, `top_k=5`, and no reranker. The two labeled datasets were evaluated separately because their labels and evidence units differ.

| Dataset | Mode | Page recall@5 | Passage recall@5 | Table recall@5 | QA-context evidence | Mean retrieval latency | Mean context chars | Scope violations |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Field-aware generalization (28 questions) | Dense | 23/23 (100%) | 24/24 (100%) | 10/10 (100%) | 24/24 | 13.0 ms | 646.0 | 0/89 |
| Field-aware generalization (28 questions) | Hybrid | 23/23 (100%) | 24/24 (100%) | 10/10 (100%) | 24/24 | 10.9 ms | 646.5 | 0/89 |
| Paraphrases (19 questions) | Dense | 23/23 (100%) | 16/23 (69.6%) | 7/14 (50%) | 19/23 (82.6%) | 9.6 ms | 541.6 | 0/66 |
| Paraphrases (19 questions) | Hybrid | 23/23 (100%) | 16/23 (69.6%) | 7/14 (50%) | 19/23 (82.6%) | 29.5 ms | 541.6 | 0/66 |

Hybrid showed no measured recall gain. Its latency was lower on the field-aware set and higher on the paraphrase set (hybrid median 15.4 ms, p95 84.6 ms there). The runs support no general retrieval-quality improvement claim. Scope checks found zero out-of-scope evidence rows in these fixtures; this is not a substitute for authorization tests. The fixtures are synthetic/manually labeled and small. The configured `cross-encoder/ms-marco-MiniLM-L-6-v2` checkpoint is absent from the local Hugging Face cache, so reranker execution and model memory/latency were not measured; no weights were downloaded. The model card lists Apache-2.0 and a 90.9 MB safetensors file; these are checkpoint facts, not measured runtime memory or latency ([model card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2/tree/4bebbd56fc380a66525f95b03d4ec1a4b41a4f1e)). MRR/NDCG and wrong-entity/field/false-trigger metrics were not generated.

Artifacts:

- `evaluation/predictions.evidence-upgrade.field-generalization.dense-20261030.json`
- `evaluation/predictions.evidence-upgrade.field-generalization.hybrid-20261030.json`
- `evaluation/predictions.evidence-upgrade.paraphrases.dense-20261030.json`
- `evaluation/predictions.evidence-upgrade.paraphrases.hybrid-20261030.json`
- `evaluation/strategy-comparison.evidence-grounded-20261030.json`

## Tests and verification

Completed in this pass:

- Python compilation: `python -m compileall -q app evaluation tests` — passed.
- `tests/test_extraction_provenance.py tests/test_export_workflow.py` — **19 passed**, including table-identifier provenance and workbook Summary/Source References content.
- `tests/test_authorization.py tests/test_security.py tests/test_paper_comparison_ui.py` — **20 passed**, including template CRUD/version/owner isolation. This includes comparison-history ownership/access-revocation checks, version-diff history source snapshots, and a Streamlit `AppTest` of authorized document and version selectors.
- `tests/test_research_chat_ui.py` — **6 passed**.
- `tests/test_document_processor.py tests/test_citations.py` — **15 passed**.
- Retrieval workflow/strategy tests: **57 passed, 5 deselected** in a focused run. The excluded background/concurrency index cases were exercised in separate earlier focused runs; the unchanged-index cache case and concurrent-snapshot case also pass when run individually in this update.
- Full offline suite before the comparison-history/UI tests were added: **218 collected**. The full command reached **155 passed** before pytest exited with `KeyboardInterrupt` while setting up `tests/test_rag_workflow.py::test_unchanged_index_checks_hash_before_generating_chunks`; no assertion failure was reported. That test passes alone (**1 passed, 1 warning**), as does the concurrent snapshot test alone. A retry excluding the cache test reached **154 passed, 1 deselected** before another `KeyboardInterrupt`. The full run was incomplete; the interruption is specific to the Python 3.14.7/Windows suite run/order and its root cause is not confirmed. The full suite has not been rerun after the two comparison regressions were added.
- `git diff --check` — passed; Git emitted only expected working-copy LF-to-CRLF notices.

These focused and partial runs are not a complete-suite pass. No live Groq credentials or network model download was used. Tests and benchmark runs use temporary database/index fixtures; the configured database and its records were not modified.

## Security and deployment limits

- Authentication and authorization tests passed in the focused test run. Citation preview, extraction, review, exports, conversations, and research use the existing bearer identity and document ownership/share checks.
- Research candidates are restricted by authorized document scope before the answer context is formed; citation versions identify the exact version, and the preview route checks access to the requested version/document before reading source content.
- CSV and XLSX download paths are constrained to the configured export directory; batch requests validate each selected document. CSV output neutralizes spreadsheet formula prefixes.
- No public static PDF URL was added. Source PDF requests use authenticated API calls.
- `HYBRID_SEARCH_ENABLED` defaults to the pre-existing lexical-fusion behavior; `RERANKER_ENABLED` defaults false. The reranker remains opt-in and has not been benchmarked.
- The security posture remains suitable only for a restricted, single-host, single-worker pilot when production secrets, TLS, CORS, database path, backup protection, and ownership review are configured. No production deployment, multi-worker load test, external penetration test, or browser-driven end-to-end production rehearsal was performed.

Latest focused continuation run across semantic comparison, research-job lifecycle, authorization, schema migration, extraction provenance, exports, and comparison UI: **50 passed**. Python compilation passed; `git diff --check` passed with only line-ending notices. The configured database was not migrated by tests.

## Remaining release work

1. Complete manual browser E2E for conversation resume, pending-index reconnection, cited PDF navigation, comparison history, and template extraction/review/exports. Automated API and test coverage does not verify the complete Streamlit browser journey.
2. Benchmark the pinned reranker after its checkpoint is available locally; no model weights have been downloaded and no reranker metrics are claimed.
3. Measure real provider generation latency and broader corpus/resource scaling. Current workflow timing uses an instant local stub for generation/extraction and is not an SLA or production load result.
4. Expand semantic comparison and retrieval evaluation with broader labeled evidence for conflicts, wrong-entity/field additions, historical versions, and access revocation.
5. Complete representative PDF visual checks for OCR/table/multi-block citation highlights and richer citation navigation. The safe evidence-passage fallback remains available.

## Final integration continuation (2026-10-30)

- Added an HTTP-level research-job regression covering the HTTP 202 response, persisted question/scope, owner isolation, polling, `Last-Event-ID` replay, and stored validated result. Added extraction regression coverage proving an in-flight extraction retains its original template schema snapshot after the template is edited, followed by reviewer/timestamp provenance after approval. Updated the Research Chat UI mock to model the durable job endpoints. These three continuation tests pass (**3 passed**).
- Diagnosed and fixed the Windows interruption trigger: `os.kill(pid, 0)` raises `OSError [WinError 87]` on this Python 3.14.7/Windows environment even for a live process. The runtime-lease startup check now uses `OpenProcess`/`GetExitCodeProcess` on Windows and retains `os.kill(pid, 0)` on POSIX. Added a regression checking the current and a nonexistent PID. The previously interrupted unchanged-index case passes immediately after the lease test in ordered execution. Focused regression run: **3 passed**.
- Full offline suite rerun with a 60-second faulthandler timeout and detached process to avoid foreground command interruption: **235 passed, 0 failed, 0 skipped**, in 34.69 seconds (465 warnings). Pytest collection recorded **235 tests** after adding the PID regression. The Windows lease test is included in this full pass. The earlier foreground KeyboardInterrupt was an execution-session interruption that obscured a real Windows PID-check failure; the confirmed underlying test failure is fixed.
- Isolated API and Streamlit services started against a newly created temporary SQLite database and temporary upload/index/export directories. `/health` returned `healthy`, and Streamlit returned HTTP 200. A real browser tab was not opened: the computer-use origin gate denied `http://127.0.0.1:8501` and explicitly prohibited retrying through another surface. Thus browser screenshots and the requested end-to-end user journeys are **blocked by browser-origin approval**, not verified. No configured application DB was migrated or used by these services.
- Pinned reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`, revision `4bebbd56fc380a66525f95b03d4ec1a4b41a4f1e`, remains absent from the Hugging Face cache (`model.safetensors`, `config.json`, and `tokenizer.json` all not found). An earlier transfer attempt stalled and no download was retried. At this check the host had 15.79 GiB RAM (1.85 GiB free) and 201.54 GB free on C:. Model card weights are approximately 90.9 MB; runtime memory and latency are unknown. For a later local run after the checkpoint has been provisioned, set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `RERANKER_ENABLED=true`, and `HYBRID_SEARCH_ENABLED=true`, then run `python evaluation/generate_retrieval_predictions.py --ground-truth evaluation/ground_truth.field-aware-generalization.json --output evaluation/predictions.reranked.field-generalization.json --work-dir <new-empty-temp-directory>` and `python evaluation/run_evaluation.py --ground-truth evaluation/ground_truth.field-aware-generalization.json --predictions evaluation/predictions.reranked.field-generalization.json --json-output evaluation/report.reranked.field-generalization.json`. Repeat with `evaluation/ground_truth.rag-paraphrases.json` and distinct output/work paths; use environment toggles for the four requested modes. Existing dense/hybrid defaults were not changed.
- Focused API acceptance/regression group: **77 passed** across authorization, research jobs, semantic comparison, extraction provenance, export workflow, security/migrations, comparison UI, and RAG workflow tests. It verifies job acceptance/status/replay/polling, citation validation, comparison outcomes/history/access, template lifecycle and immutable schema snapshots, provenance/review/export content, version permissions, and index-job ownership using test fixtures.
- Repeatable performance harness: `python evaluation/benchmark_release_candidate.py --output evaluation/benchmark.release-candidate.<date>.json`. It forces isolated temporary SQLite/upload/index/export paths, offline local embedding inference, dense retrieval, and zero provider calls. The dated run artifact is `evaluation/benchmark.release-candidate.20261030-v2.json`; corpus: eight synthetic documents, three pages each, 24 chunks, Windows 11/Python 3.14.7, CPU, locally cached `all-MiniLM-L6-v2` (384 dimensions).

| Operation | Measured time | Measurement scope |
|---|---:|---|
| Cold index build | 252.908 ms | Catalog hash, chunking, local embeddings, FAISS construction, and persistence; model load is separate and excluded |
| Warm index reuse | 0.310 ms | `ensure_current_documents`; `rebuilt=false` |
| Chunk generation | 6.620 ms | Cold index stage |
| Embedding | 219.230 ms | Cold corpus vectors |
| FAISS construction | 0.130 ms | Index construction/add |
| Index publication/persistence | 25.250 ms | Index save stage |
| Dense retrieval | mean 14.025 ms; median 13.826 ms; max 15.350 ms | Eight scoped synthetic queries, top-k 5 |
| Full local research-job lifecycle | 84.314 ms | Durable manager flow, DB access, dense retrieval/citation checks, and instant stub generation; excludes index build and real provider latency |
| Semantic comparison | 3.445 ms | One synthetic version pair; deterministic value alignment |
| Extraction processing | 0.557 ms | Extraction chain with instant stub provider; excludes LLM inference/network latency |
| XLSX export | 53.962 ms | One synthetic extraction with provenance/review metadata |
| CSV export | 1.028 ms | Same single extraction |
| Peak working set | 697,192,448 bytes (~664 MiB) | Process-wide peak, including interpreter and embedding model initialization |

These are single-run measurements on a small synthetic corpus, not production capacity or SLA claims. The full research-job and extraction timings deliberately use a local instant stub, not external model latency. No reranker was loaded. The first harness draft artifact (`benchmark.release-candidate.20261030.json`) measured only completion persistence and is superseded by the v2 artifact; both files are retained.
- Production configuration/migration readiness: the existing focused security tests pass, including fail-closed production settings and additive migration preservation/repeatability checks on temporary SQLite files. Production requires authentication, a strong configured token secret, non-debug mode, explicit narrow CORS origins, SQLite and one API worker. No production auth was enabled, no migration was run against the configured DB, and no production deployment was attempted. Existing single-host/single-worker limits remain.
- Python compilation and `git diff --check` pass after the benchmark utility was added. Remaining release blockers are manual browser acceptance, the unavailable reranker checkpoint, real provider latency/resource measurements, and wider-scale performance validation; the full offline suite now passes.

### Manual browser acceptance checklist

Run against a disposable staging setup with two separate test accounts and synthetic PDFs; do not use production documents.

1. Sign in as user A, create a conversation, reopen the Conversations page, and resume that conversation.
2. Upload/select a synthetic PDF that requires indexing and submit a question; observe the HTTP 202 acceptance and indexing/retrieval/generation states.
3. Navigate away or refresh while the job is pending, reopen the conversation, reconnect to the same job, and confirm polling fallback still reaches the final state.
4. Confirm only the validated answer appears; inspect its evidence and citation cards.
5. Open each citation and verify the protected PDF opens to the referenced document version and page, with the supporting passage available if precise highlighting is unavailable.
6. Select two synthetic documents or versions, compare them, inspect each classification and source reference, then save and reopen comparison history.
7. Create a saved extraction template with typed fields, save it, edit it to increment the schema version, and reuse it on a second synthetic document.
8. Review the extracted evidence and source pages, correct a field, approve the extraction, and verify reviewer identity and timestamp.
9. Export XLSX and CSV; inspect source document/version/page, template version, and reviewer metadata in each file.
10. Sign in separately as user B and verify user A’s private documents, conversations, research-job status/result, comparison history, extraction records, citations, and exports are denied or absent. Then verify explicitly shared access only matches the granted role.

Record browser/version, screenshots, exact test identities/roles, and any failed steps. These are manual acceptance steps; browser behavior remains unverified in this run.
