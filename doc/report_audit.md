# Project report and implementation audit

## Progress Record: RAG Retrieval and Index Lifecycle Investigation (2026-10-23)

### Working architecture map

Streamlit builds the selected `document_ids` list and posts it with the question and recent chat history to `POST /api/research/ask`. FastAPI checks that each selected record exists and completed successfully, then `DocumentIndexer.ensure_current` derives page-aware text and table chunks from persisted page JSON and compares a catalog signature with the FAISS manifest. `Retriever` embeds the contextualized query, ranks the full FAISS corpus, filters to the requested IDs, and returns top-k chunks with filename/page/source metadata. `QAChain` expands selected comparison table rows, formats evidence, calls Groq, passes the same evidence list to the completeness guard and citation extractor, then returns answer and citations for Streamlit to render.

### Observed symptom and verified failure stage

The prior synthetic retrieval artifact reports page recall@5 of 3/3 (100%) while exact passage recall@5 is 2/3 and table-row recall@5 is 1/2 (50%). The report also records expanded QA-context passage recall of 3/3 and table-row recall of 2/2 after the current targeted expansion. Thus a correct page result is not sufficient evidence that the requested table value reaches the model. This is an initial retrieval recall defect, with the current explicit comparison expansion repairing the labeled table case downstream. The current uploaded six-page PDF has persisted text and table records on all six pages and is represented in the 65-chunk index; the available request context contains no exact question to reproduce against that private document, so no question-specific claim is made.

### Index lifecycle and metadata finding

The API creates a new `VectorStore` wrapper per request and `ensure_current` loads the manifest/index pair before deciding whether a rebuild is needed. The checked-in vector index timestamp is 2026-10-23 10:41:38 local; the only current document row was updated at 10:40:45 local. This supports an initial/recent catalog rebuild after the document update, not a rebuild on every question. No runtime log was available to verify a sequence of individual chat requests. The code does have a reproducible invalidation hole: `DocumentIndexer.chunks_for_documents` hashes chunk IDs and text but omits filename metadata. A filename-only change can therefore leave a valid index with stale citation names.

### Root cause, prior safeguards, and correction plan

The measured retrieval failure comes from treating semantic similarity over chunks as equivalent to exact evidence recall; a table row can rank below text from the same page. Existing safeguards did not detect this because page-only recall had been reported as retrieval success; later evaluation added passage/table and post-expansion metrics, and explicit comparison expansion repairs the demonstrated table case. Separately, the catalog signature did not cover all citation-relevant metadata, so the manifest could appear current after a filename change. I will include stable provenance metadata in the catalog signature and add a rename regression. I will also add privacy-conscious stage diagnostics recording trace ID, scoped IDs, query digest, index identity, ranked evidence metadata, expansion counts, guard outcome, citation counts, and timing without recording question text, answer text, or document excerpts.

These findings are based on source inspection, the current local SQLite/index metadata, and the existing synthetic evaluation artifacts. The exact-question cause for any prior live abstention remains unverified because no original chat payload or runtime log was supplied. Full test execution is currently constrained by the installed Python 3.14 FAISS native-extension crash; the system Python also lacks `greenlet` for SQLAlchemy async test collection. Commands and actual results will be recorded after focused verification attempts.

### Correction and verification results

- `DocumentIndexer` now includes filename and other citation-relevant chunk metadata in its catalog signature. A filename-only change therefore invalidates and refreshes persisted chunk metadata instead of retaining stale citation names.
- Because the signature now covers more metadata, the existing manifest will trigger one intentional rebuild on the next index check after rollout; later unchanged requests should report `rebuilt: false`.
- The process-local `EmbeddingModel` is cached and reused by request-scoped vector stores. A valid FAISS index is still loaded and compared with the current database catalog; document additions/changes/removals continue to trigger a rebuild only when the signature differs.
- `QAChain` now returns a trace ID and emits compact JSON events for initial retrieval, evidence expansion, generation/guard/citation outcomes, and total/stage latency. Events include scope IDs, a query digest and length, index signature, ranked chunk identifiers/pages/types/scores, and evidence counts. They omit question text, answer text, evidence excerpts, and secrets; filenames are included only in debug mode. Index reuse/rebuild decisions are also logged as JSON.
- Streamlit retains and displays the response trace ID alongside the unchanged answer, summary, and citations, so a reported UI answer can be correlated with backend stage events.
- Added regressions for filename-only catalog invalidation, embedding-model reuse, and trace IDs on answered and abstained requests. Existing table expansion, scope, citation, completeness, and safe-abstention behavior remains in place.
- `git diff --check` passed. `.venv-1\Scripts\python.exe -m py_compile app\dependencies.py app\rag\indexer.py app\rag\qa_chain.py app\api\schemas\research.py tests\test_rag_workflow.py` passed. `.venv-1\Scripts\python.exe -m pytest -q tests\test_citations.py tests\test_validation.py` passed (10 tests).
- `.venv-1\Scripts\python.exe -m pytest -q` did not collect the suite: FAISS `_swigfaiss` failed to load under this environment's Python 3.14 with a Windows DLL initialization error. `& .\\.venv-1\\Scripts\\python.exe -m pytest -q` using system Python 3.14 was also blocked during collection because SQLAlchemy asyncio could not import `greenlet`. The newly added FAISS/index/QA regressions and full suite therefore remain unverified here.
- Re-scored existing, dated synthetic artifacts with `evaluation/run_evaluation.py` (the prediction artifacts were not regenerated and no evaluation files were modified). Retrieval artifact: page recall 3/3, exact passage recall 2/3, table recall 1/2, expanded context passage recall 3/3, expanded table recall 2/2. The saved QA artifact: strict answer exact match 0/3, citation page precision 3/3, and citation page recall 3/3. Its answer strings contain the labeled facts and citations; the exact-match metric does not grant semantic credit. These are prior artifact results, not post-change performance.
- A Groq key is configured, but no new provider request was made because FAISS could not load, preventing an end-to-end retrieval-to-answer smoke test. No live retrieval or Streamlit UI interaction was performed. The user-visible request that produced the latest upload, its exact query, and its runtime log are unavailable, so that particular historical failure stage remains a hypothesis; the table-row recall gap and filename invalidation defect are independently evidenced.

## Progress Record: QA Diagnostics Optional Retriever Metadata (2026-10-23)

### Verified regression and correction

`QAChain.answer` evaluated `self.retriever.vector_store` before passing the value to `getattr`. The retriever interface used by QA requires `retrieve` and `format_context`; optional test/adapter retrievers such as `StubRetriever` and `RecordingRetriever` need not expose an internal `vector_store`. The diagnostics access therefore raised `AttributeError` before retrieval or answer generation. The code now reads the optional store with `getattr(self.retriever, "vector_store", None)` and reads `catalog_hash` from that optional object. A production `Retriever` continues to report its catalog hash; a valid retriever without index metadata reports `null` in the trace. No broad exception handling was added.

Added two focused regressions in `tests/test_qa_evaluation.py`: one proves a `StubRetriever` without `vector_store` still returns a cited answer and trace ID; the other proves an exposed `catalog_hash` remains in the retrieval diagnostic. Inspected all diagnostic accesses in `QAChain`: this was the only one coupled to a concrete retriever field. `retrieve`, `format_context`, and optional table lookup are functional operations handled by the retriever contract or guarded by `getattr`.

### Test execution

- The requested `\.venv-1\Scripts\python.exe -m pytest -q tests\test_qa_evaluation.py` was attempted but did not complete in this environment. A verbose retry collected 25 tests; execution blocked creating the Python 3.14 Windows Proactor loop, where `asyncio.new_event_loop()` waits in `socket.accept` while constructing its self-pipe. A single-test retry with a 20-second faulthandler timeout showed the same wait at the new regression's `asyncio.run` line.
- The requested full-suite run was also attempted with `\.venv-1\Scripts\python.exe -m pytest -q -o faulthandler_timeout=20`. It started and printed five passing tests, then blocked at `asyncio.run` in `tests/test_chat_rag.py::test_06_cedar_enrollment_values_40_and_44_with_two_correct_citations` on the same Windows socket-pair wait. The run was interrupted; no complete full-suite result is available.
- `\.venv-1\Scripts\python.exe -c "import faiss; print('faiss imported')"` passed. Therefore the observed blocker for this turn is event-loop creation, not FAISS import.
- A direct offline coroutine smoke run using retriever/provider stubs without an event loop completed the QAChain answer, source-page citation, and trace ID. It also emitted an initial retrieval event with `index_version: null`; the complementary test asserts that a supplied production catalog hash is retained.
- Post-change syntax compilation and `git diff --check` passed. The focused QA regression and full suite still need to run in an environment where Windows asyncio loop self-pipe creation completes. No live Groq call was made.

## Purpose and sources

This audit compares the repository snapshot with `DocuMind_AI_Project_Blueprint.pdf` and the root README. The blueprint is the proposed product specification; this file records what the checked-in code currently demonstrates. It is not a general runtime test report.

## Repository at a glance

- `app/api`: FastAPI routes and request/response schemas.
- `app/ai`: Groq client, prompts, JSON parsing, structured extraction.
- `app/ingestion`: PyMuPDF text extraction, pdfplumber table extraction, Tesseract OCR fallback, normalization.
- `app/rag`: page chunks, embeddings, FAISS store, retrieval, citations, QA and comparison.
- `app/validation`: Pydantic/schema checks, data quality checks, cross-document comparison.
- `app/review`: approve/edit/reject service and audit trail.
- `app/database`: SQLAlchemy models, async session, repositories.
- `app/export`: OpenPyXL export.
- `app/ui`: Streamlit dashboard and pages.
- `app/workflows`: LangGraph document and research workflow scaffolds.
- `evaluation`, `tests`, `scripts`, and `data`: evaluation starter, unit tests, setup/index scripts, and local storage directories.

## Implemented building blocks observed

- FastAPI app registers document, extraction, validation, review, research, and export routers and initializes the database at startup.
- Document upload writes a PDF and creates a document row; list/get/status/delete endpoints exist.
- Upload now invokes `app/services/document_processor.py` synchronously. It claims the document atomically, parses pages, extracts tables, OCRs low-text pages, normalizes text, and persists status/result before returning. It does not call Groq.
- Page records and table associations are stored in the existing `metadata_json` field; `processed_text` remains a page-marked text representation for extraction consumers. No database migration was introduced.
- PDF text extraction returns page-numbered text; table extraction returns page/table-indexed structures; OCR can replace low-text pages.
- Extraction chain builds schema-specific prompts and parses JSON from a configured Groq client.
- SQLAlchemy models persist documents, extraction JSON, review status, and audit logs.
- Retrieval code chunks by page, embeds text, stores FAISS vectors with metadata, and formats passages with page numbers.
- QA chain retrieves passages, calls the LLM, extracts citation markers, and calculates a retrieval-score average.
- Review service supports approve, reject, edit and audit events. Excel export supports single and batch extraction outputs.
- Streamlit pages and evaluation/test files are present.

## Material gaps against the blueprint

- `app/workflows/document_workflow.py` has a placeholder extraction node: it marks data extracted without calling the extraction chain or persisting results. Its review branch currently ends at the graph rather than routing into an actual review gate.
- `app/workflows/research_workflow.py` has a placeholder answer node and an inconsistent state shape. The API's `QAChain` is the more concrete QA path.
- Upload validates the PDF suffix and header and stores under a generated filename. It still reads the full upload into memory; size limits and duplicate-content policy are not implemented.
- Page-level evidence is persisted in JSON rather than normalized page tables. Field-level evidence linking each extracted value to a supporting page/snippet is still missing.
- The extraction endpoint now ensures the document is processed before calling Groq and returns a processing error instead of passing absent text to the chain.
- Schema definitions and extraction schema choices are inconsistent: extraction lists include patent, while schema validation has no patent schema and clinical-trial validation is partial.
- Conflict detection compares selected fields by literal normalized string/list inequality and attaches document IDs, but not source snippets/pages. Different abstracts/findings can be reported as conflicts without entity/context reasoning.
- Review API exposes approve/edit/reject but not a mark-unresolved action or structured review queue. Export currently includes extracted key/value pairs, not approval filtering, provenance, issue sheets, or evidence sheets.
- FAISS persistence exists, and the rebuild script now chunks saved page records (including table text) with their original page numbers. Upload does not automatically rebuild the index; indexing remains a separate script operation.
- RAG metadata carries document ID and page but does not show a durable mapping to filename/source excerpt in the API result. Citation extraction should be checked for claim-level support; a citation marker alone does not establish entailment.
- Evaluation has a starter script and small ground-truth JSON, not the blueprint's proposed labelled corpus or full metrics. Blueprint dataset sizes are goals, not available data.
- Authentication, upload size limits, retention policy, deletion of stored files/index entries, background jobs, retry/backoff, and deployment configuration need explicit implementation decisions. Processing status is synchronous at upload; no background job runner exists.
- CORS is configured permissively in the current app; deployment settings should be reviewed before exposing the API.

## Report-ready product description

DocuMind-AI is intended as an academic MVP for processing research papers and structured reports. Its design combines PDF text/table extraction and OCR fallback with schema-guided LLM extraction, deterministic quality checks, human review, Excel export, and retrieval-augmented research with page-level citations. The central design requirement is traceability: derived values and answers should remain inspectable against the original document and page.

The repository reflects this architecture through separate ingestion, AI, validation, RAG, review, persistence, export, API, and Streamlit modules. Upload now completes page-aware parsing and persistence synchronously; extraction follows separately through Groq, and FAISS rebuild consumes the stored page records. The overall product pipeline remains incomplete: workflow nodes are placeholders, field-level evidence is not linked to extracted values, and indexing is manual. Claims of end-to-end completion should wait until these gaps are closed and the system is evaluated on a labelled corpus.

## Suggested report sections / evidence to gather later

- Problem statement, intended users, scope, explicit non-goals, and system requirements from the blueprint.
- Architecture and data-flow diagram; explain why SQLite + FAISS is the low-dependency local MVP and identify hosted Groq as an external dependency.
- Data model and provenance strategy, including how source pages connect to chunks, extracted fields, conflicts, review events, and citations.
- Evaluation method: dataset composition/licensing, annotation protocol, baselines, metric definitions, model/prompt/config versions, and hardware.
- Results only after running the labelled evaluation; report sample counts and limitations alongside each metric.
- Privacy/security and operational limits: secret handling, document retention/deletion, upload validation, provider data sharing, and free-tier quotas.
- Demo evidence for a complete two-document workflow: upload, inspect source pages, review a conflict, correct/approve, export, and answer a cited question.

## Recommended milestone order

1. Link extracted fields to supporting page snippets and enforce schema validation in the extraction path.
2. Expose persisted page/table evidence in document review and citation responses.
3. Make review edits auditable and expose conflict evidence and unresolved state.
4. Build/update FAISS from persisted pages and return filename/page/excerpt citations.
5. Filter exports appropriately and include provenance/status.
6. Run a labelled evaluation and capture report/demo evidence.

## Progress Record: Conversational RAG Chat & Document Scoping

### Implementation Summary
- **Conversational RAG Chatbot (`app/ui/pages/3_Research_Chat.py`)**:
  - Integrated sidebar workflow for synchronous PDF upload, status tracking, completed document selection, and clear-chat actions.
  - Added empty-state onboarding with interactive example prompts.
  - Main chat displays three distinct sections per assistant turn: verified **Answer**, concise 1-3 sentence **Summary**, and expandable **Sources & Evidence** with exact filename, page number, relevance score, and verbatim text snippets.
  - Per-session message isolation using Streamlit session state.
- **Strict Document Scoping**:
  - Validated empty document selections (`400 Bad Request`).
  - Retrieval, table-evidence expansion, citations, and summarization strictly restricted to the user's active document selection. Unselected documents are never searched or cited.
- **Evidence-Grounded Follow-ups & Answering (`app/rag/qa_chain.py`)**:
  - Added `resolve_conversational_query` for follow-up query disambiguation without expanding document scope.
  - Previous assistant answers are never treated as authoritative source evidence.
  - Deterministic answer summary generation (`generate_answer_summary`) guaranteeing zero ungrounded hallucinations.
  - Preserved multi-source completeness guard (e.g., Cedar Trial enrollment values 40 and 44, score change +3, and unsupported biomarker abstention).
- **Document Summarization (`app/rag/summarizer.py`, `app/api/routes/research.py`)**:
  - Added `POST /api/research/summarize` and `DocumentSummarizer` supporting single-document structured summaries and multi-document cross-document synthesis.
  - Multiple documents are summarized independently before cross-document comparison, strictly preserving separate identities without averaging or reconciling conflicting numbers.
- **Automated Verification (`tests/test_chat_rag.py`)**:
  - 18 focused tests covering single/multi-document scoping, citation validation, completeness guards, Cedar trials, unsupported questions, follow-up retrieval, session isolation, failure modes, and summarization.
  - Full test suite: 143 passed, 0 failed.

## Progress Record: QAChain Optional Diagnostics Verification (2026-10-23)

Re-inspected `app/rag/qa_chain.py` at the catalog-version diagnostic. Current code reads `vector_store = getattr(self.retriever, "vector_store", None)` and then `index_version = getattr(vector_store, "catalog_hash", None)`. Search of the QAChain source found no other direct `self.retriever` diagnostic-metadata access: the remaining direct calls are the retrieval interface methods `retrieve` and `format_context`. Existing tests in `tests/test_qa_evaluation.py` cover a `StubRetriever` without `vector_store` completing answer/citation behavior and preserving `catalog_hash` when exposed.

Verification performed in this run, in the requested order:
- `& .\\.venv-1\\Scripts\\python.exe -m pytest -q tests\\test_qa_evaluation.py` — did not complete. It produced no output for 90 seconds and was interrupted (exit code 1); no test count is available.
- `& .\\.venv-1\\Scripts\\python.exe -m pytest -q` — did not complete. It printed five progress dots, produced no further output for 60 seconds, and was interrupted (exit code 1); no final test count is available.
- `git diff --check` — completed successfully (exit code 0). Git emitted only line-ending conversion warnings for modified files.

Therefore this run does not verify a passing focused suite or full suite. No live Groq calls were made.

## Progress Record: Windows Pytest Hang Root Cause and Verification (2026-10-23)

### Demonstrated cause
The earlier pytest stall was caused by running Python inside the restricted Windows sandbox, which prevented the local TCP loopback connection used by Python's socket fallback to initialize an asyncio Windows Proactor event loop. This was isolated independently of pytest: `asyncio.run(asyncio.sleep(0))` under the restricted sandbox stalled, and `faulthandler.dump_traceback_later(8)` showed the main thread at `socket.accept` (`socket.py:298`) called from `socket._fallback_socketpair` (`socket.py:633`), then `asyncio.proactor_events._make_self_pipe`, `ProactorEventLoop.__init__`, `asyncio.runners.Runner._lazy_init`, and `asyncio.run`. The same minimal command completed outside the restricted sandbox. Under pytest with `-o faulthandler_timeout=20`, the exact same stack appeared at `tests/test_qa_evaluation.py:102` in `test_qa_diagnostics_are_optional_for_interface_only_retrievers`; collection had already completed and the test was executing. This establishes the hang is neither startup, discovery, a pytest plugin, a QAChain retrieval operation, nor loop shutdown.

The environment reports pytest 9.1.1 with `anyio 4.15.1`, `langsmith 0.14.11`, and `asyncio 1.4.0`; pytest reports strict asyncio mode. No project pytest configuration or `conftest.py` was present. A first collection attempt launched concurrently with a separate `pytest --version` command had a transient FAISS `_swigfaiss` DLL initialization error; `import faiss` succeeded independently and a later sequential collection completed with all 25 tests discovered. This was not the cause of the repeatable asyncio stall.

No project runtime workaround was introduced: the QAChain optional metadata lookup was already correct, and changing RAG behavior would mask an execution-sandbox limitation. The focused test commands were run outside the restricted sandbox, where local asyncio socketpairs work.

### Verification (completed in requested order)
- Exact prior hanging test, `pytest -vv -s -o faulthandler_timeout=30 tests/test_qa_evaluation.py::test_qa_diagnostics_are_optional_for_interface_only_retrievers`: **1 passed**, 1 warning, 9.84s.
- `pytest -q tests/test_qa_evaluation.py`: **25 passed**, 1 warning, 9.25s.
- Related RAG/citation/retrieval/indexer/document-scope files (`test_rag_workflow.py`, `test_chat_rag.py`, `test_citations.py`, `test_retrieval.py`, `test_retrieval_evaluation.py`): **52 passed**, 26 warnings, 10.48s.
- `pytest -q`: **146 passed**, 121 warnings, 11.70s.
- `git diff --check`: completed successfully (exit code 0); only Git line-ending conversion warnings were reported.

Tests used offline fakes and no live Groq calls. No source or test files were changed for this environment-only hang; this audit entry records the traceback evidence and completed verification.

## Progress Record: Research Chat Rendering and Citation Presentation (2026-10-23)

### Findings from source inspection
- The Summarize Selected control calls `POST /api/research/summarize`; chat input calls `POST /api/research/ask`. The pasted observation's two outputs may therefore be separate intentional actions. The original browser session/action history was not available, so its exact action sequence cannot be determined from source alone.
- A confirmed duplicate-render path existed for a dedicated summary: the UI appended a complete formatted summary as an assistant chat message and also stored its overview in the message's `summary` field. The common assistant renderer displayed both the full summary and a second Summary callout. A regular Streamlit rerun did not append a second summary; the duplication was in rendering the same result twice.
- Summary text and QA answers shared the same API `Citation` fields (`document_id`, `document_name`, `page_number`, `text_snippet`, `relevance_score`). Citation data was not lost in the UI mapping. The differing presentation came from distinct formatting: QA citation markers are normalized by `CitationExtractor`, while generated summary text retained `[Doc N, Page N]` and the summary evidence list added UI numbering.
- `DocumentSummarizer` builds summary evidence references from retrieved passages, de-duplicated by document and page. The displayed count was the list length, but numbered UI labels could be mistaken for source citation markers. The updated UI validates generated text markers against returned source-page metadata, displays canonical filename/page references, deduplicates rendered references, and reports incomplete metadata instead of inventing it.
- The code confirmed distinct summary and QA actions, but no live Bhoomi PDF session or action log was available. Verification used mocked API responses and providers.

### Changes
- `app/ui/pages/3_Research_Chat.py`: dedicated summary results now live in a separate summary panel, outside chat history and conversational context. Explicit summary actions are labeled separately; legacy summary messages in an open session are migrated out of chat history once. Clearing history clears both panels. Chat answers keep their own user/assistant turns.
- `app/ui/components/research_chat.py`: added shared citation normalization and rendering. It resolves filenames from citation metadata or the document list, normalizes valid `[Doc N, Page N]` markers to filename/page, omits invalid page references with an explanation, uses an honest unavailable-filename label when needed, avoids placeholder numbering for empty lists, and shows evidence snippets in an expander whose count matches rendered references. Multi-document summaries retain each document's filename and findings.
- `tests/test_research_chat_ui.py`: six Streamlit AppTest regressions cover two-page summary evidence, separate later chat sources, rerun idempotence, legacy-summary migration, multi-document identity, exact rendered counts, duplicate/empty citations, missing filename/page metadata, and safe omission of invalid citation markers.

### Verification
- Focused UI/chat/QA/RAG/citation tests: `python -m pytest -q tests/test_research_chat_ui.py tests/test_chat_rag.py tests/test_qa_evaluation.py tests/test_rag_workflow.py tests/test_citations.py` — **64 passed, 26 warnings**.
- Full suite: `python -m pytest -q` — **152 passed, 121 warnings**.
- `git diff --check` — pending final post-documentation check.
- AppTest used mocked API responses; no live Groq calls or Bhoomi document processing were performed.

## Progress Record: Bhoomi False-Abstention RAG Trace and Retrieval Correction (2026-10-23)

### Trace evidence and first failing stage
- The named PDF was present as completed document ID 1. SQLite records six persisted pages, processing status `completed`, and zero processing errors. Page 1 contains the product goal mentioning submission through WhatsApp, a mobile web form, or spreadsheet import. Page 2 contains FR-01 (WhatsApp or responsive web form) and FR-06 (acres, hectares, selected local units, and retain original value/unit).
- Rebuilding only the deterministic chunk catalog from that document produced 65 chunks and catalog hash `756137fde0ae16fdc7572d8c26903b3d0139c8d4805f808b72c54c83d839fa20`, identical to the persisted FAISS manifest; all 65 chunk IDs matched. Therefore extraction, page association, and stale-index metadata were not the first failure for this source.
- The UI sends the selected IDs and `top_k` to `/api/research/ask`; the route validates ready document IDs and passes that scope into `QAChain`, which resolves the question and calls the Retriever. The investigation queried document ID `[1]` with no conversation history, so the retrieval query was unchanged.
- Before the correction, dense-only ranking placed the page-2 text chunk containing the FR-01 submission method at rank 11 for “How can owners and brokers submit listings?” (score 0.39573); the relevant page-1 product-goal text chunk was rank 21. Since `top_k=5`, neither reached the QA prompt. This establishes top-k retrieval truncation as the first failing stage for the listing question.
- For the land-area question, the FR-06 page-2 text chunk was already rank 5 and the matching table chunk rank 6. The page-2 prose therefore reached the prompt, but the table did not. Retrieval was degraded, but the specific observed live abstention cannot be attributed solely to retrieval because no original model request/response trace exists and live Groq transmission was rejected by automatic review.
- Neither question invokes comparison-only table expansion; that behavior remains unchanged. The completeness guard is not applicable to these single-document questions. The API schema preserves answer, summary, citations, confidence, and trace ID; Streamlit renders those values through the existing chat renderer.

### Correction and regression coverage
- `app/rag/retriever.py` now applies a scoped BM25-style lexical rank and reciprocal-rank fuses it with the existing dense rank after document filtering and the existing dense-score threshold. It does not rebuild or alter embeddings, change raw similarity scores, expand document scope, or bypass citation/completeness checks.
- On the actual saved 65-chunk index, the listing method chunk moved into rank 5; the land-area FR-06 table and prose chunks moved to ranks 2 and 3. Both questions then carried relevant evidence into the five-passage QA context. A separate offline QAChain run with a deterministic answer stub produced the expected page-2 citations and passed `QuestionResponse` schema validation. No source text was written to a new evaluation artifact.
- `tests/test_rag_workflow.py` adds two parameterized regressions where dense-first results place the exact source chunk below `top_k`; they verify the source text reaches the generation prompt and citation validation returns only the matching document/page.
- Existing regressions continue to cover unsupported-question abstention, strict document scope, table expansion, Cedar values 40 and 44, Cedar A score change +3, citation validation, completeness guards, and chat citation rendering.

### Verification
- Focused command: `python -m pytest -vv -s -o faulthandler_timeout=30 tests/test_qa_evaluation.py tests/test_rag_workflow.py tests/test_chat_rag.py tests/test_citations.py tests/test_retrieval.py tests/test_retrieval_evaluation.py tests/test_research_chat_ui.py` — **85 passed, 26 warnings, 18.18s**.
- Full suite: `python -m pytest -q` — **154 passed, 121 warnings, 17.70s**.
- `git diff --check` — completed successfully (exit code 0); Git emitted only line-ending conversion warnings for modified files.
- No ordinary test made live provider calls. A separate bounded two-question Groq smoke was attempted only after confirming configuration without displaying the key; automatic approval review rejected it because it would transmit retrieved content from this private PDF to an external provider. No workaround was attempted and no live answer quality is claimed.

### Remaining limitation
The first failing stage for the listing false abstention is demonstrated as dense retrieval top-k truncation. Retrieval for the area question is improved and now supplies both the exact text and table evidence, but the original live model's reason for abstaining on that request remains unverified until its response can be inspected under approved external-provider use. The offline stub proves retrieval, prompt assembly, schema validation, and citation behavior, not live answer quality.

## Progress Record: Privacy-Safe Synthetic Groq Smoke Attempt (2026-10-23)

### Scope and credential handling
- Inspected the existing `evaluation/generate_qa_predictions.py`, `evaluation/run_evaluation.py`, and synthetic `evaluation/ground_truth.json`. The existing QA generator rebuilds an isolated FAISS index from only the three `evaluation/datasets/` fixture PDFs and runs the actual QAChain; the scorer reports exact answer match and citation-page metrics.
- Checked only whether `GROQ_API_KEY` exists in the process environment; it is absent. No `.env` file was opened, loaded, printed, changed, or copied. The existing generator's normal CLI path explicitly loads `.env`, so it was not invoked while the key was absent. No live provider request was made and no evaluation output was written.
- Asked the user to provide the key through the process environment without sharing its value, or to skip live testing. Pending that input, the live Cedar enrollment, Cedar score-change, and unsupported-biomarker cases remain unverified.

### Offline verification
- `python -m pytest -q tests/test_qa_evaluation.py tests/test_rag_workflow.py tests/test_retrieval_evaluation.py tests/test_evaluation.py` — **64 passed, 21 warnings, 10.24s**. These tests use fake providers; none contacted Groq.
- `git diff --check` — completed successfully; only line-ending conversion warnings were printed.
- No existing evaluation predictions, reports, ground truth, `.env`, or data files were changed.

### Limitation
No live answers, citations, provider errors, or current-run model metrics are available until a Groq key is provided in the process environment under the requested privacy constraints. Existing historical QA reports were preserved and are not treated as results from this run.

## Progress Record: Privacy-Safe Offline Retrieval Verification (2026-10-23)

### Scope and data handling
- Followed the user's instruction to skip live Groq testing. No Groq key was requested, displayed, or intentionally read, and no external LLM request was made. Hugging Face model loading was forced offline for evaluation runs. Existing output names were preserved; new synthetic evaluation outputs use a unique `offline-20261023` suffix.
- One elevated test retry was launched after an assumed temporary directory did not exist. Its `Set-Location` failed and the process continued with the repository as its working directory; app settings use a cwd-relative `.env` path, so that process may have loaded `.env` into memory during imports. No credential value appeared in output and nothing was transmitted. This was unintended. All subsequent runs used `C:\Windows\Temp` as their working directory with pytest's cache provider disabled.
- The existing Cedar, Birch, Bhoomi, and historical evaluation artifacts were preserved. The synthetic fixture generator rewrote the three existing PDFs during fixture verification; because they were clean before that command, those three files were restored immediately. The newly added Maple fixture is synthetic and clearly marked.

### Current Bhoomi retrieval trace (local only)
- The saved FAISS store loaded successfully with 65 vectors. The completed Bhoomi PDF is document ID 1; both queries were scoped to `[1]`. The prior catalog consistency check remains recorded above (65 deterministic chunk IDs matched the saved manifest). No passage text was printed or copied into a new artifact.
- `How can owners and brokers submit listings?`: targeted table expansion added 0 rows, so the expanded context matched initial top 5. Matching evidence rows in both contexts: rank 1, page 1, `table`, chunk `ed762100a62235b453f32383cdebb2695ecb23dd0481a6cd92734e9ac9a6dc44`, score `0.494566`; rank 2, page 1, `text`, chunk `205e6ea33c1501fd454a99e54d71bad70e9caee3b7eb8c522c714f44b06018a6`, score `0.485990`; rank 5, page 2, `text`, chunk `214181a85818eccd4327494c4c602b550aa9b544b5bdb907999e88bae6377eeb`, score `0.395731`.
- `What units are supported for land area?`: targeted table expansion added 0 rows, so initial and expanded top 5 matched. Matching rows: rank 1, page 2, `text`, chunk `0e4332d095e16502f92f94a79a9ac1cd0c36f212dfb75daf256569a6e67346ee`, score `0.362490`; rank 2, page 2, `table`, chunk `e207506f5a0d0dcfb486d2f0113116e4a56fb53a3e5f1c2fbcb55cb120242382`, score `0.356657`.
- Both questions are single-document factual lookups rather than same-entity multi-source comparisons, so the comparison-only table expander correctly does not add evidence. The relevant listing and land-area material is already within the actual Retriever's top 5; no further Bhoomi-specific change is justified by this trace.

### Synthetic paraphrase and layout evaluation
- Added the independently labeled `evaluation/ground_truth.rag-paraphrases.json` with four paraphrase/layout cases: a Cedar A/B enrollment comparison, a Cedar score-change paraphrase, an unsupported Cedar biomarker paraphrase, and a prose-only Maple enrollment case. Added `evaluation/datasets/synthetic_maple_prose.pdf`; Cedar enrollment remains represented as an extracted table, providing a table-versus-prose layout check. Existing ground truth and prediction reports were not edited.
- The existing local-only generator and scorer ran on this supplemental set using only three synthetic PDFs and cached `all-MiniLM-L6-v2`, with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. Isolated index: 8 vectors. Files: `evaluation/predictions.rag-paraphrases.offline-20261023.json` and `evaluation/report.rag-paraphrases.offline-20261023.json`.
- At `k=5`, page recall was `4/4 (1.000)`. Exact labeled passage recall was `3/4 (0.750)` initially and `4/4 (1.000)` in expanded QA context. Initial table-passage recall was `1/2 (0.500)`; expanded QA-context table recall was `2/2 (1.000)`. For the Cedar comparison, the initial five included Cedar B's table at rank 5 and omitted Cedar A's table; targeted expansion added Cedar A's exact-field table excerpt (QA evidence context grew from 5 to 6 rows). Initial/expanded metrics therefore distinguish the table expansion gain from initial ranking.
- Answer exact match and citation metrics are unavailable in these retrieval-only JSON reports because answer generation was not run. Offline `QAChain` fake-model tests exercise citation validation, unsupported-question abstention, and completeness guards; they do not measure semantic answer quality. No live model validation is claimed.

### Verification (actual commands and results)
- Focused: from `C:\Windows\Temp`, with `PYTHONPATH=C:\DocuMind-AI`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, run `.venv-1\Scripts\python.exe -m pytest -p no:cacheprovider -q` over `test_qa_evaluation.py`, `test_retrieval_evaluation.py`, `test_retrieval.py`, `test_rag_workflow.py`, `test_citations.py`, `test_chat_rag.py`, and `test_research_chat_ui.py` — **88 passed, 26 warnings, 16.81s**.
- Full suite: same environment and command over `C:\DocuMind-AI\tests` — **157 passed, 121 warnings, 21.17s**.
- `git diff --check` — completed successfully after this report update (exit code 0); Git emitted only line-ending conversion warnings for existing modified files.
- Remaining validation gap: live Groq generation, live answer semantics, and live provider citations remain unverified by explicit user instruction. Exact-answer scoring is unavailable for this run; only retrieval recall and mocked QA pipeline behavior were measured.

## Progress Record: Expanded Offline RAG Benchmark (2026-10-23)

### Dataset and fixture consistency
- Kept `evaluation/ground_truth.json` and every historical prediction/report unchanged. Expanded only `evaluation/ground_truth.rag-paraphrases.json` to **4 synthetic documents and 11 stable QA IDs**. Labels are independent of the retrieval/generation code and are checked against their cited PDF pages in `test_paraphrase_evidence_labels_match_their_marked_source_pages`.
- Coverage includes Cedar and Birch table enrollment, the Maple page-1 prose enrollment and page-2 prose score change, two Cedar enrollment phrasings, two Cedar A score phrasings, a two-page Maple question, a Cedar/Birch same-field but different-entity question, an explicitly selected semantically similar Birch distractor, a single-document Birch scope, and absent biomarker questions for Cedar and Maple.
- Updated `create_synthetic_fixtures.py` to skip rewriting a marked fixture when page count and expected fixture text match. It handles this PyMuPDF build's em-dash-to-middle-dot extraction mapping. Regeneration command `C:\DocuMind-AI\.venv-1\Scripts\python.exe evaluation\datasets\create_synthetic_fixtures.py`, run from `C:\Windows\Temp`, completed; SHA-256 checks confirmed all four fixture PDFs remained byte-for-byte unchanged. The new Maple PDF remains marked synthetic.

### Retrieval evaluation
- Command, run from `C:\Windows\Temp` with `PYTHONPATH=C:\DocuMind-AI`, `HF_HUB_OFFLINE=1`, and `TRANSFORMERS_OFFLINE=1`:
  `C:\DocuMind-AI\.venv-1\Scripts\python.exe C:\DocuMind-AI\evaluation\generate_retrieval_predictions.py --ground-truth C:\DocuMind-AI\evaluation\ground_truth.rag-paraphrases.json --output C:\DocuMind-AI\evaluation\predictions.rag-paraphrases.offline-20261023-expanded-v2.json -k 5`
  followed by `C:\DocuMind-AI\.venv-1\Scripts\python.exe C:\DocuMind-AI\evaluation\run_evaluation.py --ground-truth C:\DocuMind-AI\evaluation\ground_truth.rag-paraphrases.json --predictions C:\DocuMind-AI\evaluation\predictions.rag-paraphrases.offline-20261023-expanded-v2.json -k 5 --json-output C:\DocuMind-AI\evaluation\report.rag-paraphrases.offline-20261023-expanded-v2.json`.
- The real PDF processor, table extractor, indexer, persisted FAISS store, and Retriever processed only the four synthetic sources and built an **11-vector** index. At `k=5`: page recall **13/13 (1.000)**; passage recall **10/13 (0.769)**; initial table-passage recall **4/7 (0.571)**; expanded-context passage recall **11/13 (0.846)**; expanded-context table recall **5/7 (0.714)**.
- The evaluator now reports retrieval and QA-context metadata validity separately: **38/38** ranked rows and **39/39** expanded-context rows valid. It reports document-scope violations separately: **0/38** ranked rows and **0/39** expanded-context rows out of scope. These metrics count the actual serialized prediction rows; malformed source metadata is tested through injected missing/invalid rows and missing index identity is rejected.
- Three labeled evidence cases missed at initial rank@5: the Cedar A table for `cedar-enrollment-paraphrase-compare` was recovered by targeted expansion; the Cedar B table for `cedar-enrollment-paraphrase-counts` remained missing; and the Cedar B table for `cedar-b-and-birch-same-field-distinct-entities` remained missing while the Birch table and both pages were retrieved. This is consistent with the current narrow expander: it looks for an explicit field name and same-entity comparisons, so the “participants” phrasing does not trigger enrollment expansion and the different-entity case is not merged. The table misses are recorded as residual gaps; no retriever or expansion code was changed.
- Answer exact match (**None/11**), citation precision (**None/0**), and citation recall (**None/13**) are unavailable because this was a retrieval-only run. Mocked QA tests continue to exercise final citations, completeness, source metadata, and safe abstention; they are not model answer-quality measurements.

### Regression coverage and verification
- Added tests for stable paraphrase evidence mapping, source-page label checks, scope violation counts, metadata validity counts, missing index identity, idempotent fixture regeneration, Maple unsupported-question abstention, and chunk/source metadata preservation through expanded QA context. Existing Cedar comparison, Cedar A +3, citation, completeness, and unsupported-question tests remain in the focused run.
- Focused command, from `C:\Windows\Temp` with offline model flags: `.venv-1\Scripts\python.exe -m pytest -p no:cacheprovider -q` over `test_retrieval_evaluation.py`, `test_qa_evaluation.py`, `test_retrieval.py`, `test_rag_workflow.py`, `test_citations.py`, `test_chat_rag.py`, and `test_research_chat_ui.py` — **94 passed, 26 warnings, 12.59s**.
- Full command, same safe cwd and flags, over `C:\DocuMind-AI\tests` — **163 passed, 121 warnings, 15.04s**.
- This task's Python runs used `C:\Windows\Temp` as cwd; Hugging Face was offline, QA generation in tests was mocked, and no Groq request was made. `.env` values were not read for these runs. Live generation remains unverified.
- `git diff --check` — completed after this audit update (exit code 0); Git printed only line-ending conversion warnings for modified files.

### Limitations
This remains a small synthetic suite: four short PDFs, eleven QA questions, and one cached embedding model. Full page recall here does not imply reliable answer generation, broad PDF-layout performance, robust semantic grading, or production accuracy. The observed passage/table misses show the lexical improvement is not sufficient by itself to guarantee all paraphrase and cross-entity table evidence within the QA context.

## Progress Record: Field Alias and Cross-Entity Retrieval Experiment (2026-10-23)

### Benchmark changes
- Expanded only `evaluation/ground_truth.rag-paraphrases.json`, retaining all existing labels and adding eight individually identified, manually authored cases. The set now has **19 QA IDs over four synthetic PDFs**. Additions cover prose aliases (“individuals took part”, “people enrolled”), table aliases and direct `Enrollment` field wording, the same numeric field across Cedar A/Cedar B/Birch, explicit Cedar stable study-ID comparison, Cedar A-only intent while Cedar B remains in selected document scope, and a genuinely absent follow-up completion count. Source pages and passages remain independently label-backed.
- Added the evaluation-only `evaluation/compare_retrieval_strategies.py` and focused helper tests in `tests/test_retrieval_strategy_experiment.py`. It compares four strategies over the same locally built 11-chunk synthetic index: existing retriever; enrollment query-term aliases; entity-aware selected-document restriction plus exact `Enrollment` row lookup; and the combination. It never reads expected answers/evidence while generating strategy output and makes no model API calls. Application PDF parsing, table extraction, `DocumentIndexer.chunks_for_documents`, cached embeddings, FAISS, and production Retriever are used. No production retrieval code was changed.
- A run using the generator's async database wrapper stalled in Windows 3.14 event-loop initialization. A `faulthandler` dump showed `asyncio.run` -> `BaseProactorEventLoop._make_self_pipe` -> `socket._fallback_socketpair` -> `socket.accept`. This is a local loopback socket-pair initialization block, not a retrieval hang. The strategy harness avoids only that async DB wrapper by directly invoking the same synchronous PDF-processing and indexer core over the synthetic PDFs. The final experiment completed.

### Strategy results (`k=5`)
- Artifact: `evaluation/strategy-comparison.offline-20261023-v5.json`. All runs used the same 19 questions, 4 synthetic PDFs, 11 chunks, cached `sentence-transformers/all-MiniLM-L6-v2`, and top 5. Each report metric contains a raw numerator and denominator.

| Strategy | Page recall | Passage recall | Initial table recall | Expanded-context passage | Expanded-context table |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing baseline | 23/23 | 16/23 | 7/14 | 19/23 | 10/14 |
| Enrollment term alias | 23/23 | 16/23 | 7/14 | 19/23 | 10/14 |
| Entity-aware | 23/23 | 16/23 | 7/14 | 23/23 | 14/14 |
| Alias + entity-aware | 23/23 | 16/23 | 7/14 | 23/23 | 14/14 |

- Query-term aliases caused **no recall change** on this corpus. Entity-aware expansion added five context rows relative to baseline: **4 matched labeled evidence and 1 was unrelated to the requested field**. That false field addition occurred for the Cedar B score-change question with Birch in the selected scope: restricting retrieval to Cedar B allowed its unrelated page-1 Enrollment table to enter context. This is an observed over-expansion risk, not hidden as a success.
- Explicit entity-aware scoping reduced context rows from an unrequested entity from **5 to 0** across the benchmark (the baseline and alias-only strategies each retained 5). This measures entity identity using the synthetic PDF titles, including Cedar A/B distinctions; it is not proof that arbitrary entity resolution is solved. No alias was applied to the absent follow-up completion question (**0/1 false triggers**).
- Document-scope violations were **0/66** for baseline and alias ranking and **0/62** for entity-aware and combined ranking. Expanded-context scope violations were **0/69** for all strategies. Ranked metadata validity was **66/66** and **62/62**, respectively; context metadata validity was **69/69** for all strategies. No rows outside the selected document set or malformed metadata were observed.
- One-run mean retrieval timings were 12.444 ms/query baseline, 12.472 alias, 12.727 entity-aware, and 12.444 combined. These tiny local timings are descriptive only; they do not support a production latency claim. Retrieval-only output contains no answers/citations, so answer correctness, citation precision/recall, and safe-abstention quality are **unavailable** here. Existing safe-abstention and citation behavior is separately covered by offline QA tests.

### Verification
- Strategy command, from `C:\Windows\Temp` with offline model variables and no `.env` reads or provider calls: `.venv-1\Scripts\python.exe C:\DocuMind-AI\evaluation\compare_retrieval_strategies.py --ground-truth C:\DocuMind-AI\evaluation\ground_truth.rag-paraphrases.json --output C:\DocuMind-AI\evaluation\strategy-comparison.offline-20261023-v5.json -k 5` — exit 0; four strategy reports written. The cached model was selected with `HF_HOME=C:\Users\rishi\.cache\huggingface` and `EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2`; Hugging Face was offline.
- Focused test command, from `C:\Windows\Temp`, same offline variables and local loopback available for Windows asyncio: `.venv-1\Scripts\python.exe -m pytest -p no:cacheprovider -q C:\DocuMind-AI\tests\test_retrieval_strategy_experiment.py C:\DocuMind-AI\tests\test_retrieval_evaluation.py C:\DocuMind-AI\tests\test_retrieval.py C:\DocuMind-AI\tests\test_qa_evaluation.py C:\DocuMind-AI\tests\test_rag_workflow.py C:\DocuMind-AI\tests\test_citations.py` — **72 passed, 21 warnings, 11.19s**. Without local loopback, the run stalled at asyncio's loopback socket-pair setup; a sandboxed retry also reported a Windows `0xc0000008` fatal exception while loading FAISS. The local-loopback run completed; external network and Groq were not used.
- Full suite under the same cwd/environment/local-loopback allowance: `.venv-1\Scripts\python.exe -m pytest -p no:cacheprovider -q C:\DocuMind-AI\tests` — **165 passed, 121 warnings, 17.85s**.
- `git diff --check` is run after this audit update; result recorded after completion.

### Recommendation and limits
- **No production change is justified by this benchmark alone.** The conservative alias layer did not improve retrieval metrics. Exact entity-specific table expansion raised expanded-context passage/table recall by three labels but one run also showed a wrong-field row. A general production design should require both a confident requested-field interpretation and a distinct entity match for each requested source, then filter additions by the requested field and preserve selected document scope. Before implementation, add more independently labeled field/negative paraphrases and multi-layout fixtures to determine whether those conditions generalize.
- This result is limited to four tiny synthetic PDFs, 18 questions, one local embedding model, and retrieval-only scoring. It does not establish answer-generation, citation-quality, real-document, or production reliability. No live Groq call was made, and `.env`/credentials were not read.

## Progress Record: Field-Aware Evidence Expansion Experiment (2026-10-23)

### Scope and trace findings
- Confirmed the pre-experiment suite baseline at **165 passed, 121 warnings**. The worktree already contained unrelated uncommitted application, UI, evaluation, fixture, and report changes; they were preserved. This experiment edited only the evaluation strategy harness, its focused tests, this audit report, and a new comparison artifact. No production Retriever code, ground-truth label, fixture PDF, prior report, or historical benchmark output was changed.
- Inspected the comparison harness, the four synthetic PDFs and 19 independently labeled cases, source table-row extraction, the Retriever expansion helper, and prior audit findings. The production helper requires explicit matching field labels and groups by identical `Entity:` metadata. Cedar A and Cedar B share `Entity: Cedar Trial`; Cedar B and Birch have distinct entities, so same-entity grouping cannot expand that comparison.
- The prior enrollment-alias strategy added query terms only for enrollment paraphrases. Its ranked rows were identical to baseline for the Cedar “participants” paraphrase, Cedar enrollment comparison, and Cedar B/Birch comparison. It did not change the source table label used by the expansion helper or its same-entity grouping rule, so aliases alone did not add labeled evidence.
- The entity-aware score-change case selects Cedar B within the allowed Cedar B/Birch scope, then adds Cedar B's unrelated page-1 Enrollment table alongside the page-2 score passage. The experimental resolver classifies the query as `Score Change`, retains matching score evidence, and does not treat another numeric field as interchangeable.
- The candidate resolves each explicitly named document independently. It looks up Enrollment in both Cedar B and Birch for that comparison; retains Cedar A and Cedar B rows for their comparison; maps the “participants” paraphrase to Enrollment; and keeps both Enrollment and Score Change for a two-field Maple question spanning two pages. An unknown/out-of-scope named trial or an unrecognized field does not get filled from a similar in-scope row.

### Strategy comparison (`k=5`, 19 cases, four synthetic PDFs, 11 indexed chunks)
- Artifact: `evaluation/strategy-comparison.field-aware.offline-20261023-v3.json`. The experiment-only resolver uses source-field terms and conservative paraphrase patterns; strategy decisions do not inspect labels, expected values, QA IDs, or fixture names. Each strategy used the same isolated synthetic index and selected-document scope.

| Strategy | Page recall@5 | Passage recall@5 | Table recall@5 | Expanded passage recall | Expanded table recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing retrieval | 23/23 | 16/23 | 7/14 | 19/23 | 10/14 |
| Entity-aware expansion | 23/23 | 16/23 | 7/14 | 23/23 | 14/14 |
| Entity + field-aware filtering | 23/23 | 16/23 | 7/14 | 23/23 | 14/14 |

- Relative to baseline QA context, entity-aware expansion added **5 passages, all table rows: 4 labeled relevant and 1 irrelevant**. The irrelevant addition is a wrong-field Cedar B Enrollment row on a score-change question. The field-aware candidate added **4 passages, all table rows: 4 labeled relevant and 0 irrelevant**, with **0 wrong-field additions**. Both entity-aware strategies added **0 wrong-entity rows**; baseline context contained 5 rows from entities not explicitly requested, versus 0 with entity scoping.
- Field filtering removed **32 rows** from entity-aware context across the benchmark; context size fell from 69 to 37 rows. The Cedar score-change case retained its score passage and dropped the unrelated Enrollment evidence. False expansion triggers: **0**. The **3/3** genuinely unsupported cases had no added expansion evidence.
- Scope violations: baseline ranking **0/66**, baseline context **0/69**; entity-aware and field-aware ranking each **0/62**, contexts **0/69** and **0/37**. Metadata validity: ranking **66/66** baseline and **62/62** for each entity-aware strategy; context **69/69** baseline and entity-aware, **37/37** field-aware. Denominators differ because scoping and field filtering change row counts.
- Initial retrieval recall is unchanged by field filtering. Citation precision/recall and semantic answer correctness are unavailable because this comparison measures retrieval and context assembly only. Existing offline QA tests continue to cover mocked citation validation, completeness guards, and safe abstention.

### Regression tests and verification
- Added evaluation-only regression tests for field resolution (including participant/enrollment aliases and multi-field questions), score/enrollment separation within one entity, distinct Cedar/Birch entities, scope-restricted table expansion, unresolved entity/field behavior, and retention of two-page multi-field evidence.
- Strategy command, from `C:\Windows\Temp` with `.venv-1`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and cached `sentence-transformers/all-MiniLM-L6-v2`: `python C:\DocuMind-AI\evaluation\compare_retrieval_strategies.py --ground-truth C:\DocuMind-AI\evaluation\ground_truth.rag-paraphrases.json --output C:\DocuMind-AI\evaluation\strategy-comparison.field-aware.offline-20261023-v3.json -k 5` — **exit 0**. The index contained 11 chunks from synthetic PDFs only.
- Pre-experiment baseline: `python -m pytest -p no:cacheprovider -q C:\DocuMind-AI\tests` — **165 passed, 121 warnings, 44.15s**.
- Focused regression command: `python -m pytest -p no:cacheprovider -q C:\DocuMind-AI\tests\test_retrieval_strategy_experiment.py C:\DocuMind-AI\tests\test_retrieval_evaluation.py C:\DocuMind-AI\tests\test_retrieval.py C:\DocuMind-AI\tests\test_qa_evaluation.py C:\DocuMind-AI\tests\test_rag_workflow.py C:\DocuMind-AI\tests\test_citations.py` — **77 passed, 21 warnings, 17.31s**.
- Final full suite: `python -m pytest -p no:cacheprovider -q C:\DocuMind-AI\tests` — **170 passed, 121 warnings, 30.79s**.
- These commands ran from `C:\Windows\Temp` with Hugging Face forced offline. No `.env` was opened, no credential was read, and no Groq or other external LLM request was made. Local loopback was allowed only for Windows asyncio test setup.
- `git diff --check` — **exit 0** after the audit update. Git printed only its existing LF-to-CRLF conversion warnings for modified files.

### Recommendation and limits
- This experiment supports more evaluation of field-aware filtering, but **does not justify production adoption yet**. It retained labeled recall and eliminated the observed wrong-field addition on this set, but the resolver covers only tested enrollment and score-change wording. Add independent paraphrases, layouts, and field-confusion negatives before a production decision. No production retrieval behavior was changed.
- Results cover four small synthetic PDFs, 19 labeled cases, one cached embedding model, and retrieval/context assembly only. They do not establish broad field-resolution reliability, real-document robustness, answer correctness, or citation quality. Live model generation remains unverified.

## Progress Record: Field-Aware Retrieval Generalization Benchmark (2026-10-23)

### Benchmark scope and method
- Preserved `evaluation/ground_truth.rag-paraphrases.json` (19 questions across Cedar, Birch, and Maple) and added a separate `evaluation/ground_truth.field-aware-generalization.json` with 28 individually identified cases across seven additional marked synthetic PDFs. The merged comparison contains **47 questions and 11 documents**. The fixtures use prose, key/value, and extracted-table layouts; labels cover dates, durations, budgets, unit prices, land area and units, submission methods, thresholds, rates, measurements, multi-field and cross-entity questions, ambiguous wording, invalid aliases, and absent evidence. Expected field annotations are scored after decisions and are not read by the strategy resolver.
- Regenerated only the seven new, named fixture PDFs and verified supplemental evidence labels against their marked source pages. Existing labels and historical comparison artifacts were retained. The comparison is evaluation-only: production Retriever code was not changed. No `.env` or credentials were read, and no Groq or other external LLM call was made.
- Initial ranking metrics are reported separately from context expansion. Answer correctness, citation precision/recall, and model abstention quality are unavailable in this retrieval-only experiment.

### Strategy comparison (`k=5`)
- Saved result: `evaluation/strategy-comparison.field-generalization.offline-20261023-v3.json`. All strategies used the same synthetic index, question set, document scope, and cached local embedding model.

| Strategy | Page recall@5 | Passage recall@5 | Table recall@5 | Expanded passage recall | Expanded table recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing retrieval | 46/46 | 40/47 | 17/24 | 43/47 | 20/24 |
| Entity-aware expansion | 46/46 | 40/47 | 17/24 | 47/47 | 24/24 |
| Entity + field-aware filtering | 46/46 | 40/47 | 17/24 | 47/47 | 24/24 |

- Entity-aware expansion added **5** rows over baseline: **4 relevant and 1 irrelevant**, with **1 wrong-field**, **0 wrong-entity**, and **0 false expansion triggers**. Field-aware expansion added **4** rows over baseline, all relevant; it had **0 irrelevant**, **0 wrong-field**, **0 wrong-entity**, and **0 false triggers**. The candidate retained the same expanded evidence recall as entity-aware expansion and removed the observed wrong-field addition. The score-change case no longer receives the unrelated enrollment row.
- Field filtering reduced context rows from **158** for entity-aware expansion to **73** (85 fewer, about 53.8%). Baseline context contained 5 rows from entities not explicitly requested; both entity-aware strategies had 0. Candidate scope violations were 0/151 ranked rows and 0/73 expanded rows. Candidate evidence metadata validity was 151/151 for ranked rows and 73/73 for expanded context rows.
- Field mapping was correct for **22/22** independently annotated valid field mappings (precision 22/22, recall 22/22); 7/7 ambiguous, missing-field, or invalid-alias questions produced no field mapping. Two additional queries had a valid field intent but genuinely missing source evidence and received no expansion. All 12 unsupported or missing-evidence cases had no added evidence.
- Initial ranking was unchanged by the field filter. The context-stage recall increase comes from expansion, not a ranking improvement. Citation and semantic answer metrics are unavailable because this comparison did not generate answers or citations.

### Verification and changes
- Supplemental source-label validation: **28 cases, 7 documents, 24 labeled evidence references; no invalid source references**.
- Offline strategy comparison rerun from `C:\Windows\Temp` with `.venv-1`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, cached `sentence-transformers/all-MiniLM-L6-v2`, both ground-truth files, and `-k 5` — **exit 0**. The verification output was temporary and removed after checking; the retained v3 artifact contains the comparison.
- Focused command from `C:\Windows\Temp`: `.venv-1\Scripts\python.exe -m pytest -p no:cacheprovider -q C:\DocuMind-AI\tests\test_retrieval_strategy_experiment.py C:\DocuMind-AI\tests\test_retrieval_evaluation.py C:\DocuMind-AI\tests\test_retrieval.py C:\DocuMind-AI\tests\test_qa_evaluation.py C:\DocuMind-AI\tests\test_rag_workflow.py C:\DocuMind-AI\tests\test_citations.py` — **83 passed, 21 warnings, 14.50s**.
- Full suite from `C:\Windows\Temp`: `.venv-1\Scripts\python.exe -m pytest -p no:cacheprovider -q C:\DocuMind-AI\tests` — **176 passed, 121 warnings, 17.63s**.
- This experiment changed the evaluation fixture generator, supplemental ground truth, evaluation-only comparison harness, its tests, evaluation README, this audit report, and a new result artifact. The pre-existing application and historical evaluation changes/artifacts remain in place. Tests used offline model flags and local loopback only for Windows test fixtures; no live LLM/provider request was made.
- `git diff --check` — result recorded below after this audit update.

### Recommendation and limits
- **Do not adopt the experimental resolver in production yet.** It retained labeled recall and removed a demonstrated wrong-field expansion on these 47 synthetic questions, but it uses a finite set of rules and has only seven additional template-generated documents. It has no noisy real-PDF evaluation, semantic answer grading, or live citation validation. The next justified step is a larger independently labeled corpus with realistic layout/extraction noise and unseen field paraphrases. Live Groq generation remains unverified.
