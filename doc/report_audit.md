# Project report and implementation audit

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

