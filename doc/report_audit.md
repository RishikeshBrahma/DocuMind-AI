# Project report and implementation audit

## Purpose and sources

This audit compares the repository snapshot with `DocuMind_AI_Project_Blueprint.pdf` and the root README. The blueprint is the proposed product specification; this file records what the checked-in code currently demonstrates. It is not a runtime test report.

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
- Upload checks only the filename suffix, reads the full file in memory, and writes under the supplied filename. The blueprint's stronger content/size validation and duplicate policy are not implemented here.
- The upload endpoint does not itself parse, extract, index, or update processing status. Document records therefore do not represent a complete processing lifecycle yet.
- Processed pages/chunks are not represented as database tables in the current models. Field-level evidence, OCR method/status, and page references are not persisted alongside extraction JSON.
- Current extraction endpoint assumes document text is already present; the visible document workflow does not populate persisted `processed_text`.
- Schema definitions and extraction schema choices are inconsistent: extraction lists include patent, while schema validation has no patent schema and clinical-trial validation is partial.
- Conflict detection compares selected fields by literal normalized string/list inequality and attaches document IDs, but not source snippets/pages. Different abstracts/findings can be reported as conflicts without entity/context reasoning.
- Review API exposes approve/edit/reject but not a mark-unresolved action or structured review queue. Export currently includes extracted key/value pairs, not approval filtering, provenance, issue sheets, or evidence sheets.
- FAISS persistence exists, but an end-to-end indexing path that loads document pages, builds/updates the shared index, and connects upload to indexing is not established by the inspected workflow.
- RAG metadata carries document ID and page but does not show a durable mapping to filename/source excerpt in the API result. Citation extraction should be checked for claim-level support; a citation marker alone does not establish entailment.
- Evaluation has a starter script and small ground-truth JSON, not the blueprint's proposed labelled corpus or full metrics. Blueprint dataset sizes are goals, not available data.
- Authentication, upload size limits, retention policy, deletion of stored files/index entries, background jobs, retry/backoff, and deployment configuration need explicit implementation decisions.
- CORS is configured permissively in the current app; deployment settings should be reviewed before exposing the API.

## Report-ready product description

DocuMind-AI is intended as an academic MVP for processing research papers and structured reports. Its design combines PDF text/table extraction and OCR fallback with schema-guided LLM extraction, deterministic quality checks, human review, Excel export, and retrieval-augmented research with page-level citations. The central design requirement is traceability: derived values and answers should remain inspectable against the original document and page.

The repository reflects this architecture through separate ingestion, AI, validation, RAG, review, persistence, export, API, and Streamlit modules. It contains working-looking component implementations and starter tests, but the overall product pipeline is not complete: workflow nodes are placeholders, upload is not connected to processing/indexing, and evidence/page provenance is not consistently persisted through extraction, review, and export. Claims of end-to-end completion should wait until these gaps are closed and verified on a labelled corpus.

## Suggested report sections / evidence to gather later

- Problem statement, intended users, scope, explicit non-goals, and system requirements from the blueprint.
- Architecture and data-flow diagram; explain why SQLite + FAISS is the low-dependency local MVP and identify hosted Groq as an external dependency.
- Data model and provenance strategy, including how source pages connect to chunks, extracted fields, conflicts, review events, and citations.
- Evaluation method: dataset composition/licensing, annotation protocol, baselines, metric definitions, model/prompt/config versions, and hardware.
- Results only after running the labelled evaluation; report sample counts and limitations alongside each metric.
- Privacy/security and operational limits: secret handling, document retention/deletion, upload validation, provider data sharing, and free-tier quotas.
- Demo evidence for a complete two-document workflow: upload, inspect source pages, review a conflict, correct/approve, export, and answer a cited question.

## Recommended milestone order

1. Connect upload to durable page parsing and visible processing/error states.
2. Persist page evidence and wire extraction to schema validation and issue creation.
3. Make review edits auditable and expose conflict evidence and unresolved state.
4. Build/update FAISS from persisted pages and return filename/page/excerpt citations.
5. Filter exports appropriately and include provenance/status.
6. Run a labelled evaluation and capture report/demo evidence.

