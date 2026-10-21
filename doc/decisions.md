# Project decisions

This file is the working decision record for DocuMind-AI. It combines the project blueprint with the repository's current shape. Treat blueprint-only items as target requirements, not proof they are implemented.

## Product boundary

- Build a four-week academic MVP for document processing and research over PDF papers/reports.
- The two user-facing jobs share one foundation: page-aware, traceable document content.
- MVP journeys: upload and process; extract, validate, review and export; ask evidence-grounded questions; compare papers; inspect conflicts.
- Keep the first release deterministic and explainable. No fine-tuning, voice, knowledge-graph UI, or autonomous multi-agent system.
- Do not claim universal PDF/language/layout support. Fail visibly when extraction, validation, retrieval, or citation support is incomplete.

## Architecture choices

- Keep the existing Python stack: Streamlit UI, FastAPI API, SQLAlchemy persistence, SQLite local default, Groq for hosted generation, LangGraph only for explicit workflow control, Sentence Transformers plus local FAISS for retrieval, OpenPyXL for XLSX.
- Keep ingestion, AI extraction, validation, retrieval, review, persistence, and export as separate responsibilities under `app/`.
- Preserve one source of truth: uploaded originals are immutable evidence; derived text, extracted values, normalized values, review decisions, and exports are separate artifacts.
- Preserve page-level provenance from parse through chunks, extraction/evidence, citations, review, and export. A result without a resolvable source page is incomplete.
- Keep SQLite + FAISS as the local MVP path. Supabase/Postgres/pgvector is an optional deployment decision, not a baseline dependency.
- Process each uploaded PDF synchronously before returning from upload; PDF ingestion never calls Groq. Persist page records in the existing `metadata_json` column and keep `processed_text` as a page-marked, extraction-compatible text view.
- Use Groq only through environment-configured credentials/model. The service is hosted and quota/model availability can change; never commit secrets or imply the LLM provider is open source.

## Data and integrity rules

- Missing values stay null/unknown and create a validation or review issue; do not fill by inference.
- Keep raw LLM output, normalized/validated output, and reviewer-edited output distinguishable. Never silently overwrite the source or discard uncertain values.
- Conflicts are competing claims, not a system-selected winner. Preserve both values and both source references; let a reviewer resolve or leave unresolved.
- Match conflict records by exact shared stable identifier first, then exact explicit `entity` label, then exact title only when entity labels or stable identifiers do not contradict. If an explicit entity label agrees but stable identifiers differ, retain the pair as a conflict and attach the differing identifiers and their provenance. If equal titles have contradictory identifiers or entity labels and no stronger shared identity, report an identity ambiguity without merging the records. Field names, fuzzy text similarity, and coincidental values are never identity evidence.
- Confidence is not calibrated by default. Do not expose a numeric confidence as meaningful unless its definition and evaluation are documented.
- Review actions need actor, timestamp, action, and before/after details in the audit trail.
- Export should preserve source identity, page/evidence when available, and validation/review state. Never overwrite an existing master workbook without explicit mapping and approval.

## Implementation guidance

- Reuse existing modules before introducing new abstractions. Keep changes aligned with current module ownership.
- Prefer page-aware snippets as LLM input over sending a whole large PDF. Validate structured output deterministically after generation.
- OCR is a fallback for pages with insufficient extracted text; record which pages used OCR and surface OCR uncertainty.
- Retrieval must filter to selected document IDs and keep document/page metadata attached to each chunk. Answers must be grounded only in retrieved evidence and state when evidence is insufficient.
- Build a narrow complete path before adding features: two PDFs through ingestion, extraction/validation, conflict review, export, and cited cross-document QA.
- Keep evaluation fixed and labelled. Track extraction, issue/conflict detection, retrieval, citation support, answer faithfulness, and processing/query time; record corpus size and model/prompt configuration.

## Decisions still open

- Whether a job/queue abstraction is needed beyond synchronous MVP ingestion. Current upload processing is synchronous; vector indexing remains a separate rebuild step.
- Whether page records should move from `metadata_json` into normalized page/evidence tables. The current schema stores page-level provenance as JSON and does not store field-level extraction evidence.
- Which report/document schemas are truly in MVP scope. Existing extraction supports research paper, clinical trial, and patent field lists, but the validator covers only research paper and a partial clinical-trial schema.
- What upload size/type limits, duplicate-file policy, retention/deletion policy, authentication, and deployment target to enforce. The blueprint describes several but current behavior is incomplete.
- What labelled dataset is available and its licensing. Evaluation targets in the blueprint are goals, not an existing corpus.

