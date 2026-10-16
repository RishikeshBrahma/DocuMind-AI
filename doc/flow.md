# Runtime flows

This describes the intended end-to-end behavior and marks gaps where the current implementation is only a scaffold. See `report_audit.md` for concrete module status.

## Document processing

```mermaid
flowchart TD
  A[Upload PDF] --> B[Create document record and store original]
  B --> C[Extract text per page]
  C --> D{Page has enough text?}
  D -- No --> E[OCR fallback and record method]
  D -- Yes --> F[Keep native text]
  E --> G[Extract tables with page references]
  F --> G
  G --> H[Normalize page blocks without losing provenance]
  H --> I[Persist processed text, metadata and chunks]
  I --> J[Select task schema and relevant evidence]
  J --> K[LLM structured extraction]
  K --> L[Parse JSON and validate schema/rules]
  L --> M[Detect missing, duplicate and conflicting claims]
  M --> N{Review required?}
  N -- Yes --> O[Reviewer inspects evidence; approve, edit, reject, or leave unresolved]
  N -- No --> P[Mark complete]
  O --> Q[Write review event and preserve prior value]
  P --> R[Export approved data and issue/evidence information]
  Q --> R
```

Intended state progression: `uploaded -> processing -> review_required | complete | failed`. Keep failure explicit and preserve an actionable error. The current repository does not yet provide one orchestrator that performs this entire path.

## Research question answering

```mermaid
flowchart LR
  A[Question + optional document IDs] --> B[Embed query]
  B --> C[FAISS top-k retrieval]
  C --> D[Filter to selected documents]
  D --> E[Assemble passages with filename and page]
  E --> F[Generate answer from evidence only]
  F --> G[Verify/format citations against retrieved passages]
  G --> H[Answer + supporting excerpts + citations]
```

If no adequate evidence is retrieved, return an insufficiency response rather than an unsupported answer. Comparison follows the same evidence path separately for each requested paper, then structures method, dataset, findings, and limitations with citations.

## Review and conflict loop

Compare claims only when entity, field, and relevant context are comparable. Present competing values side by side with source pages/snippets. A human decision changes review state and adds an audit event; it must not erase the original claim or the other document's claim.

## Export

Select approved records by default. Include source filename/document identifier, evidence page where available, schema, validation status, and review state. Optionally include separate review-required and conflict/evidence sheets. Export is a generated artifact; never modify an existing workbook implicitly.

