# Own the mental model

## One-sentence model

DocuMind-AI turns immutable PDFs into page-addressable evidence, derives structured claims from that evidence, checks the claims deterministically, asks a human to resolve uncertainty, and reuses the same evidence for cited research answers.

## The five things to keep separate

1. **Source** — original PDF and its identity. It is never edited by processing.
2. **Evidence** — page text, table cells, OCR output, chunks, and source references. Evidence says what the document contains; it is not yet a normalized fact.
3. **Claim** — a field/value proposed by extraction, with schema, source evidence, and extraction metadata.
4. **Decision** — validation issue, detected disagreement, and human review action. A model proposal is not an approval.
5. **Output** — cited answer or exported workbook assembled from claims and evidence, with status and provenance intact.

## Mental model for a document

```text
PDF (immutable)
  -> pages / tables / OCR text (evidence, page-aware)
  -> chunks (same document + page identity)
  -> extracted claims (schema-bound, ideally field-level evidence)
  -> validation issues and cross-document candidate conflicts
  -> human decision + audit event
  -> approved export / evidence-grounded answer
```

## Invariants for anyone changing the code

- Never lose the link from a value or passage back to its document and page.
- Never silently turn missing, malformed, conflicting, or low-evidence output into a valid fact.
- Never treat lexical mismatch alone as proof two claims contradict; normalize and compare like-for-like claims, including time/context where relevant.
- Never use model-written citations as proof. Confirm the cited document/page/excerpt exists among retrieved evidence and supports the claim.
- Keep processing and review states explicit. A successful API response is not automatically a successful document workflow.
- Keep expensive/hosted model calls behind a small configured client; keep deterministic parsing, validation, and formatting local and testable.
- Use existing modules as boundaries: `ingestion` reads PDFs, `ai` extracts/generates, `validation` checks, `rag` retrieves/answers, `review` records human decisions, `database` persists, `export` serializes, `api` coordinates, `ui` presents.

## What this project is not

- Not a universal PDF parser or guaranteed OCR system.
- Not an autonomous agent deciding which conflicting source is correct.
- Not a replacement for human verification of consequential extracted data.
- Not a claim that Groq, hosted quotas, or any model identifier will remain free or unchanged.

## Fast orientation for a coding model

Read `decisions.md` for constraints, `flow.md` for intended behavior, and `report_audit.md` for the difference between that behavior and current code. Treat TODOs/placeholders as gaps; do not describe blueprint requirements as implemented. Preserve provenance and user review semantics before optimizing or adding features.

