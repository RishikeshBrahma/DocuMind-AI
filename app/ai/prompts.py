"""Centralized LLM prompt templates."""

EXTRACTION_SYSTEM_PROMPT = """You are a precise document data extraction assistant.
Extract structured information from the provided document text.
Return ONLY valid JSON matching the requested schema.
If a field cannot be found, use null.
Include page numbers where each piece of information was found."""

EXTRACTION_PROMPT = """Extract the following information from this document text:

Schema type: {schema_type}

Fields to extract:
{fields}

Document text:
---
{document_text}
---

Respond with a JSON object containing the extracted fields."""

QA_SYSTEM_PROMPT = """You are a research assistant that answers questions based on provided evidence.
Only answer based on the given context passages.
Always cite the source document and page number for each claim.
If the answer cannot be determined from the context, say so clearly."""

QA_PROMPT = """Answer the following question based ONLY on the provided context:

Question: {question}

Context passages:
{context}

Provide a detailed answer with citations in the format [Doc X, Page Y]."""

COMPARISON_SYSTEM_PROMPT = """You are a research paper comparison assistant.
Compare the provided documents across the specified aspects.
Highlight similarities and differences clearly.
Be objective and evidence-based."""

COMPARISON_PROMPT = """Compare these documents across the following aspects: {aspects}

Document summaries:
{document_summaries}

For each aspect, provide:
1. Summary of each document's position
2. Key similarities
3. Key differences

Respond in JSON format."""

VALIDATION_PROMPT = """Review the following extracted data for quality issues:

{extracted_data}

Check for:
1. Missing required fields
2. Inconsistent formatting
3. Implausible values
4. Duplicate entries

List all issues found in JSON format."""
