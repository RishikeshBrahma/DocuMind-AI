"""Extraction chain: PDF data to structured JSON."""
import json
from typing import Any

from loguru import logger

from app.ai.groq_client import GroqClient
from app.ai.prompts import EXTRACTION_SYSTEM_PROMPT, EXTRACTION_PROMPT
from app.ai.response_parser import ResponseParser
from app.ai.evidence import build_provenance, page_aware_content
from app.validation.schema_validator import SchemaValidator
from app.validation.data_quality import DataQualityChecker


DEFAULT_FIELDS = [
    "title", "authors", "abstract", "publication_date",
    "journal", "doi", "keywords", "methodology",
    "key_findings", "conclusions",
]

SCHEMA_FIELDS = {
    "default": DEFAULT_FIELDS,
    "research_paper": DEFAULT_FIELDS + ["funding", "conflicts_of_interest", "references_count"],
    "clinical_trial": [
        "title", "entity", "trial_id", "phase", "sponsor", "condition",
        "intervention", "primary_outcome", "secondary_outcomes",
        "enrollment", "start_date", "completion_date", "results_summary",
    ],
    "patent": [
        "title", "patent_number", "inventors", "assignee",
        "filing_date", "grant_date", "abstract", "claims",
    ],
}


class ExtractionChain:
    """Chain for extracting structured data from documents."""

    def __init__(self, groq_client: GroqClient):
        self.groq_client = groq_client
        self.parser = ResponseParser()

    async def extract(
        self, document, schema_type: str = "default"
    ) -> dict[str, Any]:
        """Extract structured data from a document.

        Args:
            document: Document model with processed text.
            schema_type: Type of extraction schema.

        Returns:
            Extracted data as a dictionary.
        """
        fields = SCHEMA_FIELDS.get(schema_type, DEFAULT_FIELDS)
        fields_str = "\n".join(f"- {field}" for field in fields)

        prompt = EXTRACTION_PROMPT.format(
            schema_type=schema_type,
            fields=fields_str,
            document_text=page_aware_content(document),
        )

        response = await self.groq_client.complete_json(
            prompt=prompt,
            system_prompt=EXTRACTION_SYSTEM_PROMPT,
        )

        parsed = self.parser.parse_json(response)
        if not isinstance(parsed, dict) or parsed.get("parse_error") or "raw_response" in parsed:
            raise ValueError("The model returned malformed JSON for structured extraction.")
        if not any(field in parsed for field in fields):
            raise ValueError("The model response does not contain any expected extraction fields.")
        evidence = parsed.pop("_evidence", {})
        # Materialize omitted requested fields as null so missing values and their
        # not-found provenance remain visible to reviewers and downstream checks.
        data = {field: parsed.get(field) for field in fields}
        data.update({field: value for field, value in parsed.items() if field not in fields})
        validation = SchemaValidator().validate(data, schema_type=schema_type)
        validation["quality_issues"] = DataQualityChecker().check(data)
        logger.info(f"Extracted {len(data)} fields with schema '{schema_type}'")
        return {"data": data, "provenance": build_provenance(data, evidence, document),
                "validation": validation}
