"""Extraction chain: PDF data to structured JSON."""
import json
from typing import Any

from loguru import logger

from app.ai.groq_client import GroqClient
from app.ai.prompts import EXTRACTION_SYSTEM_PROMPT, EXTRACTION_PROMPT
from app.ai.response_parser import ResponseParser


DEFAULT_FIELDS = [
    "title", "authors", "abstract", "publication_date",
    "journal", "doi", "keywords", "methodology",
    "key_findings", "conclusions",
]

SCHEMA_FIELDS = {
    "default": DEFAULT_FIELDS,
    "research_paper": DEFAULT_FIELDS + ["funding", "conflicts_of_interest", "references_count"],
    "clinical_trial": [
        "title", "trial_id", "phase", "sponsor", "condition",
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
            document_text=document.processed_text[:8000],
        )

        response = await self.groq_client.complete_json(
            prompt=prompt,
            system_prompt=EXTRACTION_SYSTEM_PROMPT,
        )

        parsed = self.parser.parse_json(response)
        logger.info(f"Extracted {len(parsed)} fields with schema '{schema_type}'")
        return parsed
