"""Extraction chain: PDF data to structured JSON."""
import json
import re
from typing import Any

from loguru import logger

from app.ai.groq_client import GroqClient
from app.ai.prompts import EXTRACTION_SYSTEM_PROMPT, EXTRACTION_PROMPT
from app.ai.response_parser import ResponseParser
from app.ai.evidence import _matches_type, build_provenance, page_aware_content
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
        self, document, schema_type: str = "default",
        field_specs: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Extract structured data from a document.

        Args:
            document: Document model with processed text.
            schema_type: Type of extraction schema.

        Returns:
            Extracted data as a dictionary.
        """
        fields = [item["name"] for item in field_specs] if field_specs else SCHEMA_FIELDS.get(schema_type, DEFAULT_FIELDS)
        specs = {item["name"]: item for item in (field_specs or [])}
        fields_str = "\n".join(
            f"- {field}" + (f" (description: {specs[field].get('description') or 'not specified'}; "
                f"type: {specs[field]['data_type']}; unit: {specs[field].get('unit') or 'not specified'}; "
                f"required: {specs[field].get('required', False)}; aliases: {specs[field].get('aliases') or []}; "
                f"instructions: {specs[field].get('instructions') or 'none'}; "
                f"output format: {specs[field].get('output_format') or 'native'}; "
                f"validation rules: {specs[field].get('validation_rules') or {}})" if field in specs else "")
            for field in fields
        )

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
        validation = SchemaValidator().validate(data, schema_type=schema_type if not field_specs else "custom")
        if field_specs:
            for spec in field_specs:
                value = data.get(spec["name"])
                if spec.get("required") and value is None:
                    validation["valid"] = False
                    validation.setdefault("errors", []).append({"field": spec["name"], "message": "Required value was not found in the source document."})
                elif value is not None and not _matches_type(value, spec["data_type"]):
                    validation["valid"] = False
                    validation.setdefault("errors", []).append({"field": spec["name"], "message": f"Expected {spec['data_type']} value."})
                elif value is not None:
                    rule_error = self._rule_error(value, spec.get("validation_rules") or {})
                    if rule_error:
                        validation["valid"] = False
                        validation.setdefault("errors", []).append({"field": spec["name"], "message": rule_error})
        validation["quality_issues"] = DataQualityChecker().check(data)
        provenance = build_provenance(data, evidence, document, field_specs)
        for field, item in provenance.items():
            errors = [issue for issue in validation.get("errors", []) if issue.get("field") == field]
            item["validation_status"] = "invalid" if errors else ("missing" if data.get(field) is None else "valid")
            item["extraction_status"] = "missing" if data.get(field) is None else "extracted"
        logger.info(f"Extracted {len(data)} fields with schema '{schema_type}'")
        return {"data": data, "provenance": provenance,
                "validation": validation}

    @staticmethod
    def _rule_error(value: Any, rules: dict[str, Any]) -> str | None:
        """Apply a deliberately small, deterministic validation-rule vocabulary."""
        if not isinstance(rules, dict):
            return "Validation rules must be an object."
        if "allowed_values" in rules and value not in rules["allowed_values"]:
            return "Value is not in the allowed values list."
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if "minimum" in rules and value < rules["minimum"]:
                return f"Value is below the minimum ({rules['minimum']})."
            if "maximum" in rules and value > rules["maximum"]:
                return f"Value is above the maximum ({rules['maximum']})."
        if isinstance(value, (str, list)):
            if "min_length" in rules and len(value) < rules["min_length"]:
                return f"Value is shorter than the minimum length ({rules['min_length']})."
            if "max_length" in rules and len(value) > rules["max_length"]:
                return f"Value exceeds the maximum length ({rules['max_length']})."
        pattern = rules.get("pattern")
        if pattern is not None:
            if not isinstance(pattern, str) or len(pattern) > 128 or re.search(r"\([^)]*[+*][^)]*\)[+*{]", pattern):
                return "The configured validation pattern is unsupported."
            if not isinstance(value, str) or re.fullmatch(pattern, value) is None:
                return "Value does not match the required format."
        return None
