"""Parse and validate LLM output."""
import json
import re
from typing import Any

from loguru import logger


class ResponseParser:
    """Parse and validate responses from LLMs."""

    def parse_json(self, response: str) -> dict[str, Any]:
        """Parse a JSON response from an LLM.

        Handles common LLM output quirks like markdown code blocks.

        Args:
            response: Raw LLM response string.

        Returns:
            Parsed JSON as a dictionary.
        """
        cleaned = self._clean_response(response)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            logger.warning(f"JSON parse failed, attempting repair: {e}")
            return self._repair_json(cleaned)

    def _clean_response(self, response: str) -> str:
        """Remove markdown code blocks and extra whitespace."""
        # Remove ```json ... ``` blocks
        pattern = r"```(?:json)?\s*\n?(.*?)\n?```"
        match = re.search(pattern, response, re.DOTALL)
        if match:
            return match.group(1).strip()
        return response.strip()

    def _repair_json(self, text: str) -> dict[str, Any]:
        """Attempt to repair malformed JSON."""
        # Try to find JSON object boundaries
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end])
            except json.JSONDecodeError:
                pass

        # Try to find JSON array boundaries
        start = text.find("[")
        end = text.rfind("]") + 1
        if start >= 0 and end > start:
            try:
                return {"items": json.loads(text[start:end])}
            except json.JSONDecodeError:
                pass

        logger.error("Could not parse LLM response as JSON")
        return {"raw_response": text, "parse_error": True}

    def extract_list(self, response: str) -> list[str]:
        """Extract a list of items from an LLM response."""
        lines = response.strip().split("\n")
        items = []
        for line in lines:
            cleaned = re.sub(r"^[\d\-\*\.\)]+\s*", "", line).strip()
            if cleaned:
                items.append(cleaned)
        return items
