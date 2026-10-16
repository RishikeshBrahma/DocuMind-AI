"""Page-level citation extraction and formatting."""
import re
from loguru import logger


class CitationExtractor:
    """Extract and format citations from LLM answers."""

    def extract_citations(
        self, answer: str, passages: list[dict]
    ) -> list[dict]:
        """Extract citations from an answer tied to source passages.

        Args:
            answer: The LLM-generated answer text.
            passages: The retrieved passages used as context.

        Returns:
            List of citation dictionaries.
        """
        citations = []
        seen = set()

        # Match patterns like [Doc 1, Page 3] or [Document 1, Page 3]
        pattern = r"\[Doc(?:ument)?\s*(\d+),\s*Page\s*(\d+)\]"
        matches = re.finditer(pattern, answer, re.IGNORECASE)

        for match in matches:
            doc_id = int(match.group(1))
            page_num = int(match.group(2))
            key = (doc_id, page_num)

            if key not in seen:
                seen.add(key)
                # Find matching passage
                snippet = self._find_passage_snippet(passages, doc_id, page_num)
                citations.append({
                    "document_id": doc_id,
                    "document_name": f"Document {doc_id}",
                    "page_number": page_num,
                    "text_snippet": snippet,
                    "relevance_score": self._get_passage_score(
                        passages, doc_id, page_num
                    ),
                })

        # Also add top passages that may not be explicitly cited
        for passage in passages[:3]:
            p_doc = passage.get("document_id")
            p_page = passage.get("page_number")
            if (p_doc, p_page) not in seen:
                seen.add((p_doc, p_page))
                citations.append({
                    "document_id": p_doc,
                    "document_name": f"Document {p_doc}",
                    "page_number": p_page,
                    "text_snippet": passage.get("text", "")[:200],
                    "relevance_score": passage.get("score", 0.0),
                })

        logger.info(f"Extracted {len(citations)} citations")
        return citations

    def _find_passage_snippet(
        self, passages: list[dict], doc_id: int, page_num: int
    ) -> str:
        """Find a text snippet from matching passage."""
        for p in passages:
            if p.get("document_id") == doc_id and p.get("page_number") == page_num:
                return p.get("text", "")[:200]
        return ""

    def _get_passage_score(
        self, passages: list[dict], doc_id: int, page_num: int
    ) -> float:
        """Get the relevance score for a passage."""
        for p in passages:
            if p.get("document_id") == doc_id and p.get("page_number") == page_num:
                return p.get("score", 0.0)
        return 0.0
