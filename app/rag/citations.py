"""Page-level citation extraction and formatting."""
import re
from loguru import logger


def canonical_document_id(value) -> str:
    """Normalize a document id for citation matching.

    Postgres primary keys are UUID strings, but int ids are still accepted so
    lexical/test fixtures keep working; both canonicalize to ``str``.
    """
    return str(value).strip().lower()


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

        # Match patterns like [Doc 1, Page 3] or [Document <uuid>, Page 3].
        # The id token is echoed verbatim from the evidence header, so it must
        # accommodate UUID strings as well as legacy integer ids.
        pattern = r"\[?\(?\s*Doc(?:ument)?\s*([0-9a-fA-F][0-9a-fA-F-]*)\s*,?\s*Page\s*(\d+)\s*\]?\)?"
        matches = re.finditer(pattern, answer, re.IGNORECASE)

        for match in matches:
            doc_id = canonical_document_id(match.group(1))
            page_num = int(match.group(2))
            key = (doc_id, page_num)

            if key not in seen and key in {
                (canonical_document_id(p.get("document_id")), p.get("page_number"))
                for p in passages
            }:
                seen.add(key)
                # Find matching passage
                snippet = self._find_passage_snippet(passages, doc_id, page_num)
                passage = self._find_passage(passages, doc_id, page_num)
                citation = {
                    "document_id": passage.get("document_id", doc_id),
                    "document_name": passage.get("filename") or f"Document {doc_id}",
                    "page_number": page_num,
                    "text_snippet": snippet,
                    "relevance_score": self._get_passage_score(
                        passages, doc_id, page_num
                    ),
                }
                if passage.get("chunk_id") is not None:
                    citation["source_id"] = passage["chunk_id"]
                if passage.get("source_type") is not None:
                    citation["source_type"] = passage["source_type"]
                if isinstance(passage.get("version_number"), int):
                    citation["version_number"] = passage["version_number"]
                citations.append(citation)

        logger.info(f"Extracted {len(citations)} citations")
        return citations

    @staticmethod
    def _find_passage(passages: list[dict], doc_id: str, page_num: int) -> dict:
        return next((p for p in passages
                     if canonical_document_id(p.get("document_id")) == doc_id
                     and p.get("page_number") == page_num), {})

    def remove_unretrieved_references(self, answer: str, passages: list[dict]) -> str:
        """Remove model citation markers that do not map to retrieved page evidence."""
        available = {(canonical_document_id(p.get("document_id")), p.get("page_number"))
                     for p in passages}
        pattern = r"[\[【]\s*Doc(?:ument)?\s*([0-9a-fA-F][0-9a-fA-F-]*)\s*,?\s*Page\s*(\d+)\s*[\]】]"

        def replace(match):
            key = (canonical_document_id(match.group(1)), int(match.group(2)))
            if key not in available:
                return ""
            source = self._find_passage(passages, *key)
            return f"[{source.get('filename') or 'Document ' + key[0]}, Page {key[1]}]"

        return re.sub(pattern, replace, answer, flags=re.IGNORECASE)

    def _find_passage_snippet(
        self, passages: list[dict], doc_id: str, page_num: int
    ) -> str:
        """Find a text snippet from matching passage."""
        for p in passages:
            if (canonical_document_id(p.get("document_id")) == doc_id
                    and p.get("page_number") == page_num):
                return p.get("text", "")[:200]
        return ""

    def _get_passage_score(
        self, passages: list[dict], doc_id: str, page_num: int
    ) -> float:
        """Get the relevance score for a passage."""
        for p in passages:
            if (canonical_document_id(p.get("document_id")) == doc_id
                    and p.get("page_number") == page_num):
                return p.get("score", 0.0)
        return 0.0
