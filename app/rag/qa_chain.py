"""Evidence-grounded question answering chain."""
from app.ai.groq_client import GroqClient
from app.ai.prompts import QA_SYSTEM_PROMPT, QA_PROMPT
from app.ai.response_parser import ResponseParser
from app.rag.retriever import Retriever
from app.rag.citations import CitationExtractor
from app.rag.answer_completeness import (
    check_multi_source_completeness,
    find_multi_source_comparison_targets,
)
from app.dependencies import get_groq_client
from app.config import settings


class MissingModelConfiguration(RuntimeError):
    """Raised when an answer needs generation but no provider key is configured."""


INCOMPLETE_COMPARISON_ANSWER = (
    "I could not verify a complete, source-cited comparison from the retrieved "
    "evidence. Please review the source passages."
)


class QAChain:
    """Answer questions using retrieved evidence."""

    def __init__(self, retriever: Retriever, groq_client: GroqClient | None = None):
        self.retriever = retriever
        self.groq_client = groq_client
        self.parser = ResponseParser()
        self.citation_extractor = CitationExtractor()

    async def answer(
        self,
        question: str,
        document_ids: list[int] | None = None,
        top_k: int = 5,
    ) -> dict:
        """Answer a question with evidence-grounded response.

        Args:
            question: The question to answer.
            document_ids: Optionally restrict to specific documents.
            top_k: Number of passages to retrieve.

        Returns:
            Dictionary with answer, citations, and confidence.
        """
        ranked_passages = self.retriever.retrieve(
            query=question, top_k=top_k, document_ids=document_ids
        )
        passages = self._expand_comparison_table_evidence(question, ranked_passages)

        if not passages:
            return {
                "question": question,
                "answer": "The available documents do not establish the answer.",
                "citations": [],
                "confidence": 0.0,
            }

        context = self.retriever.format_context(passages)

        prompt = QA_PROMPT.format(
            question=question,
            context=context,
        )

        if self.groq_client is None and not settings.GROQ_API_KEY:
            raise MissingModelConfiguration("Research answer generation is not configured.")
        client = self.groq_client or get_groq_client()
        response = await client.complete(
            prompt=prompt,
            system_prompt=QA_SYSTEM_PROMPT,
        )

        completeness = check_multi_source_completeness(question, response, passages)
        if completeness is not None and not completeness.complete:
            # Fail closed: do not silently append facts or return a partial
            # multi-source comparison as if it covered all retrieved claims.
            response = INCOMPLETE_COMPARISON_ANSWER
            citations = []
        else:
            citations = self.citation_extractor.extract_citations(
                answer=response, passages=passages
            )
            response = self.citation_extractor.remove_unretrieved_references(response, passages)

        avg_score = (
            sum(p.get("score", 0) for p in ranked_passages) / len(ranked_passages)
            if ranked_passages
            else 0.0
        )

        return {
            "question": question,
            "answer": response,
            "citations": citations,
            "confidence": round(avg_score, 3),
        }

    def _expand_comparison_table_evidence(
        self, question: str, passages: list[dict]
    ) -> list[dict]:
        """Add only labeled table rows for explicit entity/field comparisons."""
        find_tables = getattr(self.retriever, "retrieve_table_evidence", None)
        if not callable(find_tables) or not passages:
            return passages

        expanded = list(passages)
        for target in find_multi_source_comparison_targets(question, passages):
            table_chunks = find_tables(
                target.field,
                target.document_ids,
                source_pages=target.source_pages,
            )
            for chunk in table_chunks:
                if chunk.get("source_type") != "table":
                    continue
                # Replace any broadly retrieved table chunk on this page with
                # the row-filtered excerpt for the requested field.
                same_page_table_indices = [
                    index for index, existing in enumerate(expanded)
                    if existing.get("document_id") == chunk.get("document_id")
                    and existing.get("page_number") == chunk.get("page_number")
                    and existing.get("source_type") == "table"
                ]
                for index in reversed(same_page_table_indices):
                    expanded.pop(index)
                # Place the table next to text from the same source page so both
                # the prompt and citation snippet retain the row-level evidence.
                page_index = next((
                    index for index, existing in enumerate(expanded)
                    if existing.get("document_id") == chunk.get("document_id")
                    and existing.get("page_number") == chunk.get("page_number")
                ), len(expanded))
                expanded.insert(page_index, chunk)
        return expanded
