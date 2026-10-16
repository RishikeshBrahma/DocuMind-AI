"""Evidence-grounded question answering chain."""
from app.ai.groq_client import GroqClient
from app.ai.prompts import QA_SYSTEM_PROMPT, QA_PROMPT
from app.ai.response_parser import ResponseParser
from app.rag.retriever import Retriever
from app.rag.citations import CitationExtractor
from app.dependencies import get_groq_client


class QAChain:
    """Answer questions using retrieved evidence."""

    def __init__(self, retriever: Retriever, groq_client: GroqClient | None = None):
        self.retriever = retriever
        self.groq_client = groq_client or get_groq_client()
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
        passages = self.retriever.retrieve(
            query=question, top_k=top_k, document_ids=document_ids
        )

        context = self.retriever.format_context(passages)

        prompt = QA_PROMPT.format(
            question=question,
            context=context,
        )

        response = await self.groq_client.complete(
            prompt=prompt,
            system_prompt=QA_SYSTEM_PROMPT,
        )

        citations = self.citation_extractor.extract_citations(
            answer=response, passages=passages
        )

        avg_score = (
            sum(p.get("score", 0) for p in passages) / len(passages)
            if passages
            else 0.0
        )

        return {
            "question": question,
            "answer": response,
            "citations": citations,
            "confidence": round(avg_score, 3),
        }
