"""Compare research papers across specified aspects."""
from app.ai.groq_client import GroqClient
from app.ai.prompts import COMPARISON_SYSTEM_PROMPT, COMPARISON_PROMPT
from app.ai.response_parser import ResponseParser
from app.rag.vector_store import VectorStore
from app.dependencies import get_groq_client


DEFAULT_ASPECTS = ["methodology", "results", "conclusions", "limitations"]


class PaperComparison:
    """Compare multiple research papers."""

    def __init__(
        self,
        vector_store: VectorStore,
        groq_client: GroqClient | None = None,
    ):
        self.vector_store = vector_store
        self.groq_client = groq_client or get_groq_client()
        self.parser = ResponseParser()

    async def compare(
        self,
        document_ids: list[int],
        aspects: list[str] | None = None,
    ) -> dict:
        """Compare documents across specified aspects.

        Args:
            document_ids: IDs of documents to compare.
            aspects: Aspects to compare on.

        Returns:
            Comparison results dictionary.
        """
        aspects = aspects or DEFAULT_ASPECTS

        # Retrieve summaries for each document
        summaries = {}
        for doc_id in document_ids:
            results = self.vector_store.search(
                query="summary overview abstract methodology results conclusions",
                top_k=5,
            )
            doc_results = [r for r in results if r.get("document_id") == doc_id]
            summaries[doc_id] = "\n".join(r.get("text", "") for r in doc_results)

        doc_summaries = "\n\n".join(
            f"--- Document {doc_id} ---\n{text}"
            for doc_id, text in summaries.items()
        )

        prompt = COMPARISON_PROMPT.format(
            aspects=", ".join(aspects),
            document_summaries=doc_summaries,
        )

        response = await self.groq_client.complete_json(
            prompt=prompt,
            system_prompt=COMPARISON_SYSTEM_PROMPT,
        )

        parsed = self.parser.parse_json(response)

        return {
            "document_ids": document_ids,
            "aspects": parsed.get("aspects", []),
            "overall_summary": parsed.get("overall_summary", ""),
        }
