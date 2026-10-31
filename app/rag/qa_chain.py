"""Evidence-grounded question answering chain."""
import hashlib
import json
import re
import time
import uuid
import inspect

from loguru import logger

from app.ai.groq_client import GroqClient
from app.ai.prompts import QA_SYSTEM_PROMPT, QA_PROMPT
from app.ai.response_parser import ResponseParser
from app.rag.retriever import Retriever, expand_comparison_table_evidence
from app.rag.citations import CitationExtractor
from app.rag.answer_completeness import (
    check_multi_source_completeness,
)
from app.dependencies import get_groq_client
from app.config import settings
from app.observability import get_request_id


class MissingModelConfiguration(RuntimeError):
    """Raised when an answer needs generation but no provider key is configured."""


INCOMPLETE_COMPARISON_ANSWER = (
    "I could not verify a complete, source-cited comparison from the retrieved "
    "evidence. Please review the source passages."
)


def _log_trace(trace_id: str, event: str, **fields) -> None:
    """Emit machine-readable diagnostics without source or answer text."""
    logger.info(json.dumps(
        {"event": event, "trace_id": trace_id, **fields},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str,
    ))


def generate_answer_summary(answer: str) -> str:
    """Generate a concise 1-3 sentence summary grounded strictly in the verified answer."""
    if not answer or not answer.strip():
        return ""
    if answer == INCOMPLETE_COMPARISON_ANSWER:
        return INCOMPLETE_COMPARISON_ANSWER
    if "do not establish" in answer.casefold():
        return "The available documents do not establish the answer."

    # Clean citation markers for cleaner summary reading
    cleaned = re.sub(r"\[\s*[^\]]+,\s*Page\s*\d+\s*\]", "", answer)
    cleaned = " ".join(cleaned.split())

    # Split into sentences using punctuation
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    if not sentences:
        return cleaned[:200]
    if len(sentences) <= 3:
        return " ".join(sentences)
    return " ".join(sentences[:2])


def resolve_conversational_query(
    question: str, conversation_history: list[dict[str, str]] | None
) -> str:
    """Derive search query from question and prior conversation context without expanding document scope."""
    if not conversation_history:
        return question

    referential_terms = {
        "it", "this", "that", "these", "those", "they", "them", "their",
        "the other", "both", "second", "first", "higher", "lower", "compare",
        "comparison", "difference", "explain", "more", "which", "he", "she",
        "same", "previous", "earlier", "above",
    }
    question_words = set(re.findall(r"[a-z0-9]+", question.casefold()))
    if not question_words.intersection(referential_terms):
        return question

    last_user_query = ""
    for msg in reversed(conversation_history):
        if msg.get("role") == "user" and msg.get("content"):
            last_user_query = msg["content"].strip()
            break

    if not last_user_query:
        return question

    stopwords = {
        "what", "is", "the", "are", "for", "in", "of", "a", "an", "and",
        "to", "how", "do", "does", "did", "can", "could", "would", "should",
    }
    prior_terms = [
        w for w in re.findall(r"[a-z0-9]+", last_user_query.casefold())
        if w not in stopwords
    ]
    if prior_terms:
        return f"{question} {' '.join(prior_terms[:5])}"
    return question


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
        conversation_history: list[dict[str, str]] | None = None,
        on_stage=None,
        provider_stream: bool = False,
    ) -> dict:
        """Answer a question with evidence-grounded response.

        Args:
            question: The question to answer.
            document_ids: Optionally restrict to specific documents.
            top_k: Number of passages to retrieve.
            conversation_history: Optional prior messages for follow-up disambiguation.

        Returns:
            Dictionary with answer, summary, citations, and confidence.
        """
        trace_id = get_request_id() or uuid.uuid4().hex
        total_started = time.perf_counter()
        retrieval_query = resolve_conversational_query(question, conversation_history)
        query_digest = hashlib.sha256(retrieval_query.encode("utf-8")).hexdigest()[:16]
        scope = sorted(set(document_ids)) if document_ids is not None else None
        vector_store = getattr(self.retriever, "vector_store", None)
        index_version = getattr(vector_store, "catalog_hash", None)
        if on_stage is not None:
            stage_result = on_stage("retrieval_started")
            if inspect.isawaitable(stage_result):
                await stage_result
        retrieval_started = time.perf_counter()
        try:
            ranked_passages = self.retriever.retrieve(
                query=retrieval_query, top_k=top_k, document_ids=document_ids
            )
        except Exception as exc:
            _log_trace(trace_id, "rag_stage_failed", stage="retrieval", error_type=type(exc).__name__)
            raise
        retrieval_ms = round((time.perf_counter() - retrieval_started) * 1000, 2)
        _log_trace(
            trace_id, "rag_initial_retrieval",
            document_ids=scope,
            query_sha256=query_digest,
            query_chars=len(retrieval_query),
            index_version=index_version,
            result_count=len(ranked_passages),
            results=[{
                "document_id": item.get("document_id"),
                **({"filename": item.get("filename")} if settings.DEBUG else {}),
                "page_number": item.get("page_number"),
                "chunk_id": item.get("chunk_id"),
                "source_type": item.get("source_type"),
                "rank": rank,
                "score": item.get("score"),
            } for rank, item in enumerate(ranked_passages, start=1)],
            latency_ms=retrieval_ms,
        )
        expansion_started = time.perf_counter()
        qa_evidence_passages = expand_comparison_table_evidence(
            self.retriever, question, ranked_passages
        )
        if on_stage is not None:
            stage_result = on_stage("evidence_prepared")
            if inspect.isawaitable(stage_result):
                await stage_result
        expansion_ms = round((time.perf_counter() - expansion_started) * 1000, 2)
        _log_trace(
            trace_id, "rag_evidence_expansion",
            before_count=len(ranked_passages),
            after_count=len(qa_evidence_passages),
            table_count=sum(item.get("source_type") == "table" for item in qa_evidence_passages),
            added_count=max(0, len(qa_evidence_passages) - len(ranked_passages)),
            latency_ms=expansion_ms,
        )

        if not qa_evidence_passages:
            abstention = "The available documents do not establish the answer."
            _log_trace(
                trace_id, "rag_answer_completed",
                guard_outcome="not_applicable_no_evidence",
                citation_count=0,
                outcome="abstained_no_evidence",
                latency_ms=round((time.perf_counter() - total_started) * 1000, 2),
            )
            return {
                "question": question,
                "answer": abstention,
                "summary": abstention,
                "citations": [],
                "confidence": 0.0,
                "trace_id": trace_id,
            }

        context = self.retriever.format_context(qa_evidence_passages)

        conv_context = ""
        if conversation_history:
            recent_turns = [
                f"{m.get('role', 'user').capitalize()}: {m.get('content', '')}"
                for m in conversation_history[-4:]
                if m.get("content")
            ]
            if recent_turns:
                conv_context = (
                    "\n\nPrior Conversation Context (Conversational flow only — NOT source evidence):\n"
                    + "\n".join(recent_turns)
                    + "\n"
                )

        prompt = QA_PROMPT.format(
            question=question,
            context=context + conv_context,
        )

        if self.groq_client is None and not settings.GROQ_API_KEY:
            raise MissingModelConfiguration("Research answer generation is not configured.")
        client = self.groq_client or get_groq_client()
        generation_started = time.perf_counter()
        if on_stage is not None:
            stage_result = on_stage("generation_started")
            if inspect.isawaitable(stage_result):
                await stage_result
        try:
            if provider_stream and callable(getattr(client, "complete_stream", None)):
                response = await client.complete_stream(
                    prompt=prompt, system_prompt=QA_SYSTEM_PROMPT,
                )
            else:
                response = await client.complete(prompt=prompt, system_prompt=QA_SYSTEM_PROMPT)
        except Exception as exc:
            _log_trace(
                trace_id, "rag_stage_failed", stage="generation",
                error_type=type(exc).__name__,
                latency_ms=round((time.perf_counter() - generation_started) * 1000, 2),
            )
            raise
        generation_ms = round((time.perf_counter() - generation_started) * 1000, 2)
        raw_citation_refs = {
            (int(match.group(1)), int(match.group(2)))
            for match in re.finditer(
                r"\[?\(?\s*Doc(?:ument)?\s*(\d+)\s*,?\s*Page\s*(\d+)\s*\]?\)?",
                response, re.IGNORECASE,
            )
        }

        guard_started = time.perf_counter()
        completeness = check_multi_source_completeness(
            question, response, qa_evidence_passages
        )
        guard_ms = round((time.perf_counter() - guard_started) * 1000, 2)
        if completeness is not None and not completeness.complete:
            # Fail closed: do not silently append facts or return a partial
            # multi-source comparison as if it covered all retrieved claims.
            response = INCOMPLETE_COMPARISON_ANSWER
            citations = []
        else:
            citations = self.citation_extractor.extract_citations(
                answer=response, passages=qa_evidence_passages
            )
            response = self.citation_extractor.remove_unretrieved_references(
                response, qa_evidence_passages
            )

        if on_stage is not None:
            stage_result = on_stage("citation_validation")
            if inspect.isawaitable(stage_result):
                await stage_result

        _log_trace(
            trace_id, "rag_generation_validation",
            generation_latency_ms=generation_ms,
            guard_latency_ms=guard_ms,
            guard_outcome=(
                "not_applicable" if completeness is None
                else "passed" if completeness.complete else "failed_closed"
            ),
            citation_validation_status=(
                "blocked_by_completeness_guard"
                if completeness is not None and not completeness.complete
                else "no_citations_returned" if not raw_citation_refs
                else "all_references_mapped" if len(citations) == len(raw_citation_refs)
                else "some_references_unmapped"
            ),
            generated_citation_reference_count=len(raw_citation_refs),
            citations_returned=len(citations),
            evidence_count=len(qa_evidence_passages),
        )

        avg_score = (
            sum(p.get("score", 0) for p in ranked_passages) / len(ranked_passages)
            if ranked_passages
            else 0.0
        )

        summary = generate_answer_summary(response)

        _log_trace(
            trace_id, "rag_answer_completed",
            outcome="answered" if citations else "answer_without_valid_citations",
            citation_count=len(citations),
            latency_ms=round((time.perf_counter() - total_started) * 1000, 2),
        )
        return {
            "question": question,
            "answer": response,
            "summary": summary,
            "citations": citations,
            "confidence": round(avg_score, 3),
            "trace_id": trace_id,
        }
