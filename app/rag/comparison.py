"""Evidence-linked comparison of research papers."""
import json

from app.ai.groq_client import GroqClient
from app.ai.prompts import COMPARISON_SYSTEM_PROMPT, COMPARISON_PROMPT
from app.ai.response_parser import ResponseParser
from app.config import settings
from app.dependencies import get_groq_client
from app.rag.retriever import Retriever
from app.rag.vector_store import VectorStore
from app.rag.qa_chain import MissingModelConfiguration


DEFAULT_ASPECTS = ["methods", "datasets", "reported_results", "limitations"]


class PaperComparison:
    """Compare supported claims while preserving citations to retrieved chunks."""

    def __init__(self, vector_store: VectorStore, groq_client: GroqClient | None = None):
        self.vector_store = vector_store
        self.groq_client = groq_client
        self.retriever = Retriever(vector_store)
        self.parser = ResponseParser()

    async def compare(self, document_ids: list[int], aspects: list[str] | None = None) -> dict:
        aspects = aspects or DEFAULT_ASPECTS
        sources: dict[str, dict] = {}
        per_doc_aspects: dict[str, dict[str, list[str]]] = {}
        for doc_id in document_ids:
            per_doc_aspects[str(doc_id)] = {}
            for aspect in aspects:
                passages = self.retriever.retrieve(
                    query=f"{aspect.replace('_', ' ')} reported by the research paper",
                    top_k=3, document_ids=[doc_id],
                )
                refs = []
                for passage in passages:
                    source_id = f"S{len(sources) + 1}"
                    sources[source_id] = passage
                    refs.append(source_id)
                per_doc_aspects[str(doc_id)][aspect] = refs

        raw_by_doc = {doc_id: {aspect: "Not reported" for aspect in aspects}
                      for doc_id in map(str, document_ids)}
        result_aspects = []
        if any(sources.values()):
            if self.groq_client is None and not settings.GROQ_API_KEY:
                raise MissingModelConfiguration("Paper comparison is not configured.")
            evidence_json = json.dumps({
                    "claims_to_assess": per_doc_aspects,
                    "retrieved_evidence": {
                        ref: {"document_id": value.get("document_id"),
                              "filename": value.get("filename"),
                              "page_number": value.get("page_number"),
                              "source_type": value.get("source_type"),
                              "text": value.get("text", "")}
                        for ref, value in sources.items()
                    },
                }, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
            prompt = COMPARISON_PROMPT.format(
                aspects=json.dumps(aspects), document_summaries=evidence_json,
            )
            client = self.groq_client or get_groq_client()
            response = await client.complete_json(prompt=prompt,
                                                  system_prompt=COMPARISON_SYSTEM_PROMPT)
            parsed = self.parser.parse_json(response)
            if parsed.get("parse_error") or not isinstance(parsed.get("aspects"), list):
                raise ValueError("Comparison model returned malformed structured output.")
            generated = {item.get("aspect"): item for item in parsed["aspects"]
                         if isinstance(item, dict)}
            for aspect in aspects:
                item = generated.get(aspect, {})
                summaries, claim_citations = {}, {}
                for doc_id in map(str, document_ids):
                    claim = (item.get("summaries") or {}).get(doc_id)
                    if not isinstance(claim, dict):
                        claim = {"claim": "", "source_ids": []}
                    valid_refs = [ref for ref in claim.get("source_ids", [])
                                  if ref in sources and ref in per_doc_aspects[doc_id][aspect]]
                    text = claim.get("claim") if valid_refs else None
                    summaries[int(doc_id)] = text or "Not reported"
                    claim_citations[doc_id] = [self._citation(ref, sources[ref]) for ref in valid_refs]
                    raw_by_doc[doc_id][aspect] = summaries[int(doc_id)]

                similarities = self._supported_claims(item.get("similarities", []), sources)
                differences = self._supported_claims(item.get("differences", []), sources)
                result_aspects.append({
                    "aspect": aspect, "summaries": summaries,
                    "similarities": [self._with_citation(text, refs) for text, refs in similarities],
                    "differences": [self._with_citation(text, refs) for text, refs in differences],
                    "claim_citations": claim_citations,
                })
        else:
            for aspect in aspects:
                result_aspects.append({
                    "aspect": aspect,
                    "summaries": {int(doc_id): "Not reported" for doc_id in map(str, document_ids)},
                    "similarities": [], "differences": [],
                    "claim_citations": {doc_id: [] for doc_id in map(str, document_ids)},
                })
        return {
            "document_ids": document_ids,
            "aspects": result_aspects,
            "overall_summary": "Claims are listed with source citations by aspect; unsupported details are marked Not reported.",
        }

    @staticmethod
    def _citation(source_id: str, passage: dict) -> dict:
        return {"source_id": source_id, "document_id": passage["document_id"],
                "document_name": passage.get("filename") or f"Document {passage['document_id']}",
                "page_number": passage["page_number"], "text_snippet": passage.get("text", "")[:200],
                "relevance_score": float(passage.get("score", 0.0))}

    def _supported_claims(self, values, sources):
        claims = []
        if not isinstance(values, list):
            return claims
        for value in values:
            if not isinstance(value, dict) or not isinstance(value.get("claim"), str):
                continue
            refs = [ref for ref in value.get("source_ids", []) if ref in sources]
            if refs:
                claims.append((value["claim"], [self._citation(ref, sources[ref]) for ref in refs]))
        return claims

    @staticmethod
    def _with_citation(text: str, citations: list[dict]) -> str:
        refs = "; ".join(f"{c['document_name']}, Page {c['page_number']}" for c in citations)
        return f"{text} [{refs}]"
