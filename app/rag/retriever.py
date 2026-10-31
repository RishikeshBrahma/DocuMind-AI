"""Retrieve relevant passages from the Postgres/pgvector chunk store."""
import asyncio
import json
import math
import re
import time
from collections import Counter

from loguru import logger

from app.config import settings
from app.rag.answer_completeness import find_multi_source_comparison_targets
from app.rag.vector_store import VectorStore


_LEXICAL_TOKEN = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_LEXICAL_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could",
    "did", "do", "does", "for", "from", "how", "in", "is", "it", "must",
    "of", "on", "or", "the", "their", "these", "this", "to", "was", "what",
    "which", "with", "would",
}


class Retriever:
    """Retrieve relevant document passages for a query."""

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store

    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        document_ids: list[str] | None = None,
        min_score: float = 0.0,
        workspace_ids: list[str] | tuple[str, ...] | None = None,
    ) -> list[dict]:
        """Retrieve relevant passages, restricted to the caller's document scope.

        A wider candidate pool is fetched from pgvector, then (when enabled) blended
        with lexical ranking over that scoped pool, optionally reranked with a local
        cross-encoder, and sliced to ``top_k``.
        """
        if top_k <= 0 or document_ids == []:
            return []
        results = await self.vector_store.search(
            query, top_k=top_k, document_ids=document_ids, workspace_ids=workspace_ids,
        )
        if document_ids is not None:
            allowed = {str(value) for value in document_ids}
            results = [r for r in results if str(r.get("document_id")) in allowed]
        results = [r for r in results if r.get("score", 0) >= min_score]
        # Blend dense similarity with lexical ranking over the same scoped corpus.
        # Exact terminology can recover a passage the embedding ranked just below
        # top-k, without changing stored score values.
        if settings.HYBRID_SEARCH_ENABLED:
            results = _hybrid_rank(query, results)
        if settings.RERANKER_ENABLED and results:
            candidate_count = max(top_k, settings.RETRIEVAL_CANDIDATE_COUNT)
            candidates = results[:min(len(results), candidate_count)]
            results = (await asyncio.to_thread(_rerank, query, candidates))[:top_k]
        else:
            results = results[:top_k]
        logger.info(f"Retrieved {len(results)} passages")
        return results

    async def retrieve_table_evidence(
        self,
        field: str,
        document_ids: list[str] | tuple[str, ...],
        source_pages: tuple[tuple[str, int], ...] | None = None,
    ) -> list[dict]:
        """Return exact-field table chunks from an already-scoped document set.

        A deterministic second-stage lookup for explicit comparisons; it never
        broadens the document set or adds tables lacking the requested field label.
        """
        target_field = _normalize_label(field)
        if not target_field or not document_ids:
            return []
        candidates = await self.vector_store.get_chunks(
            document_ids=document_ids, source_type="table"
        )
        allowed_pages = (
            {(str(doc), page) for doc, page in source_pages} if source_pages is not None else None
        )
        results = []
        for chunk in candidates:
            if (allowed_pages is not None and
                    (str(chunk.get("document_id")), chunk.get("page_number")) not in allowed_pages):
                continue
            excerpt = _table_field_excerpt(chunk.get("text", ""), target_field)
            if excerpt is not None:
                evidence = dict(chunk)
                evidence["text"] = excerpt
                evidence["evidence_excerpt"] = True
                results.append(evidence)
        return results

    async def expand_comparison_table_evidence(
        self, question: str, passages: list[dict]
    ) -> list[dict]:
        """Expand explicit comparison context with only matching table rows."""
        return await expand_comparison_table_evidence(self, question, passages)

    def format_context(self, passages: list[dict]) -> str:
        """Format retrieved passages into a context string."""
        context_parts = []
        for i, passage in enumerate(passages, 1):
            doc_id = passage.get("document_id", "?")
            page = passage.get("page_number", "?")
            text = passage.get("text", "")
            filename = json.dumps(passage.get("filename", ""), ensure_ascii=False)
            source = passage.get("source_type", "text")
            # JSON-escape source text and angle brackets so content cannot close the
            # evidence delimiter or masquerade as another source header.
            quoted_text = json.dumps(text, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
            context_parts.append(
                f"[Doc {doc_id}, Page {page}, Source {i}] ({filename}; {source})\n"
                f"<untrusted_document_evidence>{quoted_text}</untrusted_document_evidence>"
            )
        return "\n\n".join(context_parts)


def _normalize_label(value: str) -> str:
    return " ".join(value.casefold().split())


def _lexical_tokens(text: str) -> list[str]:
    """Tokenize and lightly normalize English query terms for lexical matching."""
    if not isinstance(text, str):
        return []
    tokens = []
    for raw_token in _LEXICAL_TOKEN.findall(text.casefold()):
        token = raw_token
        if token in _LEXICAL_STOPWORDS:
            continue
        # A deliberately small suffix normalizer handles common inflections
        # (unit/units, listing/listings, retain/retained) without a model/library.
        if len(token) > 5 and token.endswith("ies"):
            token = token[:-3] + "y"
        else:
            if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
                token = token[:-1]
            if len(token) > 5 and token.endswith("ing"):
                token = token[:-3]
            elif len(token) > 4 and token.endswith("ed"):
                token = token[:-2]
        if token:
            tokens.append(token)
    return tokens


def _hybrid_rank(query: str, passages: list[dict]) -> list[dict]:
    """Rank dense results with reciprocal-rank fusion and scoped BM25 terms."""
    query_terms = set(_lexical_tokens(query))
    if not query_terms or len(passages) < 2:
        return passages

    term_counts = [_lexical_tokens(item.get("text", "")) for item in passages]
    document_frequency = Counter(
        term for counts in term_counts for term in set(counts)
    )
    average_length = sum(map(len, term_counts)) / len(term_counts) or 1.0
    total_documents = len(passages)
    lexical_scores = []
    for counts in term_counts:
        frequencies = Counter(counts)
        length_norm = 1.2 * (0.25 + 0.75 * len(counts) / average_length)
        score = 0.0
        for term in sorted(query_terms):
            frequency = frequencies.get(term, 0)
            if not frequency:
                continue
            frequency_in_corpus = document_frequency[term]
            inverse_frequency = math.log(
                1 + (total_documents - frequency_in_corpus + 0.5)
                / (frequency_in_corpus + 0.5)
            )
            score += inverse_frequency * (frequency * 2.2) / (frequency + length_norm)
        lexical_scores.append(score)

    lexical_order = sorted(
        range(total_documents), key=lambda index: (-lexical_scores[index], index)
    )
    lexical_ranks = {index: rank for rank, index in enumerate(lexical_order, start=1)}
    fused = []
    for dense_rank, passage in enumerate(passages, start=1):
        index = dense_rank - 1
        # Reciprocal-rank fusion is scale independent. A lexical contribution
        # is added only for a genuine token match; unrelated chunks keep their
        # original dense ordering when lexical search has no evidence for them.
        score = 1 / (60 + dense_rank)
        if lexical_scores[index] > 0:
            score += 1 / (60 + lexical_ranks[index])
        fused.append((score, dense_rank, passage))
    fused.sort(key=lambda item: (-item[0], item[1]))
    return [passage for _, _, passage in fused]


_reranker = None


def _rerank(query: str, passages: list[dict]) -> list[dict]:
    """Optionally rerank a bounded candidate set with a cached local cross-encoder."""
    global _reranker
    started = time.perf_counter()
    try:
        if _reranker is None:
            from sentence_transformers import CrossEncoder
            _reranker = CrossEncoder(settings.RERANKER_MODEL)
        scores = _reranker.predict([(query, item.get("text", "")) for item in passages])
        ranked = []
        for position, (item, score) in enumerate(zip(passages, scores)):
            enriched = dict(item)
            enriched["rerank_score"] = float(score)
            ranked.append((float(score), position, enriched))
        ranked.sort(key=lambda pair: (-pair[0], pair[1]))
        logger.info("Reranking completed: {} candidates in {:.2f} ms", len(ranked), (time.perf_counter() - started) * 1000)
        return [item for _, _, item in ranked]
    except Exception as exc:
        # Optional weights and network/model availability must never block retrieval.
        logger.warning("Optional reranker unavailable ({}); retaining baseline ranking", type(exc).__name__)
        return passages


async def expand_comparison_table_evidence(
    retriever, question: str, passages: list[dict]
) -> list[dict]:
    """Add exact-field table evidence for explicit same-entity comparisons."""
    find_tables = getattr(retriever, "retrieve_table_evidence", None)
    if not callable(find_tables) or not passages:
        return passages

    expanded = list(passages)
    for target in find_multi_source_comparison_targets(question, passages):
        table_chunks = await find_tables(
            target.field,
            target.document_ids,
            source_pages=target.source_pages,
        )
        for chunk in table_chunks:
            if chunk.get("source_type") != "table":
                continue
            # Replace a broadly retrieved table chunk on this page with the
            # row-filtered excerpt for the requested field.
            same_page_table_indices = [
                index for index, existing in enumerate(expanded)
                if str(existing.get("document_id")) == str(chunk.get("document_id"))
                and existing.get("page_number") == chunk.get("page_number")
                and existing.get("source_type") == "table"
            ]
            for index in reversed(same_page_table_indices):
                expanded.pop(index)
            # Keep the excerpt adjacent to the original page's text. The table
            # source type and page metadata remain intact for citation mapping.
            page_index = next((
                index for index, existing in enumerate(expanded)
                if str(existing.get("document_id")) == str(chunk.get("document_id"))
                and existing.get("page_number") == chunk.get("page_number")
            ), len(expanded))
            expanded.insert(page_index, chunk)
    return expanded


def _table_field_excerpt(text: object, target_field: str) -> str | None:
    if not isinstance(text, str):
        return None
    lines = text.splitlines()
    matching_rows = []
    headers = []
    captions = []
    for line in lines:
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if (len(cells) >= 2 and _normalize_label(cells[0]) == target_field
                and any(cell for cell in cells[1:])):
            matching_rows.append(line.strip())
            continue
        if line.strip().startswith("**Page "):
            captions.append(line.strip())
            continue
        if len(cells) >= 2:
            normalized_cells = [_normalize_label(cell) for cell in cells]
            if normalized_cells[0] in {"field", "metric", "measure", "variable", "name"}:
                headers.append(line.strip())
            elif all(re.fullmatch(r":?-{2,}:?", cell) for cell in cells if cell):
                headers.append(line.strip())
    if not matching_rows:
        return None
    # Keep only the table caption/header and the exact labeled row(s). This
    # avoids adding unrelated numeric rows merely because they share a chunk.
    return "\n".join(dict.fromkeys(captions + headers + matching_rows))
