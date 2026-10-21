"""Retrieve relevant passages from the vector store."""
import json
import re
from loguru import logger

from app.rag.answer_completeness import find_multi_source_comparison_targets
from app.rag.vector_store import VectorStore


class Retriever:
    """Retrieve relevant document passages for a query."""

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        document_ids: list[int] | None = None,
        min_score: float = 0.0,
    ) -> list[dict]:
        """Retrieve relevant passages.

        Args:
            query: The search query.
            top_k: Number of passages to retrieve.
            document_ids: Optionally filter by document IDs.
            min_score: Minimum relevance score threshold.

        Returns:
            List of relevant passage dictionaries.
        """
        if top_k <= 0 or document_ids == []:
            return []
        # Filter against the entire ranked corpus so a selected document is not
        # starved by unrelated high-ranking chunks.
        if not self.vector_store.loaded:
            self.vector_store.load()
        corpus_size = len(self.vector_store.metadata)
        if corpus_size == 0:
            return []
        results = self.vector_store.search(query, top_k=max(top_k, corpus_size))

        # Filter by document IDs if specified
        if document_ids is not None:
            results = [
                r for r in results if r.get("document_id") in document_ids
            ]

        # Filter by minimum score
        results = [r for r in results if r.get("score", 0) >= min_score]

        # Limit to top_k
        results = results[:top_k]

        logger.info(f"Retrieved {len(results)} passages")
        return results

    def retrieve_table_evidence(
        self,
        field: str,
        document_ids: list[int] | tuple[int, ...],
        source_pages: tuple[tuple[int, int], ...] | None = None,
    ) -> list[dict]:
        """Return exact-field table chunks from an already-scoped document set.

        This is a deterministic second-stage lookup for explicit comparisons. It
        does not broaden the document set or add tables that lack the requested
        field label and a populated value cell.
        """
        target_field = _normalize_label(field)
        if not target_field or not document_ids:
            return []
        candidates = self.vector_store.get_chunks(
            document_ids=document_ids, source_type="table"
        )
        allowed_pages = set(source_pages) if source_pages is not None else None
        results = []
        for chunk in candidates:
            if (allowed_pages is not None and
                    (chunk.get("document_id"), chunk.get("page_number")) not in allowed_pages):
                continue
            excerpt = _table_field_excerpt(chunk.get("text", ""), target_field)
            if excerpt is not None:
                evidence = dict(chunk)
                evidence["text"] = excerpt
                evidence["evidence_excerpt"] = True
                results.append(evidence)
        return results

    def expand_comparison_table_evidence(
        self, question: str, passages: list[dict]
    ) -> list[dict]:
        """Expand explicit comparison context with only matching table rows."""
        return expand_comparison_table_evidence(self, question, passages)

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


def expand_comparison_table_evidence(
    retriever, question: str, passages: list[dict]
) -> list[dict]:
    """Add exact-field table evidence for explicit same-entity comparisons."""
    find_tables = getattr(retriever, "retrieve_table_evidence", None)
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
            # Replace a broadly retrieved table chunk on this page with the
            # row-filtered excerpt for the requested field.
            same_page_table_indices = [
                index for index, existing in enumerate(expanded)
                if existing.get("document_id") == chunk.get("document_id")
                and existing.get("page_number") == chunk.get("page_number")
                and existing.get("source_type") == "table"
            ]
            for index in reversed(same_page_table_indices):
                expanded.pop(index)
            # Keep the excerpt adjacent to the original page's text. The table
            # source type and page metadata remain intact for citation mapping.
            page_index = next((
                index for index, existing in enumerate(expanded)
                if existing.get("document_id") == chunk.get("document_id")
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
