"""Presentation helpers for research chat answers, summaries, and citations."""
from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

import streamlit as st


_DOC_CITATION = re.compile(
    r"[\[【]\s*Doc(?:ument)?\s*(\d+)\s*,?\s*Page\s*(\d+)\s*[\]】]", re.IGNORECASE
)
_NAMED_CITATION = re.compile(
    r"[\[【]\s*([^,\[\]【】]+?)\s*,\s*Page\s*(\d+)\s*[\]】]", re.IGNORECASE
)


def _document_names(documents: list[dict[str, Any]] | None) -> dict[int, str]:
    names: dict[int, str] = {}
    for document in documents or []:
        if not isinstance(document, Mapping):
            continue
        try:
            document_id = int(document.get("id"))
        except (AttributeError, TypeError, ValueError):
            continue
        filename = document.get("filename")
        if isinstance(filename, str) and filename.strip():
            names[document_id] = filename.strip()
    return names


def _filename_for_id(document_id: Any, names: dict[int, str]) -> str | None:
    try:
        return names.get(int(document_id)) if document_id is not None else None
    except (TypeError, ValueError):
        return None


def normalize_citations(
    citations: Any,
    documents: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Keep renderable page references, resolve filenames, and remove duplicates.

    Returns the valid references and the number of malformed references omitted.
    Missing filenames can be resolved from the document list; otherwise the UI
    labels them as unavailable instead of inventing a filename.
    """
    if not isinstance(citations, list):
        return [], int(citations not in (None, []))

    filenames = _document_names(documents)
    normalized: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    omitted = 0

    for citation in citations:
        if not isinstance(citation, Mapping):
            omitted += 1
            continue
        page = citation.get("page_number")
        if isinstance(page, bool) or not isinstance(page, int) or page < 1:
            omitted += 1
            continue

        raw_id = citation.get("document_id")
        try:
            document_id = int(raw_id) if raw_id is not None else None
        except (TypeError, ValueError):
            document_id = None

        name = citation.get("document_name") or citation.get("filename")
        if isinstance(name, str):
            name = name.strip()
        else:
            name = ""
        if name.casefold().startswith("document ") and document_id is not None:
            name = ""
        name = name or (filenames.get(document_id) if document_id is not None else None)
        name = name or "Filename unavailable"

        key = (document_id, name.casefold(), page)
        if key in seen:
            continue
        seen.add(key)

        snippet = citation.get("text_snippet")
        snippet = snippet.strip() if isinstance(snippet, str) else ""
        try:
            score = float(citation.get("relevance_score", 0.0))
            if not math.isfinite(score):
                score = None
        except (TypeError, ValueError):
            score = None

        normalized.append({
            "document_id": document_id,
            "document_name": name,
            "page_number": page,
            "text_snippet": snippet,
            "relevance_score": score,
        })

    return normalized, omitted


def normalize_cited_text(
    text: Any,
    citations: Any,
    documents: list[dict[str, Any]] | None = None,
) -> tuple[str, int]:
    """Render only citation markers that map to returned source-page metadata."""
    if not isinstance(text, str) or not text:
        return "", 0
    sources, _ = normalize_citations(citations, documents)
    by_id_page = {
        (source["document_id"], source["page_number"]): source["document_name"]
        for source in sources if source["document_id"] is not None
    }
    by_name_page = {
        (source["document_name"].casefold(), source["page_number"]): source["document_name"]
        for source in sources
    }
    invalid = 0

    def replace_doc(match: re.Match[str]) -> str:
        nonlocal invalid
        key = (int(match.group(1)), int(match.group(2)))
        source_name = by_id_page.get(key)
        if source_name is None:
            invalid += 1
            return "[citation metadata unavailable]"
        return f"[{source_name}, Page {key[1]}]"

    text = _DOC_CITATION.sub(replace_doc, text)

    def replace_named(match: re.Match[str]) -> str:
        nonlocal invalid
        key = (match.group(1).strip().casefold(), int(match.group(2)))
        source_name = by_name_page.get(key)
        if source_name is None:
            invalid += 1
            return "[citation metadata unavailable]"
        return f"[{source_name}, Page {key[1]}]"

    return _NAMED_CITATION.sub(replace_named, text), invalid


def render_source_evidence(
    citations: Any,
    documents: list[dict[str, Any]] | None = None,
    *,
    title: str = "Sources & evidence",
) -> tuple[list[dict[str, Any]], int]:
    """Render a deduplicated, validated source list with an exact count."""
    sources, omitted = normalize_citations(citations, documents)
    if sources:
        noun = "citation" if len(sources) == 1 else "citations"
        with st.expander(f"📚 {title} ({len(sources)} {noun})"):
            for index, source in enumerate(sources):
                st.markdown(f"**{source['document_name']} · Page {source['page_number']}**")
                if source["text_snippet"]:
                    st.caption(f'> "{source["text_snippet"]}"')
                else:
                    st.caption("Evidence snippet unavailable.")
                score = source["relevance_score"]
                if score is not None:
                    st.caption(f"Relevance score: `{score:.2f}`")
                if index < len(sources) - 1:
                    st.divider()
    else:
        st.caption("No validated source references were returned.")

    if omitted:
        st.caption(
            f"{omitted} citation entr{'y was' if omitted == 1 else 'ies were'} omitted "
            "because its source or page metadata was invalid."
        )
    return sources, omitted


def _summary_text(text: Any, citations: list[dict[str, Any]], documents: list[dict[str, Any]]) -> tuple[str, int]:
    return normalize_cited_text(text, citations, documents)


def render_document_summary(
    report: dict[str, Any], documents: list[dict[str, Any]] | None = None
) -> None:
    """Render a dedicated summary action separately from the chat transcript."""
    documents = documents or []
    if "legacy_content" in report:
        normalized, invalid = normalize_cited_text(
            report["legacy_content"], report.get("citations", []), documents
        )
        st.markdown(normalized)
        render_source_evidence(report.get("citations", []), documents)
        if invalid:
            st.caption(f"{invalid} summary citation marker(s) could not be matched to source metadata.")
        return

    summary_data = report.get("data", {})
    summary_map = summary_data.get("summaries", {})
    if not isinstance(summary_map, Mapping):
        summary_map = {}
    doc_ids = report.get("document_ids") or summary_data.get("document_ids") or []
    selected_summaries = []
    for document_id in doc_ids:
        item = summary_map.get(str(document_id), summary_map.get(document_id))
        if isinstance(item, Mapping):
            selected_summaries.append((document_id, item))
    if not selected_summaries:
        selected_summaries = [
            (item.get("document_id", key), item)
            for key, item in summary_map.items() if isinstance(item, Mapping)
        ]

    citations: list[Any] = []
    for _, item in selected_summaries:
        item_citations = item.get("citations", [])
        if isinstance(item_citations, list):
            citations.extend(item_citations)
    sources, _ = normalize_citations(citations, documents)
    invalid_markers = 0

    if len(selected_summaries) <= 1:
        document_id, summary = selected_summaries[0] if selected_summaries else (None, {})
        filename = summary.get("filename")
        if not filename:
            names = _document_names(documents)
            filename = _filename_for_id(document_id, names)
        st.markdown(f"#### {filename or 'Document summary'}")
        st.markdown("**Overview**")
        overview, missed = _summary_text(summary.get("overview", "Not reported."), sources, documents)
        invalid_markers += missed
        st.write(overview or "Not reported.")
        st.markdown("**Key findings**")
        findings = summary.get("key_findings") or ["None reported."]
        for finding in findings:
            rendered_finding, missed = _summary_text(finding, sources, documents)
            invalid_markers += missed
            st.markdown(f"- {rendered_finding}")
        st.markdown("**Reported limitations**")
        limitations, missed = _summary_text(summary.get("limitations") or "Not reported.", sources, documents)
        invalid_markers += missed
        st.write(limitations)
    else:
        synthesis, missed = _summary_text(
            summary_data.get("cross_document_synthesis") or "No cross-document synthesis was returned.",
            sources,
            documents,
        )
        invalid_markers += missed
        st.markdown("#### Cross-document synthesis")
        st.write(synthesis)
        for heading, key in (("Points of agreement", "agreements"), ("Differences", "disagreements")):
            values = summary_data.get(key) or []
            if values:
                st.markdown(f"**{heading}**")
                for value in values:
                    rendered_value, missed = _summary_text(value, sources, documents)
                    invalid_markers += missed
                    st.markdown(f"- {rendered_value}")

        st.markdown("#### Individual document summaries")
        for document_id, summary in selected_summaries:
            filename = summary.get("filename")
            if not filename:
                names = _document_names(documents)
                filename = _filename_for_id(document_id, names)
            st.markdown(f"**{filename or 'Filename unavailable'}**")
            overview, missed = _summary_text(summary.get("overview", "Not reported."), sources, documents)
            invalid_markers += missed
            st.write(overview or "Not reported.")
            for finding in summary.get("key_findings") or []:
                rendered_finding, missed = _summary_text(finding, sources, documents)
                invalid_markers += missed
                st.markdown(f"- {rendered_finding}")
            limitations, missed = _summary_text(summary.get("limitations") or "Not reported.", sources, documents)
            invalid_markers += missed
            st.caption(f"Reported limitations: {limitations}")

    render_source_evidence(citations, documents)
    if invalid_markers:
        st.caption(
            f"{invalid_markers} summary citation marker(s) could not be matched to the returned source pages."
        )


def render_chat_answer(message: dict[str, Any], documents: list[dict[str, Any]] | None = None) -> None:
    """Render one QA response and its own verified source references."""
    documents = documents or []
    answer, invalid = normalize_cited_text(message.get("content", ""), message.get("citations", []), documents)
    st.markdown(answer)
    concise_summary = message.get("summary")
    if isinstance(concise_summary, str) and concise_summary.strip():
        normalized_summary, missed = normalize_cited_text(concise_summary, message.get("citations", []), documents)
        invalid += missed
        if " ".join(normalized_summary.split()).casefold() != " ".join(answer.split()).casefold():
            st.info(normalized_summary, title="Answer summary")
    if message.get("trace_id"):
        st.caption(f"RAG trace: `{message['trace_id']}`")
    render_source_evidence(message.get("citations", []), documents)
    if invalid:
        st.caption(f"{invalid} citation marker(s) could not be matched to returned source pages.")
