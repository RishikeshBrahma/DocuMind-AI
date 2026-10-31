"""Authorized multi-document and document-version comparison workspace."""
import requests
import streamlit as st

from app.ui.auth import require_sign_in
from app.ui.api_requests import api_request
from app.ui.components.research_chat import render_source_evidence

API_BASE = "http://localhost:8000/api"

st.set_page_config(page_title="Compare documents | DocuMind-AI", page_icon="📊", layout="wide")
if not require_sign_in():
    st.stop()

st.title("Compare documents")
st.caption("Compare evidence across current documents, or inspect changes between two saved versions.")


def render_comparison(result: dict, filename_by_id: dict[str, str] | None = None) -> None:
    filename_by_id = filename_by_id or {}
    if result.get("comparison_type") == "versions" or "text_diff" in result:
        first = result.get("from", {})
        second = result.get("to", {})
        left, right = st.columns(2)
        left.subheader(f"Version {first.get('version_number', '?')}")
        left.caption(first.get("filename", "Source document"))
        right.subheader(f"Version {second.get('version_number', '?')}")
        right.caption(second.get("filename", "Source document"))
        st.subheader("Source text changes")
        st.caption("Unified diff from the extracted page text. Formatting and wording changes may appear alongside content changes.")
        if result.get("text_diff"):
            st.code(result["text_diff"], language=None)
        else:
            st.info("The extracted text is unchanged between these versions.")
        if result.get("truncated"):
            st.warning("The displayed text diff was capped at 20,000 characters.")
        semantic = result.get("semantic_comparison", {})
        changes = semantic.get("changes", [])
        st.subheader("Evidence-grounded value changes")
        st.caption(semantic.get("summary", "Only explicit values with aligned entity and field labels are classified."))
        if changes:
            st.dataframe([{
                "Classification": item.get("classification"),
                "Entity": item.get("entity"), "Field": item.get("field"),
                "Previous value": item.get("previous_value"),
                "New value": item.get("new_value"), "Difference": item.get("difference"),
                "Explanation": item.get("explanation"),
            } for item in changes], hide_index=True, width="stretch")
            for index, item in enumerate(changes, start=1):
                with st.expander(f"{item.get('classification')}: {item.get('entity')} · {item.get('field')}"):
                    st.write(item.get("explanation", ""))
                    old_source, new_source = st.columns(2)
                    for column, label, source, value_key in (
                        (old_source, "Previous evidence", item.get("previous_source"), "previous_value"),
                        (new_source, "New evidence", item.get("new_source"), "new_value"),
                    ):
                        with column:
                            st.markdown(f"**{label}:** {item.get(value_key) or 'Not established'}")
                            if source:
                                citation = {
                                    "document_id": source["document_id"],
                                    "document_name": source.get("document_name", "Document"),
                                    "page_number": source["page_number"],
                                    "source_id": source.get("passage_id") or source.get("table_id"),
                                    "source_type": "table" if source.get("table_id") else "text",
                                    "text_snippet": source.get("evidence", ""),
                                    "relevance_score": 0.0,
                                    "version_number": source.get("version_number"),
                                }
                                render_source_evidence([citation], [{
                                    "id": source["document_id"],
                                    "filename": source.get("document_name", "Document"),
                                }], title=f"{label} · page {source['page_number']}")
        else:
            st.info("The source text did not expose comparable structured values.")
        return

    if result.get("overall_summary"):
        st.subheader("Summary")
        st.write(result["overall_summary"])
    for aspect in result.get("aspects", []):
        aspect_name = aspect.get("aspect", "Comparison")
        with st.expander(aspect_name.replace("_", " ").capitalize(), expanded=True):
            summaries = aspect.get("summaries", {})
            citations = aspect.get("claim_citations", {})
            st.markdown("**Findings by document**")
            for document_id, claim in summaries.items():
                key = str(document_id)
                label = filename_by_id.get(key, f"Document {key}")
                st.write(f"**{label}:** {claim}")
                for citation in citations.get(key, []):
                    st.caption(
                        f"{citation.get('document_name', label)}, page {citation.get('page_number', '?')}"
                        f" · {citation.get('source_type') or 'source'} · {citation.get('text_snippet', '')}"
                    )
            for label, key in (("Similarities", "similarities"), ("Differences", "differences")):
                values = aspect.get(key, [])
                if values:
                    st.markdown(f"**{label}**")
                    for value in values:
                        st.write(f"- {value}")


try:
    documents_response = api_request("get", f"{API_BASE}/documents/", "list_documents")
    if documents_response.status_code != 200:
        st.error("Could not load your authorized document list.")
        st.stop()
    all_documents = documents_response.json().get("documents", [])
    ready_documents = [item for item in all_documents if item.get("status") == "completed"]
    current_documents = [item for item in ready_documents if item.get("is_current", True)]
    if not ready_documents:
        st.info("Upload and process documents before comparing them.")
        current_documents = []

    mode = st.segmented_control(
        "Comparison type",
        ["Compare documents", "Compare versions"],
        default="Compare documents",
        key="comparison_mode",
    )

    if mode == "Compare documents":
        if len(current_documents) < 2:
            st.info("At least two processed current documents are needed for a cross-document comparison.")
        else:
            document_by_id = {int(item["id"]): item for item in current_documents}

            def document_label(document_id: int) -> str:
                item = document_by_id[document_id]
                return f"{item['filename']} · v{item.get('version_number', 1)} · ID {document_id}"

            with st.form("compare_documents_form"):
                selected_ids = st.multiselect(
                    "Documents",
                    options=list(document_by_id),
                    format_func=document_label,
                    help="Only documents you can access are listed.",
                    key="comparison_document_ids",
                )
                aspects = st.multiselect(
                    "Aspects",
                    ["methods", "datasets", "reported_results", "limitations", "conclusions", "sample_size", "findings"],
                    default=["methods", "datasets", "reported_results", "limitations"],
                    key="comparison_aspects",
                )
                title = st.text_input("Save comparison as", max_chars=255, key="comparison_title")
                submitted = st.form_submit_button("Compare selected documents", type="primary")

            if submitted:
                if len(selected_ids) < 2:
                    st.warning("Select at least two documents.")
                else:
                    try:
                        response = api_request(
                            "post",
                            f"{API_BASE}/research/compare",
                            "research",
                            json={"document_ids": selected_ids, "aspects": aspects, "title": title or None},
                        )
                        if response.status_code == 200:
                            payload = response.json()
                            st.success(f"Comparison saved to history (#{payload.get('comparison_id', '—')}).")
                            render_comparison(payload, {str(key): document_by_id[key]["filename"] for key in document_by_id})
                        else:
                            st.error(f"Comparison failed ({response.status_code}).")
                    except requests.RequestException as exc:
                        st.error(f"Could not reach the comparison service: {type(exc).__name__}.")
    else:
        families = {}
        for item in ready_documents:
            if item.get("is_current", True):
                family_key = item.get("logical_document_id") or f"document:{item['id']}"
                families[family_key] = item
        family_options = list(families)
        if not family_options:
            st.info("No processed document versions are available.")
        else:
            selected_family = st.selectbox(
                "Document family", family_options,
                format_func=lambda key: f"{families[key]['filename']} · ID {families[key]['id']}",
            )
            parent_id = int(families[selected_family]["id"])
            versions_response = api_request(
                "get", f"{API_BASE}/documents/{parent_id}/versions", "list_documents"
            )
            if versions_response.status_code != 200:
                st.error("Could not load the authorized version history.")
            else:
                versions = [item for item in versions_response.json().get("versions", []) if item.get("status") == "completed"]
                version_by_id = {int(item["id"]): item for item in versions}
                if len(version_by_id) < 2:
                    st.info("This document has only one successfully processed version.")
                else:
                    columns = st.columns(2)

                    def version_label(version_id: int) -> str:
                        item = version_by_id[version_id]
                        current = " · current" if item.get("is_current") else " · history"
                        return f"v{item.get('version_number', '?')} · {item.get('created_at', '')}{current}"

                    first_id = columns[0].selectbox("Earlier/source version", list(version_by_id), format_func=version_label, key="compare_version_a")
                    second_id = columns[1].selectbox("Later/target version", list(version_by_id), index=len(version_by_id) - 1, format_func=version_label, key="compare_version_b")
                    if st.button("Compare versions", type="primary", disabled=first_id == second_id):
                        try:
                            response = api_request(
                                "post",
                                f"{API_BASE}/documents/{parent_id}/versions/{first_id}/compare/{second_id}",
                                "default",
                            )
                            if response.status_code == 200:
                                payload = {"comparison_type": "versions", **response.json()}
                                st.success(f"Version comparison saved to history (#{payload.get('comparison_id', '—')}).")
                                render_comparison(payload)
                            else:
                                st.error(f"Version comparison failed ({response.status_code}).")
                        except requests.RequestException as exc:
                            st.error(f"Could not reach the comparison service: {type(exc).__name__}.")

    st.divider()
    st.subheader("Saved comparison history")
    history_response = api_request("get", f"{API_BASE}/research/comparisons?limit=50", "list_documents")
    if history_response.status_code == 200:
        history = history_response.json().get("comparisons", [])
        if history:
            history_by_id = {int(item["id"]): item for item in history}

            def history_label(comparison_id: int) -> str:
                item = history_by_id[comparison_id]
                return f"{item['title']} · {item.get('created_at', '')[:19]} · #{comparison_id}"

            selected_comparison_id = st.selectbox(
                "Open a saved comparison", list(history_by_id), format_func=history_label,
                key="saved_comparison_id",
            )
            selected_history = api_request(
                "get", f"{API_BASE}/research/comparisons/{selected_comparison_id}", "default"
            )
            if selected_history.status_code == 200:
                entry = selected_history.json()
                st.caption("Source versions: " + "; ".join(
                    f"{item.get('filename', 'Document')} · v{item.get('version_number', '?')}"
                    for item in entry.get("source_versions", [])
                ))
                render_comparison(entry.get("result", {}), {
                    str(item.get("document_id")): item.get("filename", "Document")
                    for item in entry.get("source_versions", [])
                })
                if st.button("Delete saved comparison", key=f"delete_comparison_{selected_comparison_id}"):
                    deleted = api_request(
                        "delete", f"{API_BASE}/research/comparisons/{selected_comparison_id}", "default"
                    )
                    if deleted.status_code == 200:
                        st.rerun()
                    else:
                        st.error("Could not delete this comparison.")
            elif selected_history.status_code == 404:
                st.info("This comparison is hidden because a source document is no longer available to you.")
        else:
            st.info("Saved comparisons will appear here.")
    else:
        st.warning("Could not load comparison history.")
except requests.RequestException as exc:
    st.error(f"Could not reach the DocuMind API: {type(exc).__name__}.")
