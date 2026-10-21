"""Extraction review page."""
import streamlit as st
import requests
from app.ui.components.conflict_table import render_conflict_table

API_BASE = "http://localhost:8000/api"

st.set_page_config(page_title="Extraction Review | DocuMind-AI", page_icon="🔍", layout="wide")
st.title("🔍 Extraction Review")

# Select document
doc_id = st.number_input("Document ID", min_value=1, step=1)

col1, col2 = st.columns(2)

with col1:
    if st.button("🔄 Extract Data"):
        with st.spinner("Extracting..."):
            try:
                response = requests.post(f"{API_BASE}/extraction/{doc_id}/extract")
                if response.status_code == 200:
                    st.success("Extraction complete!")
                    st.json(response.json())
                else:
                    st.error(f"Extraction failed: {response.text}")
            except requests.ConnectionError:
                st.error("Cannot connect to API.")

with col2:
    if st.button("📋 View Results"):
        try:
            response = requests.get(f"{API_BASE}/extraction/{doc_id}/results")
            if response.status_code == 200:
                results = response.json()
                if results:
                    for r in results:
                        st.json(r)
                else:
                    st.info("No extraction results found.")
            else:
                st.error(f"Error: {response.text}")
        except requests.ConnectionError:
            st.error("Cannot connect to API.")

st.markdown("---")
st.subheader("Review Actions")

action_col1, action_col2, action_col3 = st.columns(3)

with action_col1:
    if st.button("✅ Approve", type="primary"):
        try:
            response = requests.post(f"{API_BASE}/review/{doc_id}/approve")
            if response.status_code == 200:
                st.success("Approved!")
        except requests.ConnectionError:
            st.error("Cannot connect to API.")

with action_col2:
    reject_reason = st.text_input("Rejection reason")
    if st.button("❌ Reject"):
        try:
            response = requests.post(
                f"{API_BASE}/review/{doc_id}/reject",
                params={"reason": reject_reason},
            )
            if response.status_code == 200:
                st.warning("Rejected.")
        except requests.ConnectionError:
            st.error("Cannot connect to API.")

with action_col3:
    if st.button("📥 Export Excel"):
        try:
            response = requests.get(f"{API_BASE}/exports/{doc_id}/excel")
            if response.status_code == 200:
                st.download_button(
                    "Download Excel",
                    data=response.content,
                    file_name=f"document_{doc_id}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
        except requests.ConnectionError:
            st.error("Cannot connect to API.")

st.markdown("---")
st.subheader("Compare and resolve conflicts")
st.caption("Conflicts use explicit entity labels or shared stable identifiers; exact title matching is a fallback only when identity signals do not disagree.")
comparison_ids = st.text_input(
    "Document IDs to compare (comma-separated)", value=str(int(doc_id)), key="conflict_document_ids"
)
if st.button("Compare documents"):
    try:
        ids = [int(value.strip()) for value in comparison_ids.split(",") if value.strip()]
        response = requests.post(f"{API_BASE}/validation/conflicts", json=ids, timeout=30)
        if response.ok:
            st.session_state["conflict_results"] = response.json()
            st.session_state["conflict_ids"] = ids
        else:
            st.error(f"Conflict check failed: {response.text}")
    except ValueError:
        st.error("Enter comma-separated integer document IDs.")
    except requests.ConnectionError:
        st.error("Cannot connect to API.")


def resolve_conflict(conflict_id: str, decision: dict) -> tuple[bool, str]:
    try:
        response = requests.post(
            f"{API_BASE}/validation/conflicts/{conflict_id}/resolve",
            json=decision,
            timeout=30,
        )
        if not response.ok:
            return False, response.text
        refresh = requests.post(
            f"{API_BASE}/validation/conflicts",
            json=st.session_state.get("conflict_ids", []),
            timeout=30,
        )
        if refresh.ok:
            st.session_state["conflict_results"] = refresh.json()
        return True, "Decision recorded; source extraction claims remain unchanged."
    except requests.ConnectionError:
        return False, "Cannot connect to API."


if st.session_state.get("conflict_results"):
    results = st.session_state["conflict_results"]
    st.caption(
        f"{results.get('unresolved', 0)} unresolved · {results.get('resolved', 0)} resolved · "
        f"{results.get('ambiguous', 0)} identity ambiguities"
    )
    for ambiguity in results.get("identity_ambiguities", []):
        with st.expander(f"Identity needs review: {ambiguity.get('reason', 'conflicting identity signals')}"):
            st.json(ambiguity)
    render_conflict_table(results.get("conflicts", []), on_resolve=resolve_conflict)
