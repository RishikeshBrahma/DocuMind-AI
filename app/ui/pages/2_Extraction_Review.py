"""Extraction review page."""
import streamlit as st
from app.ui.auth import require_sign_in
import requests
import pandas as pd
from app.ui.components.conflict_table import render_conflict_table
from app.ui.api_requests import api_request

API_BASE = "http://localhost:8000/api"

st.set_page_config(page_title="Extraction Review | DocuMind-AI", page_icon="🔍", layout="wide")
if not require_sign_in():
    st.stop()
st.title("🔍 Extraction Review")

try:
    docs_response = api_request("get", f"{API_BASE}/documents/", "list_documents")
    available_docs = docs_response.json().get("documents", []) if docs_response.ok else []
except requests.RequestException:
    available_docs = []
doc_choices = {f"{item['filename']} · ID {item['id']} · {item.get('status', 'unknown')}": item["id"]
               for item in available_docs}
if doc_choices:
    selected_label = st.selectbox("Document", list(doc_choices))
    doc_id = doc_choices[selected_label]
else:
    doc_id = st.number_input("Document ID", min_value=1, step=1)

try:
    template_response = api_request("get", f"{API_BASE}/extraction/templates", "default")
    available_templates = template_response.json().get("templates", []) if template_response.ok else []
except requests.RequestException:
    available_templates = []
template_map = {str(item["id"]): item for item in available_templates}
template_options = ["custom"] + list(template_map)
selected_template = st.selectbox(
    "Extraction template", template_options,
    format_func=lambda key: "Custom fields" if key == "custom" else
    f"{template_map[key]['name']} · v{template_map[key]['schema_version']}" +
    (" · system" if template_map[key].get("is_system") else ""),
)
template = template_map.get(selected_template)
if template:
    st.caption(template.get("description") or "Saved reusable extraction schema.")
    if not template.get("is_system"):
        duplicate_col, archive_col = st.columns(2)
        if duplicate_col.button("Duplicate template", key=f"duplicate-template-{selected_template}"):
            duplicated = api_request("post", f"{API_BASE}/extraction/templates/{selected_template}/duplicate", "default")
            st.success(f"Created {duplicated.json().get('name')}.") if duplicated.ok else st.error(duplicated.text)
        if archive_col.button("Archive template", key=f"archive-template-{selected_template}"):
            archived = api_request("post", f"{API_BASE}/extraction/templates/{selected_template}/archive", "default")
            st.success("Template archived. Historical extraction snapshots are retained.") if archived.ok else st.error(archived.text)
    elif st.button("Duplicate system template", key=f"duplicate-system-{selected_template}"):
        duplicated = api_request("post", f"{API_BASE}/extraction/templates/{selected_template}/duplicate", "default")
        st.success(f"Created {duplicated.json().get('name')}.") if duplicated.ok else st.error(duplicated.text)

default_specs = template.get("fields", []) if template else [
    {"name": "entity", "data_type": "text", "unit": "", "required": False},
    {"name": "report_date", "data_type": "date", "unit": "", "required": False},
    {"name": "occupancy", "data_type": "percentage", "unit": "%", "required": False},
    {"name": "available_workstations", "data_type": "integer", "unit": "workstations", "required": False},
]
field_editor_key = f"extraction-fields-{selected_template}"
if field_editor_key not in st.session_state:
    st.session_state[field_editor_key] = pd.DataFrame(default_specs)
field_editor = st.data_editor(
    st.session_state[field_editor_key], key=field_editor_key, num_rows="dynamic",
    hide_index=True, width="stretch",
    column_config={
        "name": st.column_config.TextColumn("Field name", required=True),
        "description": st.column_config.TextColumn("Description"),
        "data_type": st.column_config.SelectboxColumn(
            "Expected type", options=["text", "string", "integer", "number", "decimal", "date", "boolean", "currency", "percentage", "list", "object"],
        ),
        "unit": st.column_config.TextColumn("Unit"),
        "required": st.column_config.CheckboxColumn("Required"),
        "aliases": st.column_config.TextColumn("Aliases (comma separated)"),
        "instructions": st.column_config.TextColumn("Extraction instructions"),
    },
)
field_specs = []
for row in field_editor.to_dict("records"):
    name = str(row.get("name") or "").strip()
    if name:
        aliases = row.get("aliases") or []
        if isinstance(aliases, str):
            aliases = [alias.strip() for alias in aliases.split(",") if alias.strip()]
        field_specs.append({"name": name, "description": row.get("description") or "",
                            "data_type": row.get("data_type") or "text",
                            "unit": row.get("unit") or None, "required": bool(row.get("required")),
                            "aliases": aliases, "instructions": row.get("instructions") or "",
                            "validation_rules": row.get("validation_rules") or {}})

if template and not template.get("is_system"):
    if st.button("Save template changes", key=f"save-template-{selected_template}"):
        updated = api_request("patch", f"{API_BASE}/extraction/templates/{selected_template}", "default",
                              json={"fields": field_specs})
        if updated.ok:
            st.success("Template schema version updated.")
        else:
            st.error(updated.text)

with st.form("create-extraction-template"):
    new_template_name = st.text_input("New template name")
    new_template_description = st.text_input("Description")
    create_template = st.form_submit_button("Save current fields as template")
if create_template:
    created = api_request("post", f"{API_BASE}/extraction/templates", "default",
                          json={"name": new_template_name, "description": new_template_description,
                                "fields": field_specs})
    if created.ok:
        st.success("Template created.")
        st.rerun()
    else:
        st.error(f"Template creation failed: {created.text}")

col1, col2 = st.columns(2)

with col1:
    if st.button("🔄 Extract Data", disabled=not field_specs):
        with st.spinner("Extracting..."):
            try:
                payload = ({"template_id": int(selected_template)} if template else
                           {"schema_type": "custom", "field_specs": field_specs})
                response = api_request("post", f"{API_BASE}/extraction/{doc_id}/extract", "default", json=payload)
                if response.status_code == 200:
                    st.session_state[f"extraction-result-{doc_id}"] = response.json()
                    st.success("Extraction complete!")
                else:
                    st.error(f"Extraction failed: {response.text}")
            except requests.ConnectionError:
                st.error("Cannot connect to API.")

with col2:
    if st.button("📋 View Results"):
        try:
            response = api_request("get", f"{API_BASE}/extraction/{doc_id}/results", "default")
            if response.status_code == 200:
                results = response.json()
                if results:
                    st.session_state[f"extraction-result-{doc_id}"] = results[0]
                else:
                    st.info("No extraction results found.")
            else:
                st.error(f"Error: {response.text}")
        except requests.ConnectionError:
            st.error("Cannot connect to API.")

active_result = st.session_state.get(f"extraction-result-{doc_id}")
if active_result:
    extracted = active_result.get("extracted_data", {})
    provenance = active_result.get("provenance", {})
    review_rows = [{
        "field": field, "value": value,
        "unit": provenance.get(field, {}).get("unit") or "",
        "type": provenance.get(field, {}).get("data_type") or "",
        "page": provenance.get(field, {}).get("page_number"),
        "source": provenance.get(field, {}).get("verification_status", "unavailable"),
        "evidence": provenance.get(field, {}).get("evidence_snippet") or "",
    } for field, value in extracted.items()]
    st.subheader("Review extracted values and source evidence")
    st.dataframe(pd.DataFrame(review_rows), use_container_width=True, hide_index=True)
    st.caption(f"Extraction #{active_result.get('id')} · status: {active_result.get('status', active_result.get('review_status', 'pending'))}")
    if active_result.get("template_snapshot"):
        snapshot = active_result["template_snapshot"]
        st.caption(f"Template: {snapshot.get('name')} · schema version {snapshot.get('schema_version')}")
    if active_result.get("reviewer"):
        st.caption(f"Last reviewed by {active_result['reviewer']} at {active_result.get('reviewed_at', 'unknown time')}")
    with st.form(f"manual-correction-{doc_id}-{active_result.get('id')}"):
        edited_rows = st.data_editor(pd.DataFrame(review_rows), key=f"review-values-{doc_id}-{active_result.get('id')}",
                                     disabled=["field", "unit", "type", "page", "source", "evidence"],
                                     hide_index=True, use_container_width=True)
        save_corrections = st.form_submit_button("Save corrections")
    if save_corrections:
        edits = {row["field"]: row["value"] for row in edited_rows.to_dict("records")}
        saved = api_request("put", f"{API_BASE}/review/{doc_id}/edit", "default", json=edits)
        if saved.ok:
            st.success("Corrections saved. Original extracted values and reviewer audit history are retained.")
            st.session_state.pop(f"extraction-result-{doc_id}", None)
            st.rerun()
        else:
            st.error(f"Could not save corrections: {saved.text}")

st.markdown("---")
st.subheader("Review Actions")

action_col1, action_col2, action_col3 = st.columns(3)

with action_col1:
    if st.button("✅ Approve", type="primary"):
        try:
            response = api_request("post", f"{API_BASE}/review/{doc_id}/approve", "default")
            if response.status_code == 200:
                st.success("Approved!")
        except requests.ConnectionError:
            st.error("Cannot connect to API.")

with action_col2:
    reject_reason = st.text_input("Rejection reason")
    if st.button("❌ Reject"):
        try:
            response = api_request(
                "post",
                f"{API_BASE}/review/{doc_id}/reject",
                "default",
                params={"reason": reject_reason},
            )
            if response.status_code == 200:
                st.warning("Rejected.")
        except requests.ConnectionError:
            st.error("Cannot connect to API.")

with action_col3:
    if st.button("📥 Export Excel"):
        try:
            response = api_request("get", f"{API_BASE}/exports/{doc_id}/excel", "default")
            if response.status_code == 200:
                st.download_button(
                    "Download Excel",
                    data=response.content,
                    file_name=f"document_{doc_id}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
        except requests.ConnectionError:
            st.error("Cannot connect to API.")
    if st.button("📄 Export CSV", key="export-csv"):
        try:
            response = api_request("get", f"{API_BASE}/exports/{doc_id}/csv", "default")
            if response.status_code == 200:
                st.download_button("Download CSV", data=response.content,
                                   file_name=f"document_{doc_id}.csv", mime="text/csv",
                                   key=f"download-csv-{doc_id}")
            else:
                st.error(f"CSV export failed: {response.text}")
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
        response = api_request("post", f"{API_BASE}/validation/conflicts", "default", json=ids)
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
        response = api_request(
            "post",
            f"{API_BASE}/validation/conflicts/{conflict_id}/resolve",
            "default",
            json=decision,
        )
        if not response.ok:
            return False, response.text
        refresh = api_request(
            "post",
            f"{API_BASE}/validation/conflicts",
            "default",
            json=st.session_state.get("conflict_ids", []),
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
