"""Conflict claims and explicit reviewer resolution controls."""
from collections.abc import Callable

import pandas as pd
import streamlit as st


def render_conflict_table(
    conflicts: list[dict], on_resolve: Callable[[str, dict], tuple[bool, str]] | None = None
) -> None:
    """Render the source-backed claims and allow an explicit resolution decision."""
    if not conflicts:
        st.success("No conflicts detected.")
        return

    st.dataframe(pd.DataFrame([
        {"Entity": conflict.get("entity_key"), "Field": conflict.get("field"),
         "Status": conflict.get("status", "unresolved"), "Conflict ID": conflict.get("conflict_id")}
        for conflict in conflicts
    ]), width="stretch", hide_index=True)

    for conflict in conflicts:
        claims = (conflict.get("claims") or [{}, {}])[:2]
        claims += [{}] * (2 - len(claims))
        conflict_id = conflict.get("conflict_id", "unknown")
        with st.container(border=True):
            st.markdown(f"**{conflict.get('field', 'Field')}** · {conflict.get('status', 'unresolved')}")
            st.caption(f"Entity: {conflict.get('entity_key', 'unknown')} · Conflict: {conflict_id}")
            st.caption(f"Identity match: {conflict.get('identity_status', 'legacy identity signal')}")
            if conflict.get("identity_ambiguities") or conflict.get("identity_evidence"):
                with st.expander("Identity signals and source evidence"):
                    st.json({
                        "signals": conflict.get("identity_ambiguities", []),
                        "sources": conflict.get("identity_evidence", []),
                    })
            left, right = st.columns(2)
            for column, label, claim in ((left, "Claim A", claims[0]), (right, "Claim B", claims[1])):
                with column:
                    st.markdown(f"**{label} · {claim.get('filename') or 'Unknown file'} (document {claim.get('document_id', '?')})**")
                    st.write("Original:", claim.get("value"))
                    if claim.get("reviewed_value") is not None:
                        st.write("Reviewed:", claim["reviewed_value"])
                    st.caption(
                        f"Page: {claim.get('page_number') or 'unknown'} · "
                        f"Evidence: {claim.get('verification_status', 'unavailable')}"
                    )
                    if claim.get("evidence_snippet"):
                        st.text(claim["evidence_snippet"])
                    if claim.get("reviewed_value") is not None:
                        st.caption(
                            f"Reviewed evidence: {claim.get('reviewed_verification_status') or 'unverified'} · "
                            f"page {claim.get('reviewed_page_number') or 'unknown'}"
                        )
                        if claim.get("reviewed_evidence_snippet"):
                            st.text(claim["reviewed_evidence_snippet"])
            if conflict.get("status") == "resolved":
                resolution = conflict.get("resolution") or {}
                st.info(
                    f"Decision: {resolution.get('decision', 'recorded')} · "
                    f"Value: {resolution.get('resolution_value')} · "
                    f"Evidence: {resolution.get('resolution_evidence_status', 'unverified')}"
                )
                continue
            if on_resolve is None:
                continue
            first, second, custom = st.columns(3)
            if first.button("Accept claim A", key=f"resolve_{conflict_id}_a"):
                _show_resolution(on_resolve(conflict_id, {
                    "decision": "accept_claim", "selected_document_id": claims[0].get("document_id")
                }))
            if second.button("Accept claim B", key=f"resolve_{conflict_id}_b"):
                _show_resolution(on_resolve(conflict_id, {
                    "decision": "accept_claim", "selected_document_id": claims[1].get("document_id")
                }))
            with custom:
                value = st.text_input("Custom resolution", key=f"resolve_{conflict_id}_value")
                if st.button("Use custom value", key=f"resolve_{conflict_id}_custom"):
                    if not value.strip():
                        st.error("Enter a custom resolution value.")
                    else:
                        _show_resolution(on_resolve(conflict_id, {
                            "decision": "custom_value", "value": value
                        }))


def _show_resolution(result: tuple[bool, str]) -> None:
    success, message = result
    if success:
        st.success(message)
    else:
        st.error(message)
