"""Conflict table component for Streamlit."""
import streamlit as st
import pandas as pd


def render_conflict_table(conflicts: list[dict]) -> None:
    """Render a table of detected conflicts.

    Args:
        conflicts: List of conflict dictionaries.
    """
    if not conflicts:
        st.success("✅ No conflicts detected.")
        return

    st.markdown(f"#### ⚠️ {len(conflicts)} Conflicts Detected")

    rows = []
    for c in conflicts:
        rows.append({
            "Field": c.get("field", "—"),
            "Doc A": f"Doc {c.get('document_a', '?')}",
            "Value A": str(c.get("value_a", "—"))[:100],
            "Doc B": f"Doc {c.get('document_b', '?')}",
            "Value B": str(c.get("value_b", "—"))[:100],
            "Type": c.get("conflict_type", "—"),
        })

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Detailed view
    with st.expander("View Details"):
        for i, c in enumerate(conflicts, 1):
            st.markdown(f"**Conflict {i}: {c.get('field', '')}**")
            col1, col2 = st.columns(2)
            with col1:
                st.text_area(
                    f"Doc {c.get('document_a', '?')}",
                    value=str(c.get("value_a", "")),
                    key=f"conflict_{i}_a",
                    disabled=True,
                )
            with col2:
                st.text_area(
                    f"Doc {c.get('document_b', '?')}",
                    value=str(c.get("value_b", "")),
                    key=f"conflict_{i}_b",
                    disabled=True,
                )
