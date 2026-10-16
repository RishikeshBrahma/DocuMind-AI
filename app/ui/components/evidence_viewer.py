"""Evidence viewer component for Streamlit."""
import streamlit as st


def render_evidence_viewer(citations: list[dict]) -> None:
    """Render an evidence viewer showing citations with context.

    Args:
        citations: List of citation dictionaries.
    """
    if not citations:
        st.info("No evidence available.")
        return

    st.markdown("#### 📚 Evidence")
    for i, cite in enumerate(citations, 1):
        with st.container():
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(
                    f"**[{i}]** Document {cite.get('document_id', '?')}, "
                    f"Page {cite.get('page_number', '?')}"
                )
            with col2:
                score = cite.get("relevance_score", 0)
                st.progress(min(score, 1.0), text=f"{score:.2f}")

            snippet = cite.get("text_snippet", "")
            if snippet:
                st.caption(snippet[:300] + ("..." if len(snippet) > 300 else ""))
            st.divider()
