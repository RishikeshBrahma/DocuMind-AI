"""Paper comparison page."""
import streamlit as st
import requests

API_BASE = "http://localhost:8000/api"

st.set_page_config(page_title="Paper Comparison | DocuMind-AI", page_icon="📊", layout="wide")
st.title("📊 Paper Comparison")

st.markdown("Compare two or more research papers side-by-side.")

# Input
doc_ids_input = st.text_input(
    "Document IDs (comma-separated)",
    placeholder="e.g., 1, 2, 3",
)

aspects = st.multiselect(
    "Comparison Aspects",
    ["methodology", "results", "conclusions", "limitations", "sample_size", "findings"],
    default=["methodology", "results", "conclusions"],
)

if st.button("Compare Papers", type="primary"):
    if not doc_ids_input:
        st.warning("Please enter at least 2 document IDs.")
    else:
        doc_ids = [int(x.strip()) for x in doc_ids_input.split(",") if x.strip()]
        if len(doc_ids) < 2:
            st.warning("Need at least 2 documents.")
        else:
            with st.spinner("Comparing papers..."):
                try:
                    response = requests.post(
                        f"{API_BASE}/research/compare",
                        json={"document_ids": doc_ids, "aspects": aspects},
                    )
                    if response.status_code == 200:
                        data = response.json()

                        st.subheader("Overall Summary")
                        st.write(data.get("overall_summary", "N/A"))

                        st.subheader("Aspect-by-Aspect Comparison")
                        for aspect in data.get("aspects", []):
                            with st.expander(f"📌 {aspect.get('aspect', 'Unknown')}"):
                                st.markdown("**Similarities:**")
                                for s in aspect.get("similarities", []):
                                    st.write(f"  • {s}")
                                st.markdown("**Differences:**")
                                for d in aspect.get("differences", []):
                                    st.write(f"  • {d}")
                    else:
                        st.error(f"Comparison failed: {response.text}")
                except requests.ConnectionError:
                    st.error("Cannot connect to API.")
