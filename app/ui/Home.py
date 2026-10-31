"""DocuMind-AI Streamlit Dashboard."""
import streamlit as st
from app.ui.auth import require_sign_in

st.set_page_config(
    page_title="DocuMind-AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

if not require_sign_in():
    st.stop()

API_BASE = "http://localhost:8000/api"

st.title("🧠 DocuMind-AI")
st.subheader("Intelligent Document Processing & Research Platform")

st.markdown("---")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Documents Uploaded", "—")
    st.caption("Upload PDFs for processing")

with col2:
    st.metric("Extractions Complete", "—")
    st.caption("Structured data extracted")

with col3:
    st.metric("Pending Reviews", "—")
    st.caption("Awaiting human review")

st.markdown("---")

st.markdown("""
### Quick Start
1. **📄 Documents** — Upload PDF files
2. **🔍 Extraction Review** — Review and approve extracted data
3. **💬 Research Chat** — Ask questions across your documents
4. **📊 Paper Comparison** — Compare research papers
5. **📈 Evaluation** — Assess extraction and retrieval quality
""")

st.sidebar.success("Select a page above to get started.")
