"""Document upload and management page."""
import streamlit as st
from app.ui.auth import require_sign_in
import requests
from app.ui.api_requests import api_request

API_BASE = "http://localhost:8000/api"

st.set_page_config(page_title="Documents | DocuMind-AI", page_icon="📄", layout="wide")
if not require_sign_in():
    st.stop()
st.title("📄 Documents")

# Upload section
st.subheader("Upload Document")
uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

if uploaded_file is not None:
    if st.button("Upload & Process"):
        with st.spinner("Uploading..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                response = api_request("post", f"{API_BASE}/documents/upload", "upload", files=files)
                if response.status_code == 200:
                    result = response.json()
                    if result.get("status") == "completed":
                        st.success(f"✅ Uploaded and processed: {uploaded_file.name}")
                    else:
                        st.error(
                            f"Uploaded, but processing status is '{result.get('status', 'unknown')}': "
                            f"{result.get('processing_error') or 'See document status for details.'}"
                        )
                    st.json(result)
                else:
                    st.error(f"Upload failed: {response.text}")
            except requests.ConnectionError:
                st.error("Cannot connect to API. Is the backend running?")

# Document list
st.markdown("---")
st.subheader("Uploaded Documents")

try:
    response = api_request("get", f"{API_BASE}/documents/", "list_documents")
    if response.status_code == 200:
        data = response.json()
        documents = data.get("documents", [])
        if documents:
            for doc in documents:
                with st.expander(f"📄 {doc['filename']} (ID: {doc['id']})"):
                    col1, col2, col3 = st.columns(3)
                    col1.write(f"**Status:** {doc['status']}")
                    col2.write(f"**Size:** {doc['file_size']:,} bytes")
                    col3.write(f"**Progress:** {doc['progress']:.0%}")

                    if st.button("Delete", key=f"del_{doc['id']}"):
                        api_request("delete", f"{API_BASE}/documents/{doc['id']}", "default")
                        st.rerun()
        else:
            st.info("No documents uploaded yet.")
    else:
        st.warning("Could not fetch documents.")
except requests.ConnectionError:
    st.warning("API not available. Start the backend with `python run.py`.")
