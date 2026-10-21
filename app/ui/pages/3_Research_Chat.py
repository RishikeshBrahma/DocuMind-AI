"""RAG-based research chat page."""
import streamlit as st
import requests

API_BASE = "http://localhost:8000/api"

st.set_page_config(page_title="Research Chat | DocuMind-AI", page_icon="💬", layout="wide")
st.title("💬 Research Chat")

st.sidebar.subheader("Settings")
top_k = st.sidebar.slider("Number of passages", 1, 10, 5, key="top_k")
try:
    document_response = requests.get(f"{API_BASE}/documents/", timeout=10)
    available_docs = document_response.json().get("documents", []) if document_response.ok else []
except requests.RequestException:
    available_docs = []
ready_docs = [doc for doc in available_docs if doc.get("status") == "completed"]
doc_labels = {f"{doc['filename']} (ID: {doc['id']})": doc["id"] for doc in ready_docs}
selected_labels = st.sidebar.multiselect("Filter documents", options=list(doc_labels))

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "citations" in message:
            with st.expander("📚 Citations"):
                for cite in message["citations"]:
                    st.caption(
                        f"{cite.get('document_name', 'Document ' + str(cite['document_id']))}, Page {cite['page_number']} "
                        f"(score: {cite['relevance_score']:.2f})"
                    )
                    st.text(cite.get("text_snippet", ""))

# Chat input
if prompt := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Researching..."):
            try:
                response = requests.post(
                    f"{API_BASE}/research/ask",
                    json={"question": prompt, "top_k": top_k,
                          "document_ids": [doc_labels[label] for label in selected_labels] if selected_labels else None},
                )
                if response.status_code == 200:
                    data = response.json()
                    st.markdown(data["answer"])
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": data["answer"],
                        "citations": data.get("citations", []),
                    })
                    if data.get("citations"):
                        with st.expander("📚 Citations"):
                            for cite in data["citations"]:
                                st.caption(
                                    f"{cite.get('document_name', 'Document ' + str(cite['document_id']))}, "
                                    f"Page {cite['page_number']}"
                                )
                else:
                    st.error("Failed to get answer.")
            except requests.ConnectionError:
                st.error("Cannot connect to API.")
