"""DocuMind-AI Conversational Research Chat.

Supports evidence-grounded QA, page-level citations, document summarization,
and multi-document comparisons with strict document scoping.
"""
import streamlit as st
import requests
import time
from app.ui.components.research_chat import render_chat_answer, render_document_summary
from app.ui.api_requests import api_request, request_error_message, request_timeout

API_BASE = "http://localhost:8000/api"


def _wait_for_index(job_id: str, seconds: int = 180) -> dict | None:
    """Poll a confirmed index job; never retries the research POST."""
    deadline = time.monotonic() + seconds
    status = None
    while time.monotonic() < deadline:
        response = api_request(
            "get", f"{API_BASE}/research/index-jobs/{job_id}", "research_status"
        )
        if response.status_code != 200:
            st.error(f"Could not check index job {job_id}: {response.text}")
            return None
        status = response.json()
        if status.get("status") in ("completed", "failed", "interrupted"):
            return status
        time.sleep(1)
    return status

st.set_page_config(
    page_title="Research Chat | DocuMind-AI",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Session State Initialization (Isolated per Streamlit browser session)
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

if "pending_research" not in st.session_state:
    st.session_state.pending_research = None

if "summary_reports" not in st.session_state:
    st.session_state.summary_reports = []

# Move summaries created by older versions out of the chat transcript. They
# were stored as assistant messages and rendered a second time as summaries.
legacy_summaries = []
chat_messages = []
for saved_message in st.session_state.messages:
    saved_content = saved_message.get("content", "")
    if saved_message.get("role") == "assistant" and saved_content.startswith(
        ("### 📑 Summary of ", "### 📑 Cross-Document Summary ")
    ):
        legacy_summaries.append({
            "legacy_content": saved_content,
            "citations": saved_message.get("citations", []),
        })
    else:
        chat_messages.append(saved_message)
if legacy_summaries:
    st.session_state.summary_reports.extend(legacy_summaries)
    st.session_state.messages = chat_messages


# ---------------------------------------------------------------------------
# Sidebar: Document Management, Selection, Summarization & Chat Actions
# ---------------------------------------------------------------------------
st.sidebar.title("📁 Document Scope")

# 1. PDF Upload Section
with st.sidebar.expander("📤 Upload New PDF", expanded=False):
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"], key="chat_pdf_uploader")
    if uploaded_file is not None:
        if st.button("Upload & Process", key="chat_upload_btn", width="stretch"):
            with st.spinner(f"Processing '{uploaded_file.name}'..."):
                try:
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                    response = api_request(
                        "post", f"{API_BASE}/documents/upload", "upload", files=files
                    )
                    if response.status_code == 200:
                        doc_info = response.json()
                        if doc_info.get("status") == "completed":
                            st.success(f"✅ Processed '{uploaded_file.name}' ({doc_info.get('page_count', 0)} pages)")
                        else:
                            st.error(f"Processing failed: {doc_info.get('processing_error') or 'Unknown error'}")
                        st.rerun()
                    else:
                        st.error(f"Upload failed (HTTP {response.status_code}): {response.text}")
                except requests.RequestException as e:
                    st.error(request_error_message("upload", e))

# 2. Fetch Document List & Partition by Status
try:
    doc_response = api_request("get", f"{API_BASE}/documents/", "list_documents")
    all_docs = doc_response.json().get("documents", []) if doc_response.ok else []
except requests.RequestException as e:
    all_docs = []
    document_list_error = request_error_message("list_documents", e)
else:
    document_list_error = None

if document_list_error:
    st.sidebar.warning(document_list_error)

completed_docs = [d for d in all_docs if d.get("status") == "completed"]
processing_docs = [d for d in all_docs if d.get("status") == "processing"]
failed_docs = [d for d in all_docs if d.get("status") == "failed"]

# 3. Document Selection for Current Chat
st.sidebar.markdown("### Active Scope")
if completed_docs:
    doc_options = {
        f"📄 {d['filename']} (ID: {d['id']}, {d.get('page_count') or '?'}p)": d["id"]
        for d in completed_docs
    }
    # Default: select all completed documents if none selected yet
    default_selection = list(doc_options.keys())
    selected_labels = st.sidebar.multiselect(
        "Select documents for research:",
        options=list(doc_options.keys()),
        default=default_selection,
        help="Only evidence from selected documents will be searched and cited.",
    )
    selected_doc_ids = [doc_options[label] for label in selected_labels]
    st.sidebar.caption(f"🔍 **{len(selected_doc_ids)} of {len(completed_docs)}** completed documents active")
else:
    selected_doc_ids = []
    st.sidebar.info("No completed documents available. Upload a PDF above to begin.")

# Display non-ready document warnings if present
if processing_docs:
    st.sidebar.warning(f"⏳ {len(processing_docs)} document(s) currently processing...")
if failed_docs:
    with st.sidebar.expander(f"⚠️ {len(failed_docs)} Failed Document(s)"):
        for fd in failed_docs:
            st.caption(f"• **{fd['filename']}** (ID: {fd['id']}): {fd.get('processing_error') or 'Failed'}")

st.sidebar.markdown("---")

# 4. Summarize Action
st.sidebar.markdown("### Document Actions")
if st.sidebar.button("📑 Summarize Selected", width="stretch", disabled=not selected_doc_ids):
    with st.spinner("Generating evidence-grounded summary..."):
        try:
            sum_resp = api_request(
                "post", f"{API_BASE}/research/summarize", "summarize",
                json={"document_ids": selected_doc_ids},
            )
            if sum_resp.status_code == 200:
                summary_data = sum_resp.json()
                st.session_state.summary_reports.append({
                    "data": summary_data,
                    "document_ids": list(selected_doc_ids),
                })
                st.rerun()
            else:
                st.sidebar.error(f"Summarization failed (HTTP {sum_resp.status_code}): {sum_resp.text}")
        except requests.RequestException as e:
            st.sidebar.error(request_error_message("summarize", e))

# 5. Clear Chat Action (Preserves documents & indexes)
if st.sidebar.button("🗑️ Clear Chat & Summary History", width="stretch"):
    st.session_state.messages = []
    st.session_state.summary_reports = []
    st.session_state.pending_question = None
    st.session_state.pending_research = None
    st.rerun()

# 6. Retrieval Settings
with st.sidebar.expander("⚙️ Advanced Retrieval Settings"):
    top_k = st.slider("Top Passages (k)", min_value=1, max_value=10, value=5, step=1)
    st.caption("Number of passage chunks retrieved per query before table expansion.")


# ---------------------------------------------------------------------------
# Main Chat Area
# ---------------------------------------------------------------------------
st.title("💬 Research Chat")
st.caption("Ask natural-language questions grounded in your selected PDFs with verified page-level citations.")

if st.session_state.summary_reports:
    st.markdown("### 📑 Document summaries")
    for summary_index, report in enumerate(st.session_state.summary_reports, start=1):
        with st.container(border=True):
            if len(st.session_state.summary_reports) > 1:
                st.markdown(f"#### Summary action {summary_index}")
            render_document_summary(report, all_docs)

# Check document scope readiness
if not completed_docs:
    st.info("👋 Welcome to **DocuMind AI**! Please upload a PDF in the sidebar to get started.")
elif not selected_doc_ids:
    st.warning("⚠️ No documents are currently selected. Please check at least one completed document in the sidebar.")

# Welcome Screen with Example Questions when chat history is empty
if not st.session_state.messages and completed_docs and selected_doc_ids:
    st.markdown("---")
    st.markdown("### 💡 Welcome! What would you like to explore?")
    st.markdown("Ask anything about your selected documents. Here are some suggested questions:")

    example_cols = st.columns(2)
    example_questions = [
        "What enrollment counts are reported for Cedar Trial?",
        "What was the score change reported in Cedar Trial A?",
        "What are the main methodology and findings?",
        "Compare the reported results across the selected papers.",
    ]

    for i, ex_q in enumerate(example_questions):
        col = example_cols[i % 2]
        if col.button(f"🔍 {ex_q}", key=f"ex_{i}", width="stretch"):
            st.session_state.pending_question = ex_q
            st.rerun()

    st.markdown("---")

# Render Conversation History
for msg_idx, message in enumerate(st.session_state.messages):
    role = message["role"]
    with st.chat_message(role):
        # User message
        if role == "user":
            st.markdown(message["content"])
        else:
            render_chat_answer(message, all_docs)

# Check for queued example question
active_prompt = None
if st.session_state.pending_question:
    active_prompt = st.session_state.pending_question
    st.session_state.pending_question = None
elif st.session_state.pending_research:
    active_prompt = st.session_state.pending_research["payload"]["question"]
else:
    active_prompt = st.chat_input("Ask a question about your selected documents...")

# Handle Input Submission
if active_prompt:
    if not selected_doc_ids:
        st.warning("⚠️ Please select at least one document in the sidebar before asking questions.")
    else:
        resume_pending = bool(st.session_state.pending_research)
        pending = st.session_state.pending_research if resume_pending else None
        if resume_pending:
            payload = pending["payload"]
            active_prompt = payload["question"]
        else:
            st.session_state.messages.append({"role": "user", "content": active_prompt})
            conv_history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages[:-1]
                if m["role"] in ("user", "assistant")
            ]
            payload = {
                "question": active_prompt,
                "document_ids": selected_doc_ids,
                "top_k": top_k,
                "conversation_history": conv_history if conv_history else None,
            }

        with st.chat_message("user"):
            st.markdown(active_prompt)

        # Assistant Processing
        with st.chat_message("assistant"):
            with st.spinner("Searching document evidence and generating answer..."):
                try:
                    if resume_pending:
                        status = _wait_for_index(pending["job_id"])
                        if status and status.get("status") == "completed":
                            # Remove the continuation before POST so a later UI
                            # rerun cannot resubmit after an ambiguous timeout.
                            st.session_state.pending_research = None
                            res = api_request("post", f"{API_BASE}/research/ask", "research", json=payload)
                        elif status and status.get("status") in ("failed", "interrupted"):
                            if status.get("status") == "interrupted":
                                # A confirmed interrupted job never reached QA.
                                # Re-entering ask is safe: it either rejoins a
                                # rebuild or answers once if the index published
                                # just before shutdown.
                                st.session_state.pending_research = None
                                res = api_request("post", f"{API_BASE}/research/ask", "research", json=payload)
                            else:
                                st.session_state.pending_research = None
                                st.error(f"Index build failed: {status.get('error') or 'The index was not published.'}")
                                res = None
                        else:
                            st.info(f"Index job {pending['job_id']} is still running. Your question and document scope are saved; rerun this page to continue.")
                            res = None
                    else:
                        res = api_request("post", f"{API_BASE}/research/ask", "research", json=payload)
                        if res.status_code == 202:
                            job = res.json()
                            pending = {"job_id": job["job_id"], "payload": payload}
                            st.session_state.pending_research = pending
                            st.info(f"Indexing the current corpus (job {job['job_id']}). Your question and document scope are saved.")
                            status = _wait_for_index(job["job_id"])
                            if status and status.get("status") == "completed":
                                st.session_state.pending_research = None
                                res = api_request("post", f"{API_BASE}/research/ask", "research", json=payload)
                            elif status and status.get("status") in ("failed", "interrupted"):
                                st.session_state.pending_research = None
                                st.error(f"Index build {status['status']}: {status.get('error') or 'The index was not published.'}")
                                res = None
                            else:
                                st.info(f"Index job {job['job_id']} is still running. Rerun this page to continue.")
                                res = None
                    if res is None:
                        pass
                    elif res.status_code == 200:
                        data = res.json()
                        answer_text = data.get("answer", "")
                        summary_text = data.get("summary")
                        citations = data.get("citations", [])
                        confidence = data.get("confidence", 0.0)
                        trace_id = data.get("trace_id")
                        assistant_message = {
                            "role": "assistant",
                            "content": answer_text,
                            "summary": summary_text,
                            "citations": citations,
                            "confidence": confidence,
                            "trace_id": trace_id,
                        }
                        render_chat_answer(assistant_message, all_docs)
                        st.session_state.messages.append(assistant_message)
                    elif res.status_code == 202:
                        job = res.json()
                        st.session_state.pending_research = {"job_id": job["job_id"], "payload": payload}
                        st.info(f"The corpus changed during indexing. Continue with job {job['job_id']}.")
                    elif res.status_code == 400:
                        err_msg = res.json().get("detail", "Bad Request. Please check your document selection.")
                        st.error(f"⚠️ {err_msg}")
                    elif res.status_code == 422:
                        st.error("⚠️ One or more selected documents are not successfully processed yet.")
                    elif res.status_code == 429:
                        st.error("⏳ AI generation service is currently rate limited. Please wait a moment and try again.")
                    elif res.status_code == 503:
                        st.error(f"🔧 Service unavailable: {res.json().get('detail', 'The index or AI service is unavailable.')}")
                    elif res.status_code == 504:
                        st.error(
                            "⏱️ The backend timed out while processing the research request. "
                            "It may have completed partially; check the backend logs before resubmitting."
                        )
                    else:
                        st.error(f"❌ Error ({res.status_code}): {res.text}")
                except requests.RequestException as e:
                    st.error(request_error_message("research", e))
