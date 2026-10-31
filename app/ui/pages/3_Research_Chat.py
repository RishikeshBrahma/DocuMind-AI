"""DocuMind-AI Conversational Research Chat.

Supports evidence-grounded QA, page-level citations, document summarization,
and multi-document comparisons with strict document scoping.
"""
import streamlit as st
from app.ui.auth import require_sign_in
import requests
import time
from app.ui.components.research_chat import render_chat_answer, render_document_summary
from app.ui.api_requests import api_request, api_stream_events, request_error_message

API_BASE = "http://localhost:8000/api"


st.set_page_config(
    page_title="Research Chat | DocuMind-AI",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)
if not require_sign_in():
    st.stop()

# ---------------------------------------------------------------------------
# Session State Initialization (Isolated per Streamlit browser session)
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

if "pending_research_job" not in st.session_state:
    st.session_state.pending_research_job = None

if "summary_reports" not in st.session_state:
    st.session_state.summary_reports = []

# Restore a selected saved conversation once when returning to this page.
active_conversation_id = st.session_state.get("active_conversation_id")
if active_conversation_id and st.session_state.get("loaded_conversation_id") != active_conversation_id:
    try:
        saved = api_request(
            "get", f"{API_BASE}/conversations/{active_conversation_id}", "list_documents"
        )
        if saved.ok:
            st.session_state.messages = saved.json().get("messages", [])
            st.session_state.active_conversation_documents = saved.json().get("document_ids", [])
            st.session_state.loaded_conversation_id = active_conversation_id
    except requests.RequestException:
        pass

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
    saved_scope = set(st.session_state.get("active_conversation_documents", []))
    default_selection = [label for label, doc_id in doc_options.items() if doc_id in saved_scope]
    if not default_selection:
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
    st.session_state.pending_research_job = None
    st.rerun()

# 6. Retrieval Settings
with st.sidebar.expander("⚙️ Advanced Retrieval Settings"):
    top_k = st.slider("Top Passages (k)", min_value=1, max_value=10, value=5, step=1)
    st.caption("Number of passage chunks retrieved per query before table expansion.")

try:
    recent_response = api_request("get", f"{API_BASE}/research/jobs", "research_status")
    recent_jobs = recent_response.json().get("jobs", []) if recent_response.ok else []
except requests.RequestException:
    recent_jobs = []
if recent_jobs:
    with st.sidebar.expander("Recent research jobs", expanded=False):
        job_by_id = {item["job_id"]: item for item in recent_jobs}
        chosen_job_id = st.selectbox(
            "Select a saved job",
            options=list(job_by_id),
            format_func=lambda job_id: (
                f"{job_by_id[job_id]['status']} · "
                f"{job_by_id[job_id].get('question', '')[:48]} · {job_id[:8]}"
            ),
            key="research_job_history_selector",
        )
        if st.button("Resume or reopen", key="reopen_research_job", width="stretch"):
            selected_job = job_by_id[chosen_job_id]
            if selected_job["status"] in {"pending", "waiting_for_index", "running"}:
                st.session_state.pending_research_job = {
                    "job_id": chosen_job_id, "question": selected_job.get("question", ""),
                    "last_event_id": 0, "answer_text": "",
                }
                st.rerun()
            else:
                detail = api_request("get", f"{API_BASE}/research/jobs/{chosen_job_id}", "research_status")
                if detail.ok and detail.json().get("result"):
                    st.session_state.opened_research_result = detail.json()["result"]
                    st.rerun()
                elif detail.ok:
                    st.info(detail.json().get("error") or "This job did not produce an answer.")
                else:
                    st.error("This job is no longer available to this account.")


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

if st.session_state.get("opened_research_result"):
    result = st.session_state.opened_research_result
    with st.container(border=True):
        st.subheader("Reopened research result")
        st.markdown(f"**Question:** {result.get('question', '')}")
        render_chat_answer({
            "role": "assistant", "id": result.get("message_id"),
            "content": result.get("answer", ""), "summary": result.get("summary"),
            "citations": result.get("citations", []), "confidence": result.get("confidence"),
            "trace_id": result.get("trace_id"),
        }, all_docs)
        if st.button("Close reopened result", key="close_reopened_research_result"):
            st.session_state.pop("opened_research_result", None)
            st.rerun()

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

# A pending job disables new submissions. The persisted job ID and last event
# cursor let the page reconnect after a Streamlit rerun without another POST.
pending_job = st.session_state.get("pending_research_job")
active_prompt = None
if pending_job is None:
    if st.session_state.pending_question:
        active_prompt = st.session_state.pending_question
        st.session_state.pending_question = None
    else:
        active_prompt = st.chat_input(
            "Ask a question about your selected documents...", disabled=False
        )

if active_prompt and pending_job is None:
    if not selected_doc_ids:
        st.warning("Select at least one document before asking a question.")
    else:
        payload = {
            "question": active_prompt, "document_ids": selected_doc_ids, "top_k": top_k,
        }
        if st.session_state.get("active_conversation_id"):
            payload["conversation_id"] = st.session_state.active_conversation_id
        else:
            payload["conversation_history"] = [
                {"role": item["role"], "content": item.get("content", "")}
                for item in st.session_state.messages[-20:]
                if item.get("role") in {"user", "assistant"}
            ]
        try:
            accepted = api_request("post", f"{API_BASE}/research/ask/jobs", "research", json=payload)
            if accepted.status_code == 202:
                job_data = accepted.json()
                if not job_data.get("coalesced"):
                    st.session_state.messages.append({"role": "user", "content": active_prompt})
                st.session_state.pending_research_job = {
                    "job_id": job_data["job_id"], "question": active_prompt,
                    "last_event_id": 0, "answer_text": "",
                }
                st.rerun()
            else:
                st.error(f"Research job could not be accepted: {accepted.text}")
        except requests.RequestException as exc:
            st.error(request_error_message("research", exc))

pending_job = st.session_state.get("pending_research_job")
if pending_job:
    job_id = pending_job["job_id"]
    if not any(item.get("role") == "user" and item.get("content") == pending_job.get("question")
               for item in st.session_state.messages[-3:]):
        st.session_state.messages.append({"role": "user", "content": pending_job.get("question", "")})
    progress = st.empty()
    answer_slot = st.empty()
    if pending_job.get("answer_text"):
        answer_slot.markdown(pending_job["answer_text"])
    labels = {
        "job_accepted": "Research job accepted.",
        "index_waiting": "Waiting for the selected document index.",
        "index_ready": "Index is ready; retrieval is starting.",
        "retrieval_started": "Searching the authorized document scope.",
        "evidence_prepared": "Evidence is prepared; answer generation is starting.",
        "generation_started": "Generating an answer from the selected evidence.",
        "citation_validation": "Checking citation references against retrieved sources.",
        "completed": "Answer validated and saved.",
    }

    def apply_job_event(event):
        if event.get("id") is not None:
            pending_job["last_event_id"] = max(pending_job.get("last_event_id", 0), event["id"])
        name = event.get("event", "")
        data = event.get("data", {})
        if name == "answer_token":
            pending_job["answer_text"] = pending_job.get("answer_text", "") + data.get("text", "")
            answer_slot.markdown(pending_job["answer_text"])
        elif name == "failure":
            pending_job["failure"] = data.get("message", "The research job failed.")
        elif name in labels:
            progress.info(labels[name])

    try:
        with st.chat_message("assistant"):
            try:
                for event in api_stream_events(
                    f"{API_BASE}/research/jobs/{job_id}/stream",
                    after_event_id=pending_job.get("last_event_id", 0),
                ):
                    apply_job_event(event)
            except requests.RequestException:
                # SSE reconnect/poll fallback. The cursor prevents duplicate text.
                progress.info("Reconnecting to the saved research job…")
                for _ in range(20):
                    events = api_request(
                        "get", f"{API_BASE}/research/jobs/{job_id}/events", "research_status",
                        params={"after_event_id": pending_job.get("last_event_id", 0)},
                    )
                    if not events.ok:
                        break
                    payload = events.json()
                    for event in payload.get("events", []):
                        apply_job_event(event)
                    if payload.get("status") in {"completed", "failed", "interrupted"}:
                        break
                    time.sleep(0.5)

            status_response = api_request("get", f"{API_BASE}/research/jobs/{job_id}", "research_status")
            if status_response.status_code == 200:
                status_data = status_response.json()
                if status_data.get("status") == "completed" and status_data.get("result"):
                    result = status_data["result"]
                    assistant_message = {
                        "role": "assistant", "id": result.get("message_id"),
                        "content": result.get("answer", ""), "summary": result.get("summary"),
                        "citations": result.get("citations", []),
                        "confidence": result.get("confidence", 0.0),
                        "trace_id": result.get("trace_id"),
                    }
                    if not any(item.get("trace_id") == assistant_message["trace_id"]
                               for item in st.session_state.messages if item.get("role") == "assistant"):
                        st.session_state.messages.append(assistant_message)
                    progress.empty()
                    answer_slot.empty()
                    render_chat_answer(assistant_message, all_docs)
                    st.session_state.pending_research_job = None
                elif status_data.get("status") in {"failed", "interrupted"}:
                    progress.error(status_data.get("error") or "The research job did not complete.")
                    st.session_state.pending_research_job = None
                else:
                    progress.info(
                        f"Job {job_id[:8]} is {status_data.get('status')}. The question remains saved; "
                        "rerun this page to reconnect."
                    )
            elif status_response.status_code == 404:
                progress.error("This job or its source documents are no longer available to this account.")
                st.session_state.pending_research_job = None
            else:
                progress.warning("Could not refresh job status. Rerun this page to reconnect safely.")
    except requests.RequestException as exc:
        progress.warning(request_error_message("research", exc))
