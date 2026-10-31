"""Manage persistent, account-owned research conversations."""
import requests
import streamlit as st

from app.ui.auth import require_sign_in
from app.ui.api_requests import api_request

st.set_page_config(page_title="Conversations | DocuMind-AI", page_icon="💬", layout="wide")
if not require_sign_in():
    st.stop()

API_BASE = "http://localhost:8000/api"
st.title("Conversations")

if not st.session_state.get("documind_access_token"):
    st.info("Persistent conversations are account-owned. Set AUTH_ENABLED=true and sign in to use this page.")
    st.stop()

try:
    response = api_request("get", f"{API_BASE}/documents/", "list_documents")
    docs = response.json().get("documents", []) if response.ok else []
except requests.RequestException:
    docs = []

with st.expander("Start a new conversation", expanded=not bool(st.session_state.get("active_conversation_id"))):
    with st.form("new_conversation"):
        title = st.text_input("Title", value="New conversation")
        choices = {f"{doc['filename']} · ID {doc['id']}": doc["id"] for doc in docs if doc.get("status") == "completed"}
        selected = st.multiselect("Document scope", list(choices))
        create = st.form_submit_button("Create conversation")
    if create:
        result = api_request("post", f"{API_BASE}/conversations", "auth", json={
            "title": title, "document_ids": [choices[label] for label in selected],
        })
        if result.ok:
            st.session_state.active_conversation_id = result.json()["id"]
            st.session_state.loaded_conversation_id = None
            st.session_state.messages = []
            st.success("Conversation created.")
            st.switch_page("pages/3_Research_Chat.py")
        else:
            st.error(result.json().get("detail", "Could not create the conversation."))

query = st.text_input("Search conversations and messages")
try:
    params = {"q": query} if query else None
    result = api_request("get", f"{API_BASE}/conversations", "list_documents", params=params)
    conversations = result.json().get("conversations", []) if result.ok else []
except requests.RequestException as exc:
    conversations = []
    st.error(f"Could not load conversations: {type(exc).__name__}")

if not conversations:
    st.info("No conversations found. Create one to keep questions, answers, scope, and citations together.")
for conversation in conversations:
    with st.container(border=True):
        left, right = st.columns([4, 1])
        left.markdown(f"**{conversation['title']}** · {len(conversation.get('messages', []))} messages")
        left.caption(f"Updated {conversation['updated_at'][:19]} · Documents: {', '.join(map(str, conversation.get('document_ids', []))) or 'none'}")
        if right.button("Open", key=f"open-conversation-{conversation['id']}"):
            st.session_state.active_conversation_id = conversation["id"]
            st.session_state.loaded_conversation_id = None
            st.switch_page("pages/3_Research_Chat.py")
        new_title = st.text_input("Rename", value=conversation["title"], key=f"rename-{conversation['id']}")
        action, remove = st.columns(2)
        if action.button("Save title", key=f"save-title-{conversation['id']}") and new_title.strip():
            api_request("patch", f"{API_BASE}/conversations/{conversation['id']}", "auth", json={"title": new_title})
            st.rerun()
        if remove.button("Delete", key=f"delete-conversation-{conversation['id']}"):
            deleted = api_request("delete", f"{API_BASE}/conversations/{conversation['id']}", "auth")
            if deleted.ok:
                if st.session_state.get("active_conversation_id") == conversation["id"]:
                    st.session_state.pop("active_conversation_id", None)
                    st.session_state.pop("loaded_conversation_id", None)
                    st.session_state.messages = []
                st.rerun()
