"""Shared Streamlit sign-in gate for deployments with API authentication enabled."""
import streamlit as st
import requests

from app.ui.api_requests import api_request, request_error_message

API_BASE = "http://localhost:8000/api"


def require_sign_in() -> bool:
    """Render sign-in when AUTH_ENABLED=true; return false until authenticated."""
    from app.ui.api_requests import settings as ui_settings

    if not ui_settings.AUTH_ENABLED:
        return True
    token = st.session_state.get("documind_access_token")
    if token:
        user = st.session_state.get("documind_user", {})
        st.sidebar.caption(f"Signed in as {user.get('email', 'user')} · {user.get('role', 'viewer')}")
        if st.sidebar.button("Sign out", key="documind_sign_out"):
            try:
                api_request("post", f"{API_BASE}/auth/logout", "auth")
            except requests.RequestException:
                pass
            st.session_state.pop("documind_access_token", None)
            st.session_state.pop("documind_user", None)
            st.rerun()
        return True

    st.title("Sign in to DocuMind AI")
    with st.form("documind_login"):
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in")
    if submitted:
        try:
            response = api_request(
                "post", f"{API_BASE}/auth/login", "auth",
                json={"email": email, "password": password},
            )
            if response.ok:
                result = response.json()
                st.session_state.documind_access_token = result["access_token"]
                st.session_state.documind_user = result["user"]
                st.rerun()
            st.error(response.json().get("detail", "Sign-in failed."))
        except requests.RequestException as exc:
            st.error(request_error_message("auth", exc))
    st.caption("Accounts are created by an administrator. Public registration is disabled.")
    return False
